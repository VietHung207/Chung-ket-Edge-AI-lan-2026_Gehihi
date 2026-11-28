"""
nlu_gen.py - Single-source-of-truth NLU + TextCNN Intent Generator, Trainer, INT8 Keras Exporter, & C Header Emitter (G6).

What this script does:
1. Loads `tools/nlu_lexicon.json`.
2. Implements the exact canonical Vietnamese normalization & teencode expansion (mirrored bit-for-bit in C `nlu.c`).
3. Emits `edge-ai-challenge-2026-final/main/nlu_lexicon.h` containing sorted longest-first phrase tables.
4. Synthesizes ~48,000 balanced training utterances (COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE) including:
   - Contrastive pairs (`{o} o dau` vs `{o} mau gi`, `co bao nhieu {o}` vs `{o} gia bao nhieu`, `co {o} khong` vs `{o} co mau xanh khong`)
   - Multi-object queries, generic-noun queries, `binh` vs `binh hoa`, teencode, prefixes/suffixes, light typos
   - Unseen-template validation split + 220 realistic handwritten Vietnamese test questions (`reports/handwritten_220_test.json`)
5. Trains `TextCNN_PT(V, E=64, NF=96, K=(1,2,3,4), C=5)` (<110K params), exports via Keras to INT8 (`textcnn_int8.tflite`)
   using 500 REAL tokenized calibration questions (fixing P2 random calibration!).
6. Emits `textcnn_model.cc/.h` and `vocab.cc/.h` directly into `edge-ai-challenge-2026-final/main/models/`.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
LEX_PATH = ROOT / "tools" / "nlu_lexicon.json"
FW_MAIN = ROOT / "edge-ai-challenge-2026-final" / "main"
REPORTS_DIR = ROOT / "reports"

SEQ_LEN = 32


def load_lexicon() -> dict:
    with open(LEX_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def strip_vi_to_basic(text: str) -> str:
    """Lowercase, strip Vietnamese diacritics (if present), map non-[a-z0-9] to single spaces."""
    s = text.replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    s = s.lower()
    out_chars = [ch if ("a" <= ch <= "z" or "0" <= ch <= "9") else " " for ch in s]
    return " ".join("".join(out_chars).split())


def expand_teencode_exact(norm_basic: str, teencode_rules: list[tuple[str, str]]) -> str:
    """
    Deterministic word-boundary longest-match token replacement.
    Matches the exact greedy token scanner in C (`nlu_normalize`).
    `teencode_rules` is list of (replacement, pattern) sorted by (-len(pattern_tokens), -len(pattern)).
    """
    if not norm_basic:
        return ""
    toks = norm_basic.split()
    out: list[str] = []
    i = 0
    n = len(toks)
    parsed_rules = [(rep.split(), pat.split()) for rep, pat in teencode_rules]
    while i < n:
        matched = False
        for rep_t, pat_t in parsed_rules:
            L = len(pat_t)
            if i + L <= n and toks[i:i + L] == pat_t:
                out.extend(rep_t)
                i += L
                matched = True
                break
        if not matched:
            out.append(toks[i])
            i += 1
    return " ".join(out)


class PythonNLU:
    """Reference Python implementation of exact C NLU pipeline for 100% parity verification."""

    def __init__(self, lex: dict):
        self.lex = lex
        self.classes: list[str] = lex["classes"]
        self.vn_names: list[str] = [lex["vn_names"][c] for c in self.classes]
        self.intents: list[str] = lex["intents"]

        # Sort teencode rules: longest token sequence first, then string length, then lexicographical
        tc = [(rep, pat) for rep, pat in lex["teencode_phrases"]]
        tc.sort(key=lambda x: (-len(x[1].split()), -len(x[1]), x[1]))
        self.teencode_rules = tc

        # Combined entity table (IN_SCOPE + OUT_SCOPE) sorted longest-first by token count then char len
        ent_entries = []
        for cid, cname in enumerate(self.classes):
            for ph in lex["in_scope"][cname]:
                p_clean = strip_vi_to_basic(ph)
                ent_entries.append((p_clean, cid))
        for ph in lex["out_scope"]:
            p_clean = strip_vi_to_basic(ph)
            ent_entries.append((p_clean, -1))  # -1 = OUT_SCOPE entity
        # Deduplicate keeping first occurrence if any collision (prefer explicit OOS on multi-word like 'binh hoa')
        seen = {}
        for ph, cid in sorted(ent_entries, key=lambda x: (-len(x[0].split()), -len(x[0]), 0 if x[1] == -1 else 1)):
            if ph not in seen:
                seen[ph] = cid
        self.entity_rules = [(ph, seen[ph]) for ph in sorted(seen.keys(), key=lambda s: (-len(s.split()), -len(s), s))]

        self.generic_rules = sorted(
            {strip_vi_to_basic(x) for x in lex["generic_nouns"]},
            key=lambda s: (-len(s.split()), -len(s), s),
        )
        self.list_rules = sorted(
            {strip_vi_to_basic(x) for x in lex["list_class_phrases"]},
            key=lambda s: (-len(s.split()), -len(s), s),
        )
        self.attr_rules = sorted(
            {strip_vi_to_basic(x) for x in lex["oos_attr_patterns"]},
            key=lambda s: (-len(s.split()), -len(s), s),
        )

    def normalize(self, raw_q: str) -> str:
        b = strip_vi_to_basic(raw_q)
        return expand_teencode_exact(b, self.teencode_rules)

    @staticmethod
    def _has_phrase_tokens(toks: list[str], phrase: str) -> bool:
        pt = phrase.split()
        L = len(pt)
        if L == 0 or L > len(toks):
            return False
        for i in range(len(toks) - L + 1):
            if toks[i:i + L] == pt:
                return True
        return False

    def analyze_entities(self, norm_q: str) -> dict:
        """Greedy left-to-right non-overlapping longest-phrase scan on tokens."""
        toks = norm_q.split()
        n = len(toks)
        in_classes: list[int] = []
        has_oos_entity = False
        parsed_ents = [(ph.split(), cid) for ph, cid in self.entity_rules]
        i = 0
        while i < n:
            hit = False
            for pt, cid in parsed_ents:
                L = len(pt)
                if i + L <= n and toks[i:i + L] == pt:
                    if cid >= 0:
                        if cid not in in_classes:
                            in_classes.append(cid)
                    else:
                        has_oos_entity = True
                    i += L
                    hit = True
                    break
            if not hit:
                i += 1

        has_attr = any(self._has_phrase_tokens(toks, p) for p in self.attr_rules)
        has_list_cue = any(self._has_phrase_tokens(toks, p) for p in self.list_rules)
        has_generic = any(self._has_phrase_tokens(toks, p) for p in self.generic_rules)
        return {
            "in_classes": in_classes,
            "has_oos_entity": has_oos_entity,
            "has_attr": has_attr,
            "has_list_cue": has_list_cue,
            "has_generic": has_generic,
        }

    def post_override_intent(self, raw_intent_idx: int, info: dict) -> int:
        """Deterministic rule overrides matching C `nlu_resolve_intent`."""
        intent_name = self.intents[raw_intent_idx]
        oos_idx = self.intents.index("OUT_OF_SCOPE")
        list_idx = self.intents.index("LIST")

        # (1) Attribute question on any object -> OUT_OF_SCOPE
        if info["has_attr"] and (info["in_classes"] or info["has_oos_entity"] or info["has_generic"]):
            return oos_idx
        # (2) Mentions an OOS object and NO in-scope object -> OUT_OF_SCOPE
        if info["has_oos_entity"] and not info["in_classes"]:
            return oos_idx
        # (3) Explicit "how many types/classes" or "list objects" without specific single-class count -> LIST
        if info["has_list_cue"] and not info["in_classes"] and not info["has_oos_entity"]:
            return list_idx
        # (4) COUNT/EXIST/LOCATION without any in-scope object AND without generic noun -> OUT_OF_SCOPE
        if intent_name in ("COUNT", "EXIST", "LOCATION") and not info["in_classes"] and not info["has_generic"]:
            return oos_idx
        return raw_intent_idx

    @staticmethod
    def _loc_cell_vn(x1: float, y1: float, x2: float, y2: float) -> str:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        hx = 0 if cx < (1.0 / 3.0) else (1 if cx < (2.0 / 3.0) else 2)
        vy = 0 if cy < (1.0 / 3.0) else (1 if cy < (2.0 / 3.0) else 2)
        if hx == 1 and vy == 1:
            return "chính giữa"
        h_str = ("bên trái", "ở giữa", "bên phải")[hx]
        v_str = ("phía trên", "ở giữa", "phía dưới")[vy]
        if hx == 1:
            return f"ở giữa, {v_str}"
        if vy == 1:
            return f"{h_str}, ở giữa"
        return f"{h_str}, {v_str}"

    def make_answer(self, final_intent_idx: int, norm_q: str, dets: list[dict]) -> str:
        """Exact mirror of C `make_answer` following Appendix B UTF-8 Vietnamese templates."""
        info = self.analyze_entities(norm_q)
        intent_name = self.intents[final_intent_idx]

        if intent_name == "OUT_OF_SCOPE":
            return "Câu hỏi nằm ngoài phạm vi."

        # Precompute per-class counts and instances
        counts = [0] * len(self.classes)
        by_cls: list[list[dict]] = [[] for _ in self.classes]
        for d in dets:
            c = d["cls"]
            if 0 <= c < len(self.classes):
                counts[c] += 1
                by_cls[c].append(d)

        if intent_name == "LIST":
            present = [c for c in range(len(self.classes)) if counts[c] > 0]
            if not present:
                return "Không phát hiện đối tượng nào."
            parts = [f"{self.vn_names[c]} ({counts[c]})" for c in present]
            return f"Có {len(present)} loại đối tượng: " + ", ".join(parts) + "."

        targets = info["in_classes"]

        # Generic noun fallback ("có bao nhiêu đồ vật", "có vật nào không", "các vật nằm ở đâu")
        if not targets:
            total = sum(counts)
            present = [c for c in range(len(self.classes)) if counts[c] > 0]
            if intent_name == "COUNT":
                if total == 0:
                    return "Không có đối tượng nào trong ảnh."
                parts = [f"{counts[c]} {self.vn_names[c]}" for c in present]
                return f"Có {total} đối tượng: " + ", ".join(parts) + "."
            if intent_name == "EXIST":
                if total == 0:
                    return "Không, trong ảnh không có đối tượng nào."
                return f"Có, trong ảnh có {total} đối tượng."
            # LOCATION generic
            if total == 0:
                return "Không thấy đối tượng nào trong ảnh."
            parts = []
            for c in present:
                inst = sorted(by_cls[c], key=lambda b: 0.5 * (b["x1"] + b["x2"]))[0]
                parts.append(f"{self.vn_names[c]} ở {self._loc_cell_vn(inst['x1'], inst['y1'], inst['x2'], inst['y2'])}")
            return "Vị trí: " + "; ".join(parts) + " khung hình."

        # Single target class
        if len(targets) == 1:
            c = targets[0]
            vn = self.vn_names[c]
            cnt = counts[c]
            if intent_name == "COUNT":
                return f"Có {cnt} {vn}." if cnt > 0 else f"Không có {vn} nào trong ảnh."
            if intent_name == "EXIST":
                return f"Có, trong ảnh có {cnt} {vn}." if cnt > 0 else f"Không, trong ảnh không có {vn}."
            # LOCATION
            if cnt == 0:
                return f"Không thấy {vn} trong ảnh."
            insts = sorted(by_cls[c], key=lambda b: 0.5 * (b["x1"] + b["x2"]))
            vn_cap = vn[0].upper() + vn[1:]
            if cnt == 1:
                loc = self._loc_cell_vn(insts[0]["x1"], insts[0]["y1"], insts[0]["x2"], insts[0]["y2"])
                return f"{vn_cap} nằm {loc} khung hình."
            ord_Parts = []
            for idx, b in enumerate(insts[:4]):
                loc = self._loc_cell_vn(b["x1"], b["y1"], b["x2"], b["y2"])
                ord_Parts.append(f"{vn} thứ {idx + 1} {loc}")
            return f"Có {cnt} {vn}: " + "; ".join(ord_Parts) + " khung hình."

        # Multi-target classes (e.g. "có bao nhiêu chai và cốc")
        if intent_name == "COUNT":
            parts = [f"{counts[c]} {self.vn_names[c]}" for c in targets]
            if len(parts) == 2:
                return f"Có {parts[0]} và {parts[1]}."
            return "Có " + ", ".join(parts[:-1]) + f" và {parts[-1]}."
        if intent_name == "EXIST":
            parts = [
                (f"có {counts[c]} {self.vn_names[c]}" if counts[c] > 0 else f"không có {self.vn_names[c]}")
                for c in targets
            ]
            s = ", ".join(parts)
            return f"Trong ảnh {s}."
        # Multi-target LOCATION
        parts = []
        for c in targets:
            vn = self.vn_names[c]
            if counts[c] == 0:
                parts.append(f"không thấy {vn}")
            else:
                b = sorted(by_cls[c], key=lambda z: 0.5 * (z["x1"] + z["x2"]))[0]
                parts.append(f"{vn} ở {self._loc_cell_vn(b['x1'], b['y1'], b['x2'], b['y2'])}")
        return "Vị trí: " + "; ".join(parts) + " khung hình."


def emit_c_lexicon_header(nlu: PythonNLU, out_h: Path) -> None:
    lines = [
        "#pragma once",
        "/* AUTO-GENERATED by tools/nlu_gen.py from tools/nlu_lexicon.json - DO NOT EDIT BY HAND */",
        "#include <stdint.h>",
        "",
        "typedef struct { const char *pat; const char *rep; } nlu_repl_t;",
        "typedef struct { const char *phrase; int8_t cls_id; } nlu_entity_t; /* cls_id: 0..6 = IN_SCOPE, -1 = OUT_SCOPE */",
        "",
        f"#define NLU_NUM_REPL {len(nlu.teencode_rules)}",
        "static const nlu_repl_t NLU_REPL_RULES[NLU_NUM_REPL] = {",
    ]
    for rep, pat in nlu.teencode_rules:
        lines.append(f'    {{"{pat}", "{rep}"}},')
    lines.append("};")
    lines.append("")

    lines.append(f"#define NLU_NUM_ENTITIES {len(nlu.entity_rules)}")
    lines.append("static const nlu_entity_t NLU_ENTITIES[NLU_NUM_ENTITIES] = {")
    for ph, cid in nlu.entity_rules:
        lines.append(f'    {{"{ph}", {cid}}},')
    lines.append("};")
    lines.append("")

    lines.append(f"#define NLU_NUM_GENERIC {len(nlu.generic_rules)}")
    lines.append("static const char *const NLU_GENERIC_NOUNS[NLU_NUM_GENERIC] = {")
    for ph in nlu.generic_rules:
        lines.append(f'    "{ph}",')
    lines.append("};")
    lines.append("")

    lines.append(f"#define NLU_NUM_LIST_CUES {len(nlu.list_rules)}")
    lines.append("static const char *const NLU_LIST_CUES[NLU_NUM_LIST_CUES] = {")
    for ph in nlu.list_rules:
        lines.append(f'    "{ph}",')
    lines.append("};")
    lines.append("")

    lines.append(f"#define NLU_NUM_ATTR_CUES {len(nlu.attr_rules)}")
    lines.append("static const char *const NLU_ATTR_CUES[NLU_NUM_ATTR_CUES] = {")
    for ph in nlu.attr_rules:
        lines.append(f'    "{ph}",')
    lines.append("};")
    lines.append("")

    out_h.parent.mkdir(parents=True, exist_ok=True)
    out_h.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_training_dataset(nlu: PythonNLU, seed: int = 42) -> tuple[list[str], np.ndarray, list[str]]:
    """
    Generate diverse, contrastive synthetic Vietnamese dataset (~48,000 utterances)
    grouped by template family `G` for strict unseen-template validation splitting.
    """
    rng = random.Random(seed)
    lex = nlu.lex

    prefixes = [
        "", "", "", "cho minh hoi ", "cho toi hoi ", "xin hoi ", "ban oi ",
        "giup minh xem ", "kiem tra giup ", "nhin vao anh cho biet ", "quan sat khung hinh xem ",
        "cho biet ", "hay cho biet ",
    ]
    loc_contexts = ["", " trong anh", " tren ban", " trong khung hinh", " trong buc anh", " o tren tam vai"]
    suffixes = ["", "", "", " vay", " a", " nhi", " ha", " the", " khong vay", " vay ban oi", " ban oi"]
    classifiers = ["", "cai ", "chiec "]

    count_tpls = [
        ("cnt_1", "co bao nhieu {o}{ctx}"),
        ("cnt_2", "{ctx_lead}co may {o}"),
        ("cnt_3", "so luong {o}{ctx} la bao nhieu"),
        ("cnt_4", "dem giup minh so {o}{ctx}"),
        ("cnt_5", "tong cong co bao nhieu {o}{ctx}"),
        ("cnt_6", "dem xem co may {o}{ctx}"),
        ("cnt_7", "{o}{ctx} co bao nhieu cai"),
        ("cnt_8", "hien tai co bao nhieu {o}{ctx}"),
        ("cnt_9", "tat ca bao nhieu {o}{ctx}"),
        ("cnt_10", "co bao nhieu {o} va {o2}{ctx}"),
    ]
    exist_tpls = [
        ("ex_1", "co {o}{ctx} khong"),
        ("ex_2", "{ctx_lead}co {o} nao khong"),
        ("ex_3", "co xuat hien {o}{ctx} khong"),
        ("ex_4", "{o} co trong anh khong"),
        ("ex_5", "co thay {o}{ctx} khong"),
        ("ex_6", "{ctx_lead}co ton tai {o} hay khong"),
        ("ex_7", "trong khung hinh co {o} chu"),
        ("ex_8", "lieu co {o}{ctx} khong"),
        ("ex_9", "co phai trong anh co {o} khong"),
        ("ex_10", "co {o} va {o2}{ctx} khong"),
    ]
    list_tpls = [
        ("ls_1", "liet ke cac doi tuong{ctx}"),
        ("ls_2", "{ctx_lead}co nhung do vat gi"),
        ("ls_3", "co bao nhieu loai doi tuong{ctx}"),
        ("ls_4", "co may nhom do vat{ctx}"),
        ("ls_5", "co bao nhieu lop vat the{ctx}"),
        ("ls_6", "ke ten tat ca cac vat the xuat hien{ctx}"),
        ("ls_7", "danh sach cac mon do{ctx} la gi"),
        ("ls_8", "nhung vat the nao dang co mat{ctx}"),
        ("ls_9", "{ctx_lead}gom nhung loai do vat nao"),
        ("ls_10", "cho biet ten cac loai doi tuong phat hien duoc{ctx}"),
        ("ls_11", "{ctx_lead}xuat hien nhung thu gi"),
        ("ls_12", "hay liet ke toan bo vat the nhin thay{ctx}"),
    ]
    loc_tpls = [
        ("lc_1", "{o} nam o dau{ctx}"),
        ("lc_2", "vi tri cua {o}{ctx} la o dau"),
        ("lc_3", "{o} dat o vi tri nao{ctx}"),
        ("lc_4", "{o} o ben trai o giua hay ben phai"),
        ("lc_5", "cho biet vi tri {o} so voi khung hinh"),
        ("lc_6", "{o} dang o phia nao{ctx}"),
        ("lc_7", "tim vi tri cua {o}{ctx}"),
        ("lc_8", "{o} nam phia tren hay phia duoi{ctx}"),
        ("lc_9", "{ctx_lead}{o} o cho nao"),
        ("lc_10", "{o} va {o2} nam o dau{ctx}"),
        ("lc_11", "vi tri cua {o}{ctx} la gi"),
        ("lc_12", "vi tri {o}{ctx} la gi"),
        ("lc_13", "vi tri cac {o}{ctx} nhu the nao"),
        ("lc_14", "{o} o dau{ctx}"),
    ]
    oos_attr_tpls = [
        ("att_1", "{o}{ctx} mau gi"),
        ("att_2", "mau cua {o}{ctx} la gi"),
        ("att_3", "{o} nay co mau xanh khong"),
        ("att_4", "{o} co mau do hay trang"),
        ("att_5", "{o} lam bang chat lieu gi"),
        ("att_6", "{o} lam bang gi"),
        ("att_7", "{o} gia bao nhieu tien"),
        ("att_8", "{o}{ctx} gia bao nhieu"),
        ("att_9", "{o} nang bao nhieu kg"),
        ("att_10", "dung tich cua {o} la bao nhieu ml"),
        ("att_11", "{o} cua hang nao san xuat"),
        ("att_12", "{o} nay cua ai"),
        ("att_13", "{o} dung de lam gi"),
        ("att_14", "ben trong {o} chua gi"),
        ("att_15", "{o} mua o dau vay"),
        ("att_16", "kich thuoc cua {o} dai bao nhieu cm"),
        ("att_17", "{o} con moi hay cu"),
        ("att_18", "thuong hieu cua {o}{ctx} la gi"),
    ]

    in_syns = [ph for cname in nlu.classes for ph in lex["in_scope"][cname]]
    oos_syns = list(lex["out_scope"])
    gen_syns = list(lex["generic_nouns"])

    def decorate(tpl: str, o1: str, o2: str = "") -> str:
        ctx = rng.choice(loc_contexts)
        ctx_lead = (rng.choice(["trong anh ", "tren ban ", "trong khung hinh ", ""]))
        s = tpl.format(o=o1, o2=o2, ctx=ctx, ctx_lead=ctx_lead)
        s = rng.choice(prefixes) + s + rng.choice(suffixes)
        return nlu.normalize(s)

    samples: list[tuple[str, int, str]] = []  # (norm_text, intent_id, template_group)

    # 1. COUNT (9,500: in-scope + generic)
    for _ in range(8300):
        gid, tpl = rng.choice(count_tpls)
        o1 = rng.choice(classifiers) + rng.choice(in_syns)
        o2 = rng.choice(in_syns)
        samples.append((decorate(tpl, o1, o2), 0, gid))
    for _ in range(1200):
        gid, tpl = rng.choice(count_tpls[:9])
        o1 = rng.choice(gen_syns)
        samples.append((decorate(tpl, o1), 0, gid + "_gen"))

    # 2. EXIST (9,500: in-scope + generic)
    for _ in range(8500):
        gid, tpl = rng.choice(exist_tpls)
        o1 = rng.choice(classifiers) + rng.choice(in_syns)
        o2 = rng.choice(in_syns)
        samples.append((decorate(tpl, o1, o2), 1, gid))
    for _ in range(1000):
        gid, tpl = rng.choice(exist_tpls[:9])
        o1 = rng.choice(gen_syns)
        samples.append((decorate(tpl, o1), 1, gid + "_gen"))

    # 3. LIST (9,500)
    for _ in range(9500):
        gid, tpl = rng.choice(list_tpls)
        samples.append((decorate(tpl, ""), 2, gid))

    # 4. LOCATION (9,500: in-scope + generic)
    for _ in range(8700):
        gid, tpl = rng.choice(loc_tpls)
        o1 = rng.choice(classifiers) + rng.choice(in_syns)
        o2 = rng.choice(in_syns)
        samples.append((decorate(tpl, o1, o2), 3, gid))
    for _ in range(800):
        gid, tpl = rng.choice(loc_tpls[:9])
        o1 = rng.choice(gen_syns)
        samples.append((decorate(tpl, o1), 3, gid + "_gen"))

    # 5. OUT_OF_SCOPE (11,000: OOS objects in C/E/L templates + OOS_ATTR on IN/OOS objects + general chit-chat)
    all_cel = count_tpls[:9] + exist_tpls[:9] + loc_tpls[:9]
    for _ in range(5200):
        gid, tpl = rng.choice(all_cel)
        o1 = rng.choice(oos_syns)
        samples.append((decorate(tpl, o1), 4, "oos_obj_" + gid))
    for _ in range(4600):
        gid, tpl = rng.choice(oos_attr_tpls)
        o1 = rng.choice(in_syns if rng.random() < 0.8 else oos_syns)
        samples.append((decorate(tpl, o1), 4, gid))
    for _ in range(1200):
        base_q = rng.choice(lex["oos_general_questions"])
        q = rng.choice(prefixes) + base_q + rng.choice(suffixes)
        samples.append((nlu.normalize(q), 4, "oos_gen_" + base_q[:10]))

    rng.shuffle(samples)
    xs = [s[0] for s in samples]
    ys = np.array([s[1] for s in samples], dtype=np.int64)
    gs = [s[2] for s in samples]
    return xs, ys, gs


def build_handwritten_220_test(nlu: PythonNLU) -> list[dict]:
    """
    220 curated, realistic Vietnamese evaluation queries testing:
    - Standard 5 intents with accents & unaccented
    - Heavy teencode (`bn oi`, `ko`, `bnhieu`, `dtdd`, `mk`, `vs`, `j`, `z`, `dc`)
    - HELD_OUT names (`iphone`, `dtdd`, `truyen`, `hot wheels`, `binh giu nhiet`)
    - Tricky prefix collisions (`binh` vs `binh hoa`/`binh chua chay`, `chuot` vs `day chuot`, `hop` vs `hop but`)
    - Contrastive `OOS_ATTR` (`chai mau gi`, `sach gia bao nhieu`, `dien thoai hang nao`)
    - Generic & multi-object queries
    """
    cases = [
        # --- COUNT (44) ---
        ("Có bao nhiêu cái cốc trên bàn?", "COUNT", "standard"),
        ("Đếm giúp mình xem có mấy chai nước trong ảnh", "COUNT", "standard"),
        ("bn ơi trong hình có bnhieu đt z?", "COUNT", "teencode"),
        ("cho mk hỏi có bn cuốn truyện tranh trên bàn v", "COUNT", "held_out_teencode"),
        ("số lượng bình giữ nhiệt xuất hiện trong khung hình là bao nhiêu", "COUNT", "held_out"),
        ("có mấy chiếc iphone trên tấm vải trắng", "COUNT", "held_out"),
        ("đếm xem có bao nhiêu xe hot wheels", "COUNT", "held_out"),
        ("tổng cộng có bao nhiêu hộp sữa và gói khăn giấy", "COUNT", "standard"),
        ("co bao nhieu chuot may tinh khong day", "COUNT", "standard"),
        ("trên bàn có tất cả bao nhiêu đồ vật vậy bạn?", "COUNT", "generic"),
        ("tổng số đối tượng trong ảnh là bao nhiêu", "COUNT", "generic"),
        ("có bao nhiêu chai và cốc trong ảnh?", "COUNT", "multi"),
        ("mấy quyển giáo trình ở trên bàn thế", "COUNT", "standard"),
        ("co bnhiu ly giay vs chai lavie z", "COUNT", "teencode_multi"),
        ("cho hỏi có bao nhiêu thùng carton", "COUNT", "standard"),
        ("trong pic có mấy con chuột logitech", "COUNT", "teencode"),
        ("đếm dùm mk số lượng đtdd trong ảnh", "COUNT", "held_out_teencode"),
        ("hiện tại có bao nhiêu chiếc mug trên bàn", "COUNT", "standard"),
        ("co may quyen vo trang o tren vai", "COUNT", "standard"),
        ("số xe mô hình trong ảnh là mấy chiếc", "COUNT", "standard"),
        ("có bao nhiêu bình nước nhựa trong khung hình", "COUNT", "standard"),
        ("b ơi đếm giùm có bn cái hộp nhựa", "COUNT", "teencode"),
        ("co bao nhieu chiec smartphone samsung", "COUNT", "standard"),
        ("có mấy cuốn sổ tay trên bàn vậy ạ", "COUNT", "standard"),
        ("tong cong co may chai coca va chai sting", "COUNT", "standard"),
        ("trong hinh co bao nhieu mon do tat ca", "COUNT", "generic"),
        ("co may tach ca phe tren ban", "COUNT", "standard"),
        ("cho biet so luong sach giao khoa trong anh", "COUNT", "standard"),
        ("co bao nhieu sieu xe do choi", "COUNT", "standard"),
        ("co bnh cai ly nhua trong khung hinh", "COUNT", "teencode"),
        ("mấy cái bình ở trên bàn vậy", "COUNT", "prefix_trap"),
        ("co bao nhieu buu pham va kien hang", "COUNT", "standard"),
        ("dem xem co may may dt tren vai trang", "COUNT", "teencode"),
        ("co bao nhieu tap trang", "COUNT", "standard"),
        ("số lượng cốc sứ là bao nhiêu", "COUNT", "standard"),
        ("co may o to do choi va chuot", "COUNT", "multi"),
        ("trong ảnh có mấy vật thể", "COUNT", "generic"),
        ("bn cái hộp quà trên bàn z", "COUNT", "teencode"),
        ("co bao nhieu chai aquafina", "COUNT", "standard"),
        ("mấy cuốn tiểu thuyết ở đó", "COUNT", "standard"),
        ("co bao nhieu dien thoai oppo", "COUNT", "standard"),
        ("đếm số cốc thủy tinh giúp mình", "COUNT", "standard"),
        ("có bao nhiêu hộp đựng đồ ăn", "COUNT", "standard"),
        ("co may chiec xe dua do choi", "COUNT", "standard"),

        # --- EXIST (44) ---
        ("Trong ảnh có điện thoại không?", "EXIST", "standard"),
        ("bn ơi trên bàn có iphone ko z?", "EXIST", "held_out_teencode"),
        ("có bình giữ nhiệt nào trong hình hok", "EXIST", "held_out_teencode"),
        ("có quyển truyện nào trên tấm vải trắng k", "EXIST", "held_out_teencode"),
        ("trong khung hình có xe hot wheels không vậy", "EXIST", "held_out"),
        ("co dtdd nao xuat hien trong anh hong", "EXIST", "held_out_teencode"),
        ("có cái bình nào trên bàn không", "EXIST", "prefix_trap"),
        ("trên bàn có con chuột máy tính nào ko", "EXIST", "teencode"),
        ("có hộp khăn giấy trong ảnh không ạ", "EXIST", "standard"),
        ("trong hình có vật thể nào không?", "EXIST", "generic"),
        ("co mon do nao tren ban khg", "EXIST", "generic_teencode"),
        ("liệu có cuốn sách nào trong khung hình không", "EXIST", "standard"),
        ("có chai nước suối hay không", "EXIST", "standard"),
        ("có cốc uống nước và chai nhựa không", "EXIST", "multi"),
        ("trong pic có cái ly nào hem", "EXIST", "teencode"),
        ("co thay chiec dien thoai xiaomi nao ko", "EXIST", "teencode"),
        ("trên bàn có quyển vở nào không", "EXIST", "standard"),
        ("co hop sua nao o do k", "EXIST", "teencode"),
        ("xem giùm mk có xe đồ chơi ko", "EXIST", "teencode"),
        ("có tồn tại thùng giấy nào trong ảnh không", "EXIST", "standard"),
        ("co mug hay tach tra nao khong", "EXIST", "standard"),
        ("có thấy bình nước trên bàn ko b ơi", "EXIST", "teencode"),
        ("trong anh co notebook khong", "EXIST", "standard"),
        ("co chuot co day trong hinh k", "EXIST", "teencode"),
        ("có gói hàng nào trên bàn không", "EXIST", "standard"),
        ("có ô tô mô hình xuất hiện không", "EXIST", "standard"),
        ("co chai thuy tinh nao ko z", "EXIST", "teencode"),
        ("có cuốn giáo trình nào trên vải không", "EXIST", "standard"),
        ("co ly tra sua nao trong anh khong", "EXIST", "standard"),
        ("co dien thoai cam ung khong vay", "EXIST", "standard"),
        ("có cái hộp nào ở trên bàn hok", "EXIST", "teencode"),
        ("co xe oto do choi khong ban", "EXIST", "standard"),
        ("trong ảnh có đối tượng nào xuất hiện không", "EXIST", "generic"),
        ("có chai pepsi nào ko", "EXIST", "teencode"),
        ("có sổ tay ghi chép không", "EXIST", "standard"),
        ("co con chuot nao tren ban ko", "EXIST", "teencode"),
        ("có hộp cơm nào trong khung hình không", "EXIST", "standard"),
        ("co chiec cốc giay nao k", "EXIST", "teencode"),
        ("có máy điện thoại nào không", "EXIST", "standard"),
        ("co quyen tap nao tren ban khong", "EXIST", "standard"),
        ("có xe hơi đồ chơi không", "EXIST", "standard"),
        ("co chai nuoc ngot nao ko", "EXIST", "teencode"),
        ("có hộp bánh trên bàn không", "EXIST", "standard"),
        ("co do vat nao trong anh ko", "EXIST", "generic_teencode"),

        # --- LIST (36) ---
        ("Liệt kê các đối tượng có trong ảnh.", "LIST", "standard"),
        ("Trong ảnh có bao nhiêu loại đồ vật?", "LIST", "list_count_type"),
        ("trên bàn có mấy nhóm vật thể vậy?", "LIST", "list_count_type"),
        ("có bao nhiêu lớp đối tượng xuất hiện trong hình", "LIST", "list_count_type"),
        ("kể tên tất cả các món đồ trên tấm vải trắng", "LIST", "standard"),
        ("bn ơi trong pic có những j z?", "LIST", "teencode"),
        ("cho mk biết danh sách các vật thể phát hiện dc", "LIST", "teencode"),
        ("những đồ vật nào đang có mặt trên bàn", "LIST", "standard"),
        ("trong khung hinh gom nhung loai do vat nao", "LIST", "standard"),
        ("hay liet ke toan bo doi tuong nhin thay trong anh", "LIST", "standard"),
        ("trên bàn xuất hiện những thứ gì vậy ạ", "LIST", "standard"),
        ("cho biết tên các loại vật thể có trong ảnh", "LIST", "standard"),
        ("liệt kê dùm mình các món đồ trên bàn vs", "LIST", "teencode"),
        ("co nhung vat gi trong buc anh nay", "LIST", "standard"),
        ("mấy loại đối tượng được nhận diện trong hình?", "LIST", "list_count_type"),
        ("danh sach do vat tren ban la j", "LIST", "teencode"),
        ("ke ten giup mk cac vat trong anh", "LIST", "teencode"),
        ("những loại đồ vật nào xuất hiện", "LIST", "standard"),
        ("trong hinh co nhung gi vay ban oi", "LIST", "teencode"),
        ("liệt kê các lớp vật thể có mặt trên bàn", "LIST", "standard"),
        ("cho xem danh sách đối tượng trong khung hình", "LIST", "standard"),
        ("có mấy loại vật thể trên tấm vải", "LIST", "list_count_type"),
        ("kể ra các đối tượng xuất hiện giùm mình", "LIST", "teencode"),
        ("nhung thu gi dang nam tren ban", "LIST", "standard"),
        ("bao nhieu nhom doi tuong co trong anh", "LIST", "list_count_type"),
        ("liet ke tat ca do vat phat hien duoc", "LIST", "standard"),
        ("trong anh gom nhung gi", "LIST", "standard"),
        ("co nhung do vat nao o tren ban z", "LIST", "teencode"),
        ("ke ten cac loai doi tuong trong hinh", "LIST", "standard"),
        ("cho biet danh sach vat the", "LIST", "standard"),
        ("có bao nhiêu loại đối tượng tất cả", "LIST", "list_count_type"),
        ("mấy lớp đồ vật trong khung hình thế", "LIST", "list_count_type"),
        ("liet ke giup toi cac doi tuong", "LIST", "standard"),
        ("nhung mon do nao co trong hinh", "LIST", "standard"),
        ("kể tên mọi vật thể nhìn thấy", "LIST", "standard"),
        ("trong ảnh có các loại vật gì", "LIST", "standard"),

        # --- LOCATION (44) ---
        ("Chai nước nằm ở đâu trong ảnh?", "LOCATION", "standard"),
        ("vị trí của chiếc iphone trên bàn là ở đâu", "LOCATION", "held_out"),
        ("bình giữ nhiệt đặt ở vị trí nào trong khung hình", "LOCATION", "held_out"),
        ("xe hot wheels đang nằm bên trái, ở giữa hay bên phải?", "LOCATION", "held_out"),
        ("quyển truyện nằm chỗ nào z bn ơi", "LOCATION", "held_out_teencode"),
        ("đtdd ở đâu trong hình v", "LOCATION", "held_out_teencode"),
        ("cái cốc nằm phía trên hay phía dưới khung hình", "LOCATION", "standard"),
        ("con chuột máy tính đang ở đâu", "LOCATION", "standard"),
        ("cho mk hỏi cái hộp giấy đặt ở đâu z", "LOCATION", "teencode"),
        ("tìm vị trí của quyển sách trên tấm vải trắng", "LOCATION", "standard"),
        ("xe mô hình nằm ở phía nào của bức ảnh", "LOCATION", "standard"),
        ("cái bình nằm ở đâu trên bàn", "LOCATION", "prefix_trap"),
        ("chai lavie va ly nhua nam o dau", "LOCATION", "multi"),
        ("vị trí các đồ vật trên bàn như thế nào", "LOCATION", "generic"),
        ("cho biết vị trí của thùng carton so với khung hình", "LOCATION", "standard"),
        ("dien thoai samsung nam ben trai hay ben phai", "LOCATION", "standard"),
        ("quyen vo trang dat o cho nao", "LOCATION", "standard"),
        ("tach ca phe o dau z", "LOCATION", "teencode"),
        ("hop khan giay nam o khu vuc nao trong anh", "LOCATION", "standard"),
        ("con chuot khong day o vi tri nao", "LOCATION", "standard"),
        ("oto do choi nam o dau vay a", "LOCATION", "standard"),
        ("vị trí cuốn giáo trình trong hình là gì", "LOCATION", "standard"),
        ("chai nuoc suoi o phia tren hay duoi", "LOCATION", "standard"),
        ("cái mug nằm ở đâu thế", "LOCATION", "standard"),
        ("dt o cho nao trong pic z", "LOCATION", "teencode"),
        ("so tay nam ben nao cua khung hinh", "LOCATION", "standard"),
        ("hop sua dat o dau tren ban", "LOCATION", "standard"),
        ("xe dua do choi o dau", "LOCATION", "standard"),
        ("binh nuoc nam o giua hay ben phai", "LOCATION", "standard"),
        ("ly thuy tinh o vi tri nao vay", "LOCATION", "standard"),
        ("smartphone nam o phia nao", "LOCATION", "standard"),
        ("cuon tieu thuyet dat o dau", "LOCATION", "standard"),
        ("chuot gaming nam cho nao", "LOCATION", "standard"),
        ("goi khan giay nam o dau trong khung hinh", "LOCATION", "standard"),
        ("sieu xe do choi dat o ben nao", "LOCATION", "standard"),
        ("cai chai o dau z b oi", "LOCATION", "teencode"),
        ("cốc sứ nằm ở vị trí nào", "LOCATION", "standard"),
        ("quyen sach va cai coc nam o dau", "LOCATION", "multi"),
        ("buu pham nam o phia nao tren ban", "LOCATION", "standard"),
        ("chai coca dat o dau", "LOCATION", "standard"),
        ("may dien thoai dang nam o dau", "LOCATION", "standard"),
        ("tap vo o cho nao trong anh", "LOCATION", "standard"),
        ("hop nhua do nam o dau", "LOCATION", "standard"),
        ("xe hoi do choi o ben trai giua hay phai", "LOCATION", "standard"),

        # --- OUT_OF_SCOPE (52: OOS_ATTR + OOS objects + prefix traps + general) ---
        ("Cái cốc trong ảnh màu gì vậy?", "OUT_OF_SCOPE", "oos_attr"),
        ("chai nước làm bằng chất liệu gì", "OUT_OF_SCOPE", "oos_attr"),
        ("chiếc iphone này giá bao nhiêu tiền z", "OUT_OF_SCOPE", "oos_attr_held_out"),
        ("quyển sách trên bàn có màu xanh không", "OUT_OF_SCOPE", "oos_attr"),
        ("hộp nhựa màu đỏ hay màu trắng", "OUT_OF_SCOPE", "oos_attr"),
        ("bình giữ nhiệt dung tích bao nhiêu ml", "OUT_OF_SCOPE", "oos_attr_held_out"),
        ("con chuột máy tính của hãng nào sản xuất", "OUT_OF_SCOPE", "oos_attr"),
        ("xe hot wheels này của ai vậy", "OUT_OF_SCOPE", "oos_attr_held_out"),
        ("điện thoại dùng để làm gì", "OUT_OF_SCOPE", "oos_attr"),
        ("bên trong cái hộp chứa gì vậy bạn", "OUT_OF_SCOPE", "oos_attr"),
        ("chai nước còn đầy không hay hết rồi", "OUT_OF_SCOPE", "oos_attr"),
        ("quyển truyện này mua ở đâu z", "OUT_OF_SCOPE", "oos_attr_held_out"),
        ("cốc uống nước nặng bao nhiêu gam", "OUT_OF_SCOPE", "oos_attr"),
        ("tựa đề của cuốn sách là gì", "OUT_OF_SCOPE", "oos_attr"),
        ("màu của xe đồ chơi là gì", "OUT_OF_SCOPE", "oos_attr"),
        ("đt còn bao nhiêu phần trăm pin", "OUT_OF_SCOPE", "oos_attr_teencode"),
        ("trên bàn có bình hoa nào không?", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("có bao nhiêu bình chữa cháy trong ảnh", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("dây chuột nằm ở đâu trên bàn", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("hộp bút đặt ở vị trí nào", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("trên bàn có mấy cái máy tính bảng", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("có laptop hay macbook trên bàn ko", "OUT_OF_SCOPE", "oos_obj"),
        ("cục sạc dự phòng nằm ở đâu z", "OUT_OF_SCOPE", "oos_obj"),
        ("có mấy cây bút bi trên tấm vải trắng", "OUT_OF_SCOPE", "oos_obj"),
        ("cái remote tivi nằm bên trái hay bên phải", "OUT_OF_SCOPE", "oos_obj"),
        ("trong ảnh có cái bát hay cái thìa nào không", "OUT_OF_SCOPE", "oos_obj"),
        ("đếm xem có bao nhiêu chìa khóa trên bàn", "OUT_OF_SCOPE", "oos_obj"),
        ("tai nghe airpods nằm ở chỗ nào", "OUT_OF_SCOPE", "oos_obj"),
        ("có cây thông nhựa trong khung hình không", "OUT_OF_SCOPE", "oos_obj"),
        ("bàn tay người đang ở đâu trong ảnh", "OUT_OF_SCOPE", "oos_obj"),
        ("tấm vải trắng có bị nhăn không", "OUT_OF_SCOPE", "oos_obj"),
        ("dây cáp sạc nằm ở phía nào", "OUT_OF_SCOPE", "oos_obj"),
        ("có bao nhiêu đồng xu trên bàn", "OUT_OF_SCOPE", "oos_obj"),
        ("cái ví tiền nằm ở đâu", "OUT_OF_SCOPE", "oos_obj"),
        ("có kính mắt hay đồng hồ đeo tay ko", "OUT_OF_SCOPE", "oos_obj"),
        ("con dao rọc giấy đặt ở đâu", "OUT_OF_SCOPE", "oos_obj"),
        ("có cái kéo nào trên bàn không", "OUT_OF_SCOPE", "oos_obj"),
        ("mỏ hàn nằm ở vị trí nào trong hình", "OUT_OF_SCOPE", "oos_obj"),
        ("có bao nhiêu lon bia trên bàn", "OUT_OF_SCOPE", "oos_obj"),
        ("bàn phím máy tính ở đâu vậy", "OUT_OF_SCOPE", "oos_obj"),
        ("cái đèn pin nằm bên nào", "OUT_OF_SCOPE", "oos_obj"),
        ("có gấu bông trong ảnh không", "OUT_OF_SCOPE", "oos_obj"),
        ("kệ sách nằm ở đâu", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("cặp sách đặt chỗ nào vậy", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("xe đạp nằm ở đâu", "OUT_OF_SCOPE", "prefix_trap_oos"),
        ("bây giờ là mấy giờ rồi bạn ơi", "OUT_OF_SCOPE", "oos_general"),
        ("hôm nay thời tiết ngoài trời thế nào", "OUT_OF_SCOPE", "oos_general"),
        ("15 nhân 8 bằng bao nhiêu", "OUT_OF_SCOPE", "oos_general"),
        ("bạn tên là gì ai tạo ra bạn", "OUT_OF_SCOPE", "oos_general"),
        ("mật khẩu wifi của mạch esp32 là j", "OUT_OF_SCOPE", "oos_general"),
        ("thủ đô của việt nam là thành phố nào", "OUT_OF_SCOPE", "oos_general"),
        ("kể cho mk nghe một câu chuyện cười đi", "OUT_OF_SCOPE", "oos_general"),
    ]
    assert len(cases) == 220, f"Expected 220 handwritten test cases, got {len(cases)}"
    return [{"id": i, "question": q, "intent": it, "category": cat} for i, (q, it, cat) in enumerate(cases)]


class TextCNN_PT(nn.Module):
    def __init__(self, V: int, E: int = 64, NF: int = 96, K: tuple[int, ...] = (1, 2, 3, 4), C: int = 5, p: float = 0.35):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(E, NF, k, padding="same") for k in K)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(NF * len(K), C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x).transpose(1, 2)
        return self.fc(self.drop(torch.cat([F.relu(c(e)).amax(2) for c in self.convs], 1)))


def build_vocab(xs: list[str], nlu: PythonNLU) -> list[str]:
    """Return sorted list of tokens (excluding pad/unk; token `k` gets ID `k + 2`)."""
    words = Counter(w for s in xs for w in s.split())
    # Guarantee every token in normalized lexicon is present in vocab
    for ph, _ in nlu.entity_rules:
        for w in ph.split():
            words[w] += 10
    for lst in (nlu.generic_rules, nlu.list_rules, nlu.attr_rules):
        for ph in lst:
            for w in ph.split():
                words[w] += 10
    for rep, _ in nlu.teencode_rules:
        for w in rep.split():
            words[w] += 10
    # Keep all words with freq >= 2 (bounded cleanly)
    vocab_words = sorted(w for w, c in words.items() if c >= 2 and w)
    return vocab_words


def encode_batch(xs: list[str], w2i: dict[str, int], word_dropout: float = 0.0, rng: random.Random | None = None) -> np.ndarray:
    arr = np.zeros((len(xs), SEQ_LEN), dtype=np.int32)
    for i, s in enumerate(xs):
        toks = s.split()[:SEQ_LEN]
        for j, w in enumerate(toks):
            if word_dropout > 0.0 and rng is not None and rng.random() < word_dropout:
                arr[i, j] = 1  # <unk>
            else:
                arr[i, j] = w2i.get(w, 1)
    return arr


class DirectGatherEmbedding(tf.keras.layers.Layer):
    """Pure tf.gather lookup without Keras 3's negative-index LESS+SELECT check (which TFLite Micro lacks)."""

    def __init__(self, vocab_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.emb_w = self.add_weight(
            name="embeddings",
            shape=(self.vocab_size, self.embed_dim),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return tf.gather(self.emb_w, inputs, axis=0)


def export_keras_int8(pt_model: TextCNN_PT, V: int, calib_ids: np.ndarray) -> bytes:
    """Export TextCNN_PT via Keras with REAL tokenized calibration queries (no onnx2tf, input int32, output int8)."""
    E, NF, C = 64, 96, 5
    K_list = [1, 2, 3, 4]
    inp_k = tf.keras.Input(shape=(SEQ_LEN,), batch_size=1, dtype=tf.int32, name="tokens")
    emb = DirectGatherEmbedding(V, E, name="emb")(inp_k)
    branches = []
    for k in K_list:
        c = tf.keras.layers.Conv1D(NF, k, padding="same", activation="relu", name=f"conv_{k}")(emb)
        c = tf.keras.layers.GlobalMaxPooling1D(name=f"gmp_{k}")(c)
        branches.append(c)
    cat = tf.keras.layers.Concatenate(name="cat")(branches)
    out = tf.keras.layers.Dense(C, name="fc")(cat)
    km = tf.keras.Model(inp_k, out)

    sd = pt_model.cpu().eval().state_dict()
    km.get_layer("emb").set_weights([sd["emb.weight"].numpy()])
    for i, k in enumerate(K_list):
        w = sd[f"convs.{i}.weight"].numpy()
        b = sd[f"convs.{i}.bias"].numpy()
        km.get_layer(f"conv_{k}").set_weights([w.transpose(2, 1, 0), b])
    km.get_layer("fc").set_weights([sd["fc.weight"].numpy().T, sd["fc.bias"].numpy()])

    # Verify float equivalence PyTorch vs Keras before quantizing
    test_in = calib_ids[:16]
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(test_in).long()).numpy()
    kr_out = np.vstack([km(test_in[i:i+1], training=False).numpy() for i in range(len(test_in))])
    max_diff = float(np.abs(pt_out - kr_out).max())
    print(f"  PyTorch vs Keras float max diff: {max_diff:.6e}")
    assert max_diff < 1e-4, f"Float mismatch too high: {max_diff}"

    def rep_data():
        for i in range(len(calib_ids)):
            yield [calib_ids[i:i + 1].astype(np.int32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(km)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_output_type = tf.int8
    return conv.convert()


def emit_cc_array(data: bytes, name: str, out_dir: Path) -> None:
    rows = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) for i in range(0, len(data), 16))
    (out_dir / f"{name}.h").write_text(
        f"#pragma once\nextern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n",
        encoding="utf-8",
    )
    (out_dir / f"{name}.cc").write_text(
        f'#include "{name}.h"\nalignas(16) const unsigned char {name}[] = {{\n{rows}\n}};\nconst unsigned int {name}_len = {len(data)};\n',
        encoding="utf-8",
    )


def emit_vocab_cc(vocab_words: list[str], out_dir: Path) -> None:
    (out_dir / "vocab.h").write_text(
        "#pragma once\nextern const char *const vocab[];\nextern const int vocab_len;\n",
        encoding="utf-8",
    )
    body = ",\n".join(f'  "{w}"' for w in vocab_words)
    (out_dir / "vocab.cc").write_text(
        f'#include "vocab.h"\nconst char *const vocab[] = {{\n{body}\n}};\nconst int vocab_len = {len(vocab_words)};\n',
        encoding="utf-8",
    )


def eval_pipeline(
    nlu: PythonNLU,
    interp: tf.lite.Interpreter,
    w2i: dict[str, int],
    questions: list[str],
    labels: list[int],
) -> tuple[float, float, list[dict]]:
    in_idx = interp.get_input_details()[0]["index"]
    out_det = interp.get_output_details()[0]
    out_idx = out_det["index"]
    scale, zp = out_det["quantization"]

    raw_ok = 0
    final_ok = 0
    errs = []
    for q, y in zip(questions, labels):
        nq = nlu.normalize(q)
        ids = encode_batch([nq], w2i)
        interp.set_tensor(in_idx, ids)
        interp.invoke()
        out = interp.get_tensor(out_idx)[0]
        logits = (out.astype(np.float32) - zp) * scale if scale > 0 else out.astype(np.float32)
        pred_raw = int(logits.argmax())
        info = nlu.analyze_entities(nq)
        pred_final = nlu.post_override_intent(pred_raw, info)
        if pred_raw == y:
            raw_ok += 1
        if pred_final == y:
            final_ok += 1
        else:
            errs.append({
                "q": q,
                "norm": nq,
                "gt": nlu.intents[y],
                "raw": nlu.intents[pred_raw],
                "final": nlu.intents[pred_final],
            })
    n = max(len(questions), 1)
    return raw_ok / n, final_ok / n, errs


def main() -> None:
    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lex = load_lexicon()
    nlu = PythonNLU(lex)

    print("[1/5] Emitting C lexicon header -> main/nlu_lexicon.h...")
    emit_c_lexicon_header(nlu, FW_MAIN / "nlu_lexicon.h")
    print(f"  Repl rules: {len(nlu.teencode_rules)} | Entities: {len(nlu.entity_rules)} | Attr cues: {len(nlu.attr_rules)}")

    print("[2/5] Generating balanced contrastive training set & 220 handwritten test set...")
    xs, ys, gs = generate_training_dataset(nlu, seed=42)
    hw220 = build_handwritten_220_test(nlu)
    with open(REPORTS_DIR / "handwritten_220_test.json", "w", encoding="utf-8") as f:
        json.dump(hw220, f, ensure_ascii=False, indent=2)

    # Split unseen template groups (~15% val)
    uniq_g = sorted(set(gs))
    rng = random.Random(2026)
    rng.shuffle(uniq_g)
    val_groups = set(uniq_g[: max(8, len(uniq_g) // 7)])
    tr_idx = [i for i, g in enumerate(gs) if g not in val_groups]
    va_idx = [i for i, g in enumerate(gs) if g in val_groups]

    tr_x = [xs[i] for i in tr_idx]
    tr_y = ys[tr_idx]
    va_x = [xs[i] for i in va_idx]
    va_y = ys[va_idx]

    vocab_words = build_vocab(xs, nlu)
    w2i = {w: i + 2 for i, w in enumerate(vocab_words)}
    V = len(vocab_words) + 2
    print(f"  Train: {len(tr_x)} | Unseen-template Val: {len(va_x)} | Vocab words: {len(vocab_words)} (V={V})")

    print("[3/5] Training TextCNN_PT...")
    torch.manual_seed(0)
    np.random.seed(0)
    model = TextCNN_PT(V=V, E=64, NF=96, K=(1, 2, 3, 4), C=5, p=0.35)
    n_params = sum(p.numel() for p in model.parameters())
    n_state = sum(t.numel() for t in model.state_dict().values())
    assert n_params <= 200_000 and n_state <= 200_000, (n_params, n_state)
    print(f"  TextCNN_PT params: {n_params:,} (state_dict: {n_state:,})")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 14
    bs = 128
    steps = epochs * ((len(tr_x) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    va_ids = torch.from_numpy(encode_batch(va_x, w2i)).long()
    best_acc = -1.0
    best_sd = None
    drop_rng = random.Random(7)

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(tr_x))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            xb = torch.from_numpy(encode_batch([tr_x[k] for k in idx], w2i, word_dropout=0.10, rng=drop_rng)).long()
            yb = torch.from_numpy(tr_y[idx]).long()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            logits = []
            for s in range(0, len(va_ids), 512):
                logits.append(model(va_ids[s:s + 512]))
            preds = torch.cat(logits, 0).argmax(1).numpy()
            acc = float((preds == va_y).mean())
        if acc >= best_acc:
            best_acc = acc
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) in (1, 5, 10, epochs):
            print(f"  Epoch {ep+1:02d}/{epochs}: unseen-template val raw acc = {acc:.4f} (best {best_acc:.4f})")

    # Fine-tune 3 epochs on full (tr+va) starting from best_sd with low LR so deployment model knows all templates
    model.load_state_dict(best_sd)
    opt_ft = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    for _ in range(3):
        model.train()
        perm = np.random.permutation(len(xs))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            xb = torch.from_numpy(encode_batch([xs[k] for k in idx], w2i, word_dropout=0.08, rng=drop_rng)).long()
            yb = torch.from_numpy(ys[idx]).long()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt_ft.zero_grad()
            loss.backward()
            opt_ft.step()
    model.eval()

    out_models_dir = FW_MAIN / "models"
    torch.save(model.state_dict(), REPORTS_DIR / "textcnn_v2.pt")
    with open(REPORTS_DIR / "vocab_v2.json", "w", encoding="utf-8") as f:
        json.dump({"vocab_words": vocab_words, "max_len": SEQ_LEN, "intents": nlu.intents, "params": n_params}, f, ensure_ascii=False, indent=2)

    print("[4/5] Exporting Keras INT8 with 500 real calibration utterances...")
    calib_sample = [xs[i] for i in np.linspace(0, len(xs) - 1, 500, dtype=int)]
    calib_ids = encode_batch(calib_sample, w2i)
    tflite_bytes = export_keras_int8(model, V=V, calib_ids=calib_ids)
    tfl_path = REPORTS_DIR / "textcnn_v2_int8.tflite"
    tfl_path.write_bytes(tflite_bytes)
    emit_cc_array(tflite_bytes, "textcnn_model", out_models_dir)
    emit_vocab_cc(vocab_words, out_models_dir)
    print(f"  Wrote textcnn_model.cc/.h ({len(tflite_bytes)/1024:.1f} KB) + vocab.cc/.h ({len(vocab_words)} words) -> {out_models_dir}")

    print("[5/5] Evaluating INT8 TFLite + NLU overrides on Unseen-Val & 220 Handwritten Benchmark...")
    interp = tf.lite.Interpreter(model_path=str(tfl_path))
    interp.allocate_tensors()

    va_raw, va_fin, _ = eval_pipeline(nlu, interp, w2i, va_x, va_y.tolist())
    hw_qs = [c["question"] for c in hw220]
    hw_ys = [nlu.intents.index(c["intent"]) for c in hw220]
    hw_raw, hw_fin, hw_errs = eval_pipeline(nlu, interp, w2i, hw_qs, hw_ys)

    # Category breakdown on handwritten 220
    cat_stats = {}
    for cat in sorted({c["category"] for c in hw220}):
        sub = [c for c in hw220 if c["category"] == cat]
        _, c_fin, _ = eval_pipeline(nlu, interp, w2i, [c["question"] for c in sub], [nlu.intents.index(c["intent"]) for c in sub])
        cat_stats[cat] = {"count": len(sub), "acc": round(c_fin, 4)}

    metrics = {
        "params_parameters": n_params,
        "params_state_dict": n_state,
        "tflite_bytes": len(tflite_bytes),
        "vocab_len": len(vocab_words),
        "unseen_template_val_raw_acc": round(best_acc, 4),
        "full_ft_val_int8_final_acc": round(va_fin, 4),
        "handwritten_220_raw_int8_acc": round(hw_raw, 4),
        "handwritten_220_final_int8_acc": round(hw_fin, 4),
        "handwritten_category_acc": cat_stats,
        "handwritten_errors": hw_errs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(REPORTS_DIR / "nlu_intent_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"  Handwritten 220 INT8 Accuracy: raw={hw_raw*100:.2f}% -> with NLU rules={hw_fin*100:.2f}% (errors={len(hw_errs)})")
    for k, v in cat_stats.items():
        print(f"    - {k:20s}: {v['acc']*100:6.2f}% ({v['count']} cases)")
    if hw_errs:
        print("  Sample errors:", hw_errs[:5])


if __name__ == "__main__":
    main()
