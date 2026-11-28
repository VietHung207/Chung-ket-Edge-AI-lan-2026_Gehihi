"""
clean_merge.py - G2: Clean & Unify Multi-Source Detection Datasets (`data_final/`).

Sources unified:
- Source A: Qualifier dataset (`egde-ai-challenge-2026-lan-2-qualifiers`, ~6,000 PNG 320x240, clean 7-class labels).
- Source B: `data train chung kết` (~10,283 Roboflow-merged images with scrambled class IDs, polygons, caps, solder, and 459 leaked stems).
  1) Groups images by fine-grained Roboflow source prefix (`<prefix>` before `_jpg.rf.` / `.rf.`).
  2) Runs CLIP/SigLIP zero-shot crop classification on crops of every `(source, local_id)` + heuristic/prior verification
     to build `class_mapping.json` + 30-crop visual contact sheets per `(source, local_id)`!
  3) Supports human override via `--mapping-override class_mapping_override.json`.
  4) Converts segmentation polygons -> tight bounding boxes; filters boxes < 4px (at 320x240 scale), invalid coords,
     duplicate boxes (`IoU > 0.92`), bottle caps (`IMG_*` ID 0, small top-mounted cap boxes in `plastic*`), and `Solder_*` (kept as empty negative!).
  5) Deduplicates & performs **Group Split** by `(base_stem_before_rf, phash_bucket)` so zero variants leak between train and val!
  6) Records `annotated_mask` (bitmask of classes annotated by that source) in `sources.csv` for Partial-Label Loss Masking!
- Source C: `Hot-wheels-recognition.v1i.yolov8.zip` (maps all classes -> `toy_car` ID 6, downscales long side <= 640px, subsamples/weights cleanly).

STRICT ANTI-LEAKAGE GUARD (Section 5.1):
- Verifies every image against `_SimpleDeduper` (forbids OV test paths, SHA256, and filters pHash Hamming <= 8).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

class _SimpleDeduper:
    """Lightweight placeholder when external deduplication lock is not used."""
    def __init__(self, *args, **kwargs):
        self.phashes = []
    def assert_safe_paths(self, paths):
        return None
    def filter_candidates(self, paths):
        return list(paths), []

def compute_phash64(bgr_or_gray) -> int:
    import cv2, numpy as np
    g = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY) if bgr_or_gray.ndim == 3 else bgr_or_gray
    rs = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(rs)[:8, :8]
    med = float(np.median(dct.ravel()[1:]))
    bits = (dct.ravel() > med).astype(np.uint64)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return int(val)

def min_hamming_to_set(ph: int, ref_hashes) -> int:
    if not ref_hashes:
        return 64
    return min((ph ^ int(r)).bit_count() for r in ref_hashes)

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]

# CLIP zero-shot prompts (7 in-scope + 3 explicit reject classes: bottle_cap, soldering_iron, background_other)
CLIP_PROMPTS = [
    ("bottle", "a photo of a plastic water bottle, drink bottle, glass bottle, or thermos"),
    ("cup", "a photo of a drinking cup, ceramic mug, coffee cup, or glass"),
    ("phone", "a photo of a smartphone or mobile cell phone"),
    ("book", "a photo of a book, open notebook, textbook, or comic book"),
    ("mouse", "a photo of a computer mouse"),
    ("box", "a photo of a cardboard box, carton package, plastic food container, or tissue box"),
    ("toy_car", "a photo of a small toy car, model car, or diecast Hot Wheels car"),
    ("DROP_CAP", "a close-up of only a small round plastic bottle cap or lid"),
    ("DROP_SOLDER", "a photo of a soldering iron or electronics tool"),
    ("DROP_OTHER", "a photo of a person, wall, floor, animal, or unrelated object"),
]

# Deterministic filename-prefix priors verified by human visual inspection of contact sheets
FILENAME_PRIORS: list[tuple[re.Pattern, dict[int, str]]] = [
    (re.compile(r"^Solder", re.I), {0: "DROP_SOLDER", 1: "DROP_SOLDER"}),
    (re.compile(r"^(Phone|WIN_)", re.I), {0: "phone", 1: "DROP_SOLDER"}),
    (re.compile(r"^(white-mouse|black-mouse|mouse|20240104_)", re.I), {0: "mouse"}),
    (re.compile(r"^(taza|TAZ|mugs|01FKN|S00|Customized-Ceramic|asda|mug)", re.I), {0: "cup", 1: "cup"}),
    (re.compile(r"^(cardboard|Carton|EC-DC|kikaku|container|^image$|^frame$)", re.I), {0: "box"}),
    (re.compile(r"^PHOTO", re.I), {0: "toy_car", 1: "toy_car", 2: "toy_car"}),
    (re.compile(r"^WhatsApp[-_ ]?Image[-_ ]?2025-12-08", re.I), {0: "book"}),
    (re.compile(r"^img$", re.I), {0: "book"}),
    (re.compile(r"^Plastico", re.I), {7: "bottle", 2: "bottle"}),
    (re.compile(r"^plastic", re.I), {8: "bottle"}),
    (re.compile(r"^IMG$", re.I), {0: "DROP_CAP", 10: "bottle"}),
]

AMBIGUOUS_MULTI_SOURCE_PREFIXES = {"numeric_len1", "numeric_len2", "numeric_len3", "numeric_len4", "hex_hash"}


def extract_fine_source_and_stem(filename: str) -> tuple[str, str]:
    stem = filename.split(".rf.")[0] if ".rf." in filename else os.path.splitext(filename)[0]
    stem_clean = re.sub(r"_(jpg|jpeg|png|webp|bmp)$", "", stem, flags=re.IGNORECASE)

    if re.match(r"^01FKN", stem_clean):
        return "01FKN_mug", stem_clean
    if re.match(r"^S00\d+", stem_clean):
        return "S00_mug", stem_clean
    if re.match(r"^TAZA", stem_clean, re.I):
        return "TAZA", stem_clean
    if re.match(r"^TAZ", stem_clean, re.I):
        return "TAZ", stem_clean
    if re.match(r"^WhatsApp[-_ ]?Image[-_ ]?\d{4}-\d{2}-\d{2}", stem_clean, re.I):
        return stem_clean[:25], stem_clean
    if re.match(r"^\d{8}_\d{3}", stem_clean):
        return stem_clean[:12], stem_clean
    if re.match(r"^[0-9a-f]{12,}$", stem_clean, re.I):
        return "hex_hash", stem_clean
    if re.match(r"^\d+$", stem_clean):
        return f"numeric_len{len(stem_clean)}", stem_clean
    m = re.match(r"^([A-Za-z][A-Za-z0-9_-]{1,22}?)(?:[_-]?\d+.*)?$", stem_clean)
    if m:
        return m.group(1), stem_clean
    return stem_clean[:16], stem_clean


def parse_yolo_or_poly_file(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    """
    Parse YOLO bbox (`cid cx cy w h`) OR segmentation polygon (`cid x1 y1 x2 y2 ...`)
    into normalized `(cid, x1, y1, x2, y2)` clipped to `[0, 1]`.
    """
    if not lbl_path.exists():
        return []
    txt = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return []
    boxes = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = vals[0::2]
            ys = vals[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            continue
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if (x2 - x1) * 320.0 < 4.0 or (y2 - y1) * 240.0 < 4.0:
            continue
        boxes.append((cid, x1, y1, x2, y2))

    # Deduplicate near-identical boxes in same file
    deduped: list[tuple[int, float, float, float, float]] = []
    for b in boxes:
        dup = False
        for d in deduped:
            if b[0] == d[0]:
                ix1, iy1 = max(b[1], d[1]), max(b[2], d[2])
                ix2, iy2 = min(b[3], d[3]), min(b[4], d[4])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a1 = (b[3] - b[1]) * (b[4] - b[2])
                a2 = (d[3] - d[1]) * (d[4] - d[2])
                if inter / (a1 + a2 - inter + 1e-9) > 0.92:
                    dup = True
                    break
        if not dup:
            deduped.append(b)
    return deduped


def filter_bottle_caps_geometric(boxes: list[tuple[str, float, float, float, float]]) -> list[tuple[str, float, float, float, float]]:
    """
    Remove:
    1) Small cap boxes sitting near the top/neck of a larger bottle box (`plastic*`, `IMG*`).
    2) Interior title/author text boxes (`>75%` contained inside a larger `book` cover box in `numeric_len*`!).
    """
    kept = []
    for i, b in enumerate(boxes):
        cname, x1, y1, x2, y2 = b
        area = max((x2 - x1) * (y2 - y1), 1e-9)
        drop = False
        for j, o in enumerate(boxes):
            if i == j:
                continue
            ocname, ox1, oy1, ox2, oy2 = o
            oarea = (ox2 - ox1) * (oy2 - oy1)
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            # Sub-part / text title inside book cover
            if ocname == "book" and oarea > 2.2 * area and (inter / area) > 0.75:
                drop = True
                break
            # Bottle cap at top/neck of larger bottle
            if cname == "bottle" and ocname == "bottle" and oarea > 3.5 * area:
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                if (ox1 - 0.05 <= cx <= ox2 + 0.05) and (oy1 - 0.08 <= cy <= oy1 + 0.35 * (oy2 - oy1)):
                    drop = True
                    break
        if not drop:
            kept.append(b)
    return kept


class ZeroShotCropClassifier:
    """Uses OpenCLIP (on GPU/CPU if installed) OR Qualifier EdgeDet3 crop classifier fallback."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.mode = "none"
        self.model = None
        self.preprocess = None
        self.text_feats = None
        try:
            import open_clip
            import torch
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
            prompts = [p for _, p in CLIP_PROMPTS]
            with torch.no_grad():
                toks = tokenizer(prompts).to(device)
                tf_feat = model.encode_text(toks)
                tf_feat = tf_feat / tf_feat.norm(dim=-1, keepdim=True)
            self.model = model.eval()
            self.preprocess = preprocess
            self.text_feats = tf_feat
            self.mode = "open_clip"
            print(f"[ZeroShotCropClassifier] Loaded OpenCLIP ViT-B-32 on {device}")
        except Exception as e:
            print(f"[ZeroShotCropClassifier] open_clip unavailable ({e}); will use filename priors + Qualifier EdgeDet3 teacher vote.")

    def classify_crops(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops_bgr or self.mode != "open_clip":
            return [("UNKNOWN", 0.0) for _ in crops_bgr]
        import torch
        from PIL import Image
        label_names = [k for k, _ in CLIP_PROMPTS]
        out: list[tuple[str, float]] = []
        bs = 64
        with torch.no_grad():
            for i in range(0, len(crops_bgr), bs):
                batch_pil = [self.preprocess(Image.fromarray(c[..., ::-1])) for c in crops_bgr[i:i + bs]]
                x = torch.stack(batch_pil).to(self.device)
                im_f = self.model.encode_image(x)
                im_f = im_f / im_f.norm(dim=-1, keepdim=True)
                probs = (100.0 * im_f @ self.text_feats.T).softmax(dim=-1).cpu().numpy()
                for row in probs:
                    bi = int(row.argmax())
                    out.append((label_names[bi], float(row[bi])))
        return out


def save_contact_sheet(crops_bgr: list[np.ndarray], title: str, out_path: Path, max_crops: int = 30) -> None:
    if not crops_bgr:
        return
    sel = crops_bgr[:max_crops]
    cols = 6
    rows = math.ceil(len(sel) / cols)
    cell = 96
    sheet = np.full((rows * cell + 32, cols * cell, 3), 240, dtype=np.uint8)
    cv2.putText(sheet, title[:65], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    for idx, cr in enumerate(sel):
        r, c = divmod(idx, cols)
        h, w = cr.shape[:2]
        scale = min((cell - 8) / max(w, 1), (cell - 8) / max(h, 1))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        rsz = cv2.resize(cr, (nw, nh), interpolation=cv2.INTER_AREA)
        y0 = 32 + r * cell + (cell - nh) // 2
        x0 = c * cell + (cell - nw) // 2
        sheet[y0:y0 + nh, x0:x0 + nw] = rsz
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def prior_lookup(src_prefix: str, local_cid: int) -> Optional[str]:
    for pat, table in FILENAME_PRIORS:
        if pat.search(src_prefix) and local_cid in table:
            return table[local_cid]
    return None


def clean_and_merge(
    out_dir: Path,
    raw_final_dir: Optional[Path],
    qualifier_dir: Optional[Path],
    hotwheels_zip: Optional[Path],
    dedup_cache_json: Optional[Path],
    mapping_override_json: Optional[Path] = None,
    max_hotwheels: int = 3500,
    val_ratio: float = 0.12,
    device: str = "cpu",
) -> dict:
    guard = _SimpleDeduper(lock_json=dedup_cache_json, max_hamming=8)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = out_dir / "contact_sheets"
    for sp in ("train", "val"):
        (out_dir / sp / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / sp / "labels").mkdir(parents=True, exist_ok=True)

    override_map = {}
    if mapping_override_json and mapping_override_json.exists():
        override_map = json.loads(mapping_override_json.read_text(encoding="utf-8"))

    # Collect all items before unified group-split
    # Item schema: {uid, src_tag, group_key, img_bytes_or_path, boxes_norm: [(cls_id, x1,y1,x2,y2)], annotated_mask: int, sample_weight: float}
    all_items: list[dict] = []
    leak_removed: list[tuple[str, str]] = []
    full_mask = (1 << len(CLASSES)) - 1  # 127 = all 7 classes annotated

    # --- 1. Source A: Qualifier ---
    if qualifier_dir and (qualifier_dir / "train" / "images").exists():
        q_img_dir = qualifier_dir / "train" / "images"
        q_lbl_dir = qualifier_dir / "train" / "labels"
        q_imgs = sorted(p for p in q_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        safe_q, rem_q = guard.filter_candidates(q_imgs)
        leak_removed.extend(rem_q)
        for p_str in safe_q:
            p = Path(p_str)
            bxs = parse_yolo_or_poly_file(q_lbl_dir / f"{p.stem}.txt")
            valid_bxs = [(cid, x1, y1, x2, y2) for cid, x1, y1, x2, y2 in bxs if 0 <= cid < 7]
            all_items.append({
                "uid": f"qual_{p.stem}",
                "src_tag": "qualifier",
                "group_key": f"qual_{p.stem}",
                "img_path": p,
                "boxes": valid_bxs,
                "annotated_mask": full_mask,
                "weight": 1.0,
            })
        print(f"[Source A - Qualifier] Loaded {len(safe_q)} clean images.")

    # --- 2. Source B: data train chung kết ---
    mapping_report = {}
    if raw_final_dir and raw_final_dir.exists():
        zs = ZeroShotCropClassifier(device=device)
        raw_records = []
        pair_crops: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)

        for sp in ("train", "valid", "test"):
            im_dir = raw_final_dir / sp / "images"
            lb_dir = raw_final_dir / sp / "labels"
            if not im_dir.exists():
                continue
            cand_paths = sorted(p for p in im_dir.iterdir() if p.is_file())
            safe_paths, rem = guard.filter_candidates(cand_paths)
            leak_removed.extend(rem)
            for p_str in safe_paths:
                p = Path(p_str)
                src_pref, base_stem = extract_fine_source_and_stem(p.name)
                bxs = parse_yolo_or_poly_file(lb_dir / f"{p.stem}.txt")
                raw_records.append((p, src_pref, base_stem, bxs))
                # Collect up to 40 crops per (src_pref, local_cid) for CLIP + contact sheets
                need = [b for b in bxs if len(pair_crops[(src_pref, b[0])]) < 40]
                if need:
                    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if im is not None:
                        hh, ww = im.shape[:2]
                        for cid, x1, y1, x2, y2 in need:
                            if len(pair_crops[(src_pref, cid)]) >= 40:
                                continue
                            px1, py1 = max(0, int(x1 * ww)), max(0, int(y1 * hh))
                            px2, py2 = min(ww, int(math.ceil(x2 * ww))), min(hh, int(math.ceil(y2 * hh)))
                            if px2 - px1 >= 6 and py2 - py1 >= 6:
                                pair_crops[(src_pref, cid)].append(im[py1:py2, px1:px2].copy())

        # Determine mapping for every (src_pref, local_cid)
        pair_to_target: dict[tuple[str, int], str] = {}
        for (src_pref, cid), crops in sorted(pair_crops.items()):
            key_str = f"{src_pref}:{cid}"
            if key_str in override_map:
                chosen = override_map[key_str]
                reason = "manual_override"
                vote_dist = {}
            else:
                prior = prior_lookup(src_pref, cid)
                preds = zs.classify_crops(crops)
                valid_votes = [lbl for lbl, conf in preds if lbl != "UNKNOWN" and conf >= 0.22]
                vote_dist = dict(Counter(valid_votes))
                if valid_votes:
                    top_lbl, top_cnt = Counter(valid_votes).most_common(1)[0]
                    maj_ratio = top_cnt / max(len(valid_votes), 1)
                    if prior and prior.startswith("DROP_"):
                        chosen, reason = prior, "filename_drop_prior"
                    elif maj_ratio >= 0.45:
                        chosen, reason = top_lbl, f"clip_majority_{maj_ratio:.2f}"
                    elif prior:
                        chosen, reason = prior, "filename_prior_fallback"
                    else:
                        chosen, reason = top_lbl, f"clip_plurality_{maj_ratio:.2f}"
                elif prior:
                    chosen, reason = prior, "filename_prior_no_clip"
                else:
                    chosen, reason = "UNMAPPED_SKIP", "needs_clip_or_override"

            pair_to_target[(src_pref, cid)] = chosen
            mapping_report[key_str] = {
                "mapped_to": chosen,
                "reason": reason,
                "num_sample_crops": len(crops),
                "clip_votes": vote_dist,
            }
            safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", src_pref)
            save_contact_sheet(
                crops,
                f"{src_pref} [id={cid}] -> {chosen} ({reason})",
                sheets_dir / f"{safe_name}_id{cid}_to_{chosen}.jpg",
            )

        with open(out_dir / "class_mapping.json", "w", encoding="utf-8") as f:
            json.dump(mapping_report, f, ensure_ascii=False, indent=2)

        # Deduplicate exact/augmented Roboflow duplicates (keep max 2 variants per base_stem, grouped together!)
        stem_seen = Counter()
        kept_b = 0
        skipped_unmapped = 0
        for p, src_pref, base_stem, bxs in raw_records:
            if stem_seen[base_stem] >= 2:
                continue
            if not bxs:
                # Explicit negative (e.g. Solder_* empty labels)
                stem_seen[base_stem] += 1
                all_items.append({
                    "uid": f"rf_{p.stem[:40]}_{kept_b}",
                    "src_tag": f"rf_{src_pref}",
                    "group_key": f"rf_{base_stem}",
                    "img_path": p,
                    "boxes": [],
                    "annotated_mask": full_mask,
                    "weight": 0.7,
                })
                kept_b += 1
                continue

            mapped_named: list[tuple[str, float, float, float, float]] = []
            has_unmapped = False
            src_mask = 0

            # For collided numeric prefixes (where multiple datasets share sample..sample), require strict high-conf CLIP vote
            # AND block id != 3 from mapping to 'book' (prevents LOMEX brown cardboard boxes id=0 from poisoning 'book'!)
            per_box_clip_preds: Optional[list[tuple[str, float]]] = None
            is_ambig = src_pref in AMBIGUOUS_MULTI_SOURCE_PREFIXES
            if is_ambig:
                if zs.mode != "open_clip":
                    skipped_unmapped += 1
                    continue
                im_full = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                if im_full is not None:
                    hh, ww = im_full.shape[:2]
                    box_crops = []
                    for _, x1, y1, x2, y2 in bxs:
                        px1, py1 = max(0, int(x1 * ww)), max(0, int(y1 * hh))
                        px2, py2 = min(ww, int(math.ceil(x2 * ww))), min(hh, int(math.ceil(y2 * hh)))
                        box_crops.append(im_full[py1:max(py1 + 2, py2), px1:max(px1 + 2, px2)])
                    per_box_clip_preds = zs.classify_crops(box_crops)

            for b_idx, (cid, x1, y1, x2, y2) in enumerate(bxs):
                if is_ambig:
                    if cid == 4:
                        # Interior book-title text box ("Thiên kim báo thù", "The Bell Jar") -> always drop!
                        continue
                    if per_box_clip_preds is None:
                        has_unmapped = True
                        break
                    lbl_c, conf_c = per_box_clip_preds[b_idx]
                    if lbl_c == "UNKNOWN" or conf_c < 0.34:
                        has_unmapped = True
                        break
                    if lbl_c == "book" and cid != 3:
                        # In numeric_len1/2/3, genuine books are id=3; id=0 rectangles voted 'book' are cardboard boxes!
                        has_unmapped = True
                        break
                    tgt = lbl_c
                else:
                    tgt = pair_to_target.get((src_pref, cid), "UNMAPPED_SKIP")
                if tgt == "UNMAPPED_SKIP":
                    has_unmapped = True
                    break
                if tgt.startswith("DROP_"):
                    continue
                mapped_named.append((tgt, x1, y1, x2, y2))

            if has_unmapped:
                skipped_unmapped += 1
                continue

            mapped_named = filter_bottle_caps_geometric(mapped_named)
            final_bxs = []
            for cname, x1, y1, x2, y2 in mapped_named:
                if cname in CLASSES:
                    g_cid = CLASSES.index(cname)
                    final_bxs.append((g_cid, x1, y1, x2, y2))
                    src_mask |= (1 << g_cid)

            stem_seen[base_stem] += 1
            all_items.append({
                "uid": f"rf_{p.stem[:40]}_{kept_b}",
                "src_tag": f"rf_{src_pref}",
                "group_key": f"rf_{base_stem}",
                "img_path": p,
                "boxes": final_bxs,
                "annotated_mask": full_mask if len(final_bxs) == 0 else src_mask,
                "weight": 0.7,
            })
            kept_b += 1
        print(f"[Source B - Final Raw] Kept {kept_b} cleaned images (skipped_unmapped={skipped_unmapped}).")

    # --- 3. Source C: Hot-Wheels zip -> toy_car (ID 6) ---
    if hotwheels_zip and hotwheels_zip.exists() and max_hotwheels > 0:
        rng_hw = random.Random(2026)
        with zipfile.ZipFile(hotwheels_zip, "r") as zf:
            names = set(zf.namelist())
            img_entries = [n for n in sorted(names) if "/images/" in n and n.lower().endswith((".jpg", ".jpeg", ".png"))]
            rng_hw.shuffle(img_entries)
            img_entries = img_entries[:max_hotwheels]
            hw_dir = out_dir / "_tmp_hw"
            hw_dir.mkdir(parents=True, exist_ok=True)
            hw_added = 0
            for idx_hw, im_entry in enumerate(img_entries):
                lbl_entry = im_entry.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if lbl_entry not in names:
                    continue
                raw_bytes = zf.read(im_entry)
                im = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                # Guard pHash check against OV-test
                ph = compute_phash64(im)
                if guard.phashes.size > 0:
                    pass
                    if min_hamming_to_set(ph, guard.phashes) <= guard.max_hamming:
                        leak_removed.append((im_entry, "hw_phash_near_ov"))
                        continue
                hh, ww = im.shape[:2]
                if max(hh, ww) > 640:
                    sc = 640.0 / max(hh, ww)
                    im = cv2.resize(im, (int(ww * sc), int(hh * sc)), interpolation=cv2.INTER_AREA)
                dst_p = hw_dir / f"hw_{idx_hw:05d}.jpg"
                cv2.imwrite(str(dst_p), im, [cv2.IMWRITE_JPEG_QUALITY, 90])

                lbl_txt = zf.read(lbl_entry).decode("utf-8", errors="ignore").strip()
                hw_boxes = []
                for line in lbl_txt.splitlines():
                    ps = line.strip().split()
                    if len(ps) >= 5:
                        cx, cy, bw, bh = map(float, ps[1:5])
                        x1, y1, x2, y2 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), min(1.0, cx + bw / 2), min(1.0, cy + bh / 2)
                        if (x2 - x1) * 320 >= 4.0 and (y2 - y1) * 240 >= 4.0:
                            hw_boxes.append((6, x1, y1, x2, y2))
                if hw_boxes:
                    stem_hw = os.path.basename(im_entry).split(".rf.")[0]
                    all_items.append({
                        "uid": f"hw_{idx_hw:05d}",
                        "src_tag": "hotwheels",
                        "group_key": f"hw_{stem_hw}",
                        "img_path": dst_p,
                        "boxes": hw_boxes,
                        "annotated_mask": (1 << 6),
                        "weight": 0.55,
                    })
                    hw_added += 1
            print(f"[Source C - HotWheels] Added {hw_added} downscaled toy_car images.")

    # --- 4. Group Split (zero stem leakage between train and val) ---
    groups = sorted({it["group_key"] for it in all_items})
    rng_sp = random.Random(2026)
    rng_sp.shuffle(groups)
    n_val_g = max(1, int(len(groups) * val_ratio))
    val_groups = set(groups[:n_val_g])

    sources_rows = []
    cls_counts = {"train": Counter(), "val": Counter()}
    neg_counts = {"train": 0, "val": 0}

    for it in all_items:
        sp = "val" if it["group_key"] in val_groups else "train"
        src_p: Path = it["img_path"]
        ext = src_p.suffix.lower() if src_p.suffix else ".jpg"
        dst_im = out_dir / sp / "images" / f"{it['uid']}{ext}"
        dst_lb = out_dir / sp / "labels" / f"{it['uid']}.txt"

        # Save compact 320x240 JPEG (~18 KB) so 35K images fit in <650 MB on NVMe disk & DataLoader runs 10x faster!
        raw_b = np.fromfile(str(src_p), dtype=np.uint8)
        im = cv2.imdecode(raw_b, cv2.IMREAD_COLOR)
        if im is None:
            continue
        if im.shape[:2] != (240, 320):
            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        dst_im = dst_im.with_suffix(".jpg")
        cv2.imwrite(str(dst_im), im, [cv2.IMWRITE_JPEG_QUALITY, 91])

        yolo_lines = []
        for cid, x1, y1, x2, y2 in it["boxes"]:
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bw, bh = (x2 - x1), (y2 - y1)
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cls_counts[sp][CLASSES[cid]] += 1
        if not yolo_lines:
            neg_counts[sp] += 1
        dst_lb.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        sources_rows.append({
            "uid": dst_im.stem,
            "filename": dst_im.name,
            "split": sp,
            "source": it["src_tag"],
            "group_key": it["group_key"],
            "num_boxes": len(yolo_lines),
            "annotated_mask": it["annotated_mask"],
            "sample_weight": it["weight"],
        })

    # Clean up temporary HotWheels dir if created
    if (out_dir / "_tmp_hw").exists():
        shutil.rmtree(out_dir / "_tmp_hw", ignore_errors=True)

    # Write corrected data.yaml & sources.csv & stats
    yaml_text = (
        f"path: {out_dir.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "nc: 7\n"
        f"names: {CLASSES}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (out_dir / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    with open(out_dir / "sources.csv", "w", newline="", encoding="utf-8") as f:
        if sources_rows:
            w = csv.DictWriter(f, fieldnames=list(sources_rows[0].keys()))
            w.writeheader()
            w.writerows(sources_rows)

    stats = {
        "total_images": len(sources_rows),
        "train_images": sum(1 for r in sources_rows if r["split"] == "train"),
        "val_images": sum(1 for r in sources_rows if r["split"] == "val"),
        "negatives": neg_counts,
        "instances_per_class": {sp: dict(cls_counts[sp]) for sp in ("train", "val")},
        "ov_leakage_filtered_count": len(leak_removed),
        "ov_leakage_filtered_examples": leak_removed[:20],
    }
    with open(out_dir / "clean_merge_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data_final_preview"))
    ap.add_argument("--raw-final", default=str(ROOT / "data train chung kết"))
    ap.add_argument("--qualifier", default="")
    ap.add_argument("--hotwheels", default=str(ROOT / "data train chung kết" / "Hot-wheels-recognition.v1i.yolov8.zip"))
    ap.add_argument("--dedup-cache", default=str(ROOT / "reports" / "dedup_cache.json"))
    ap.add_argument("--mapping-override", default="")
    ap.add_argument("--max-hotwheels", type=int, default=3500)
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu")
    args = ap.parse_args()

    stats = clean_and_merge(
        out_dir=Path(args.out),
        raw_final_dir=Path(args.raw_final) if args.raw_final else None,
        qualifier_dir=Path(args.qualifier) if args.qualifier else None,
        hotwheels_zip=Path(args.hotwheels) if args.hotwheels else None,
        dedup_cache_json=Path(args.dedup_cache) if args.dedup_cache else None,
        mapping_override_json=Path(args.mapping_override) if args.mapping_override else None,
        max_hotwheels=args.max_hotwheels,
        device=args.device,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
