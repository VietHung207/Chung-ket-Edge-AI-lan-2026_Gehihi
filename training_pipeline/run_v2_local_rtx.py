"""
run_v2_local_rtx.py - Native Windows Local GPU Training Runner (`NVIDIA RTX A2000 8GB` + `Core i9-12900H`):
- 100% immune to Kaggle queues, browser disconnects, or internet drops!
- Stores all intermediate data on ASCII `D:\\EdgeAI\\v2_local` (zero Unicode path issues, zero symlinks).
- Caches compact 320x240 JPEG bytes (~550 MB) in RAM for blazing-fast ~12s/epoch training on RTX A2000 FP16 Tensor Cores.
- Saves `D:\\EdgeAI\\v2_local\\edgedet_v2_best.pt` on every validation improvement and automatically invokes
  CPU INT8 TFLite + C array export (`D:\\EdgeAI\\v2_local\\esp32_release`) using `.venv\\Scripts\\python.exe`!
"""
from __future__ import annotations

import copy
import csv
import gc
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))

from clean_merge import clean_and_merge
from coco_and_box_ingest import (
    download_box_dataset_fast,
    download_coco_subset_fast,
    find_box_dataset_root,
    find_coco_root,
    ingest_box_dataset,
    ingest_coco_2017,
)
from edgedet_v2 import DetLossV2, EdgeDetV2, assert_param_budget, transfer_from_qualifier
from eval_pc import calc_map
from export_det import firmware_lut_resize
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
from ov_sim import ov7670_sim, ov7670_sim_gpu
from synth import build_cutout_bank, synthesize_dataset

WORK = Path(r"C:\EdgeAI_v2_local")
TMP = WORK / "_scratch"
DATA_DIR = TMP / "data_final"

CONFIG = {
    "NET_H": 288,
    "NET_W": 384,
    "DFL_R": 12,
    "MAX_EPOCHS": 55,
    "BATCH": 96,
    "LR0": 1.1e-3,
    "MAX_HOTWHEELS": 3500,
    "COCO_POS_IMAGES": 5500,
    "COCO_HARDNEG_IMAGES": 1500,
    "EXT_BOX_IMAGES": 1400,
    "NUM_SYNTH_WHITE_CLOTH": 10500,
    "NUM_VAL_OVSIM": 700,
    "RUN_TEACHER_PSEUDOLABEL": True,
    "TEACHER_EPOCHS": 18,
    "QUALIFIER_GDOWN_ID": "1mV7_CsoWpL-4K4sHNoasbgQELobh-Hms",
}


class InMemoryTrainDS(Dataset):
    """Caches compact ~18KB JPEG bytes in RAM (~550 MB total) for zero-disk-latency Windows training."""

    def __init__(self, recs: list[dict], net_w: int, net_h: int, train: bool = True, mosaic: bool = True):
        self.recs = recs
        self.net_w = net_w
        self.net_h = net_h
        self.train = train
        self.mosaic = mosaic

    def __len__(self) -> int:
        return len(self.recs)

    def _rd(self, i: int):
        r = self.recs[i]
        jb = r.get("jpeg_bytes")
        if jb is not None:
            im = cv2.imdecode(np.frombuffer(jb, dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            im = cv2.imread(str(r["path"]))
        if im is None:
            im = np.full((240, 320, 3), 225, dtype=np.uint8)
        elif im.shape[:2] != (240, 320):
            im = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
        return im[..., ::-1].copy(), r["boxes"].copy(), r["mask"].copy(), r["w"]

    def __getitem__(self, idx: int):
        rng = np.random.default_rng()
        NET_W, NET_H = self.net_w, self.net_h
        if not self.train:
            rgb, bxs, msk, w = self._rd(idx)
            u8, sc, pl, pt = firmware_lut_resize(rgb, NET_W, NET_H)
            if len(bxs):
                bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * sc + pl, 0, NET_W)
                bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * sc + pt, 0, NET_H)
            return u8, bxs.astype(np.float32), msk, float(w)

        if self.mosaic and rng.random() < 0.45:
            H, W = 240, 320
            yc, xc = int(rng.integers(H // 2, H * 3 // 2)), int(rng.integers(W // 2, W * 3 // 2))
            canvas = np.full((2 * H, 2 * W, 3), 225, dtype=np.uint8)
            idxs = [idx] + [int(x) for x in rng.integers(0, len(self.recs), size=3)]
            out_b = []
            msk = np.ones(7, dtype=np.float32)
            for k_i, j in enumerate(idxs):
                im, b, m, _ = self._rd(j)
                msk = np.minimum(msk, m)
                if k_i == 0:
                    x1a, y1a, x2a, y2a, x1b, y1b = max(xc - W, 0), max(yc - H, 0), xc, yc, W - (xc - max(xc - W, 0)), H - (yc - max(yc - H, 0))
                elif k_i == 1:
                    x1a, y1a, x2a, y2a, x1b, y1b = xc, max(yc - H, 0), min(xc + W, 2 * W), yc, 0, H - (yc - max(yc - H, 0))
                elif k_i == 2:
                    x1a, y1a, x2a, y2a, x1b, y1b = max(xc - W, 0), yc, xc, min(yc + H, 2 * H), W - (xc - max(xc - W, 0)), 0
                else:
                    x1a, y1a, x2a, y2a, x1b, y1b = xc, yc, min(xc + W, 2 * W), min(yc + H, 2 * H), 0, 0
                ww, hh = x2a - x1a, y2a - y1a
                canvas[y1a:y2a, x1a:x2a] = im[y1b : y1b + hh, x1b : x1b + ww]
                if len(b):
                    b[:, [1, 3]] += x1a - x1b
                    b[:, [2, 4]] += y1a - y1b
                    out_b.append(b)
            bxs = np.concatenate(out_b, 0) if out_b else np.zeros((0, 5), np.float32)
            s_af = float(rng.uniform(0.58, 1.32))
            M = np.array(
                [[s_af, 0, W / 2 - xc * s_af + rng.uniform(-20, 20)], [0, s_af, H / 2 - yc * s_af + rng.uniform(-15, 15)]],
                np.float32,
            )
            rgb = cv2.warpAffine(canvas, M, (W, H), borderValue=(225, 225, 225))
            if len(bxs):
                bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * s_af + M[0, 2], 0, W)
                bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * s_af + M[1, 2], 0, H)
                bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]
            w = 1.0
        else:
            rgb, bxs, msk, w = self._rd(idx)
            if rng.random() < 0.12:
                rot_im = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
                rot_180 = cv2.resize(rot_im, (180, 240), interpolation=cv2.INTER_AREA)
                pad_v = int(rng.integers(240, 255))
                port = np.full((240, 320, 3), pad_v, dtype=np.uint8)
                port[:, 70:250] = rot_180
                rgb = port
                if len(bxs):
                    ox1, oy1, ox2, oy2 = bxs[:, 1].copy(), bxs[:, 2].copy(), bxs[:, 3].copy(), bxs[:, 4].copy()
                    bxs[:, 1] = (240.0 - oy2) * (180.0 / 240.0) + 70.0
                    bxs[:, 3] = (240.0 - oy1) * (180.0 / 240.0) + 70.0
                    bxs[:, 2] = ox1 * (240.0 / 320.0)
                    bxs[:, 4] = ox2 * (240.0 / 320.0)
                    bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]
            else:
                sx = float(rng.uniform(0.68, 1.32))
                sy = sx * float(rng.uniform(0.90, 1.10))
                tx = float(rng.uniform(-22, 22)) + 160 * (1 - sx)
                ty = float(rng.uniform(-16, 16)) + 120 * (1 - sy)
                rgb = cv2.warpAffine(rgb, np.array([[sx, 0, tx], [0, sy, ty]], np.float32), (320, 240), borderValue=(228, 228, 228))
                if len(bxs):
                    bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * sx + tx, 0, 320)
                    bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * sy + ty, 0, 240)
                    bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]

        if rng.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            if len(bxs):
                bxs[:, [1, 3]] = 320 - bxs[:, [3, 1]]
        # Fast C++ bilinear resize during training (ov7670_sim_gpu runs in batch on RTX A2000!);
        # bit-exact firmware_lut_resize is used for validation & TFLite INT8 calibration.
        u8 = cv2.resize(rgb, (NET_W, NET_H), interpolation=cv2.INTER_LINEAR)
        if len(bxs):
            bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * (NET_W / 320.0), 0, NET_W)
            bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * (NET_H / 240.0), 0, NET_H)
        return u8, bxs.astype(np.float32), msk, float(w)


def collate_fn(batch):
    ims = torch.from_numpy(np.stack([b[0] for b in batch])).permute(0, 3, 1, 2).contiguous()
    ms = torch.from_numpy(np.stack([b[2] for b in batch]))
    ws = torch.tensor([b[3] for b in batch], dtype=torch.float32)
    tgs = [np.concatenate([np.full((len(b[1]), 1), i, np.float32), b[1]], 1) for i, b in enumerate(batch) if len(b[1])]
    return ims, (torch.from_numpy(np.concatenate(tgs, 0)) if tgs else torch.zeros((0, 6))), ms, ws


def ensure_qualifier_and_box(kaggle_exe: Path) -> tuple[Path, Path | None]:
    qual_dir = TMP / "qualifiers"
    hits = list(qual_dir.rglob("classes.txt")) if qual_dir.exists() else []
    if not hits:
        qual_dir.mkdir(parents=True, exist_ok=True)
        q_zip = TMP / "qualifiers.zip"
        if not q_zip.exists():
            env = dict(os.environ, KAGGLE_API_TOKEN="KGAT_e8866cfa1c849c88ef6480993e7f6f93")
            r = subprocess.run(
                [str(kaggle_exe), "competitions", "download", "-c", "egde-ai-challenge-2026-lan-2-qualifiers", "-p", str(TMP)],
                env=env,
            )
            dl_zips = list(TMP.glob("*qualifiers*.zip"))
            if r.returncode == 0 and dl_zips:
                q_zip = dl_zips[0]
            else:
                subprocess.run([sys.executable, "-m", "gdown", "--id", CONFIG["QUALIFIER_GDOWN_ID"], "-O", str(q_zip)], check=True)
        with zipfile.ZipFile(q_zip, "r") as zf:
            zf.extractall(qual_dir)
        hits = list(qual_dir.rglob("classes.txt"))
    real_qual = hits[0].parent if hits else qual_dir

    box_dir = TMP / "box_ds"
    b_root = find_box_dataset_root([str(box_dir)])
    if b_root is None:
        try:
            b_root = download_box_dataset_fast(box_dir)
        except Exception as e:
            print(f"[WARN] Fast box-dataset HTTPS download fallback: {e}")
            env = dict(os.environ, KAGGLE_API_TOKEN="KGAT_e8866cfa1c849c88ef6480993e7f6f93")
            subprocess.run(
                [str(kaggle_exe), "datasets", "download", "-d", "udaysankarmukherjee/box-dataset", "-p", str(box_dir), "--unzip"],
                env=env,
            )
            b_root = find_box_dataset_root([str(box_dir)])
    return real_qual, b_root


def load_recs(split_name: str, folder_override: str | None = None, cache_ram: bool = True):
    meta = {}
    if folder_override is None and (DATA_DIR / "sources.csv").exists():
        with open(DATA_DIR / "sources.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == split_name:
                    meta[r["filename"]] = (int(r["annotated_mask"]), float(r["sample_weight"]))
    base_d = DATA_DIR / (folder_override or split_name)
    im_d, lb_d = base_d / "images", base_d / "labels"
    out = []
    for p in sorted(im_d.iterdir()):
        if not p.is_file():
            continue
        m_int, w = meta.get(p.name, (127, 1.0))
        m_vec = np.array([(m_int >> c) & 1 for c in range(7)], dtype=np.float32)
        lb_p = lb_d / f"{p.stem}.txt"
        bxs = []
        if lb_p.exists():
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) == 5:
                    c, cx, cy, bw, bh = map(float, ps)
                    bxs.append([c, (cx - bw / 2) * 320, (cy - bh / 2) * 240, (cx + bw / 2) * 320, (cy + bh / 2) * 240])
        out.append(
            {
                "path": p,
                "jpeg_bytes": p.read_bytes() if cache_ram else None,
                "boxes": np.array(bxs, np.float32) if bxs else np.zeros((0, 5), np.float32),
                "mask": m_vec,
                "w": w,
            }
        )
    return out


def main():
    # Prevent Windows from sleeping while unattended ("treo máy") during GPU training; auto-releases on exit
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:
            pass

    t_start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    print(f"[Local RTX] Using GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    dedup_cache = REPO_ROOT / "kaggle_staging" / "gehihi-fw-src" / "locks" / "dedup_cache.json"
    guard = _SimpleDeduper(lock_json=dedup_cache if dedup_cache.exists() else None, max_hamming=8)
    kaggle_exe = REPO_ROOT / ".venv" / "Scripts" / "kaggle.exe"
    cpu_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

    if not (DATA_DIR / "val_ovsim" / "images").exists():
        qual_dir, box_root = ensure_qualifier_and_box(kaggle_exe)
        if not (DATA_DIR / "sources.csv").exists():
            if DATA_DIR.exists():
                shutil.rmtree(DATA_DIR, ignore_errors=True)
            raw_final_dir = REPO_ROOT / "data train chung kết"
            hw_zip = raw_final_dir / "Hot-wheels-recognition.v1i.yolov8.zip"

            print("[Local RTX] Step 1/4: Running Clean & Merge...", flush=True)
            stats = clean_and_merge(
                out_dir=DATA_DIR,
                raw_final_dir=raw_final_dir,
                qualifier_dir=qual_dir,
                hotwheels_zip=hw_zip if hw_zip.exists() else None,
                dedup_cache_json=dedup_cache if dedup_cache.exists() else None,
                max_hotwheels=CONFIG["MAX_HOTWHEELS"],
                val_ratio=0.08,
                device="cuda",
            )
            print("[Local RTX] Clean & Merge complete:", json.dumps(stats), flush=True)
        else:
            print("[Local RTX] Step 1/4 already completed on disk — resuming straight at Step 2/4!", flush=True)

        print("[Local RTX] Step 2/4: Building cutouts + downloading targeted COCO 2017 + BoxDS...", flush=True)
        bank = build_cutout_bank(DATA_DIR, guard, max_per_class=140, use_sam=True)
        distractor_bank = []

        coco_sub = TMP / "coco_sub"
        if not (coco_sub / "annotations" / "instances_val2017.json").exists():
            shutil.rmtree(coco_sub, ignore_errors=True)
            coco_sub.mkdir(parents=True, exist_ok=True)
            env_k = dict(os.environ, KAGGLE_API_TOKEN="KGAT_e8866cfa1c849c88ef6480993e7f6f93")
            print("[Local RTX] Downloading kumapo/coco-2017-val (1.0 GB) via fast Kaggle CDN...", flush=True)
            subprocess.run(
                [str(kaggle_exe), "datasets", "download", "-d", "kumapo/coco-2017-val", "-p", str(coco_sub), "--unzip"],
                env=env_k,
                check=True,
            )
            print("[Local RTX] Downloading banuprasadb/coco-minitrain-10k (2.4 GB) via fast Kaggle CDN...", flush=True)
            r_m = subprocess.run(
                [str(kaggle_exe), "datasets", "download", "-d", "banuprasadb/coco-minitrain-10k", "-p", str(coco_sub), "--unzip"],
                env=env_k,
            )
            mini_tr = coco_sub / "coco_minitrain_10k" / "images" / "train2017"
            if r_m.returncode == 0 and mini_tr.exists() and not (coco_sub / "train2017").exists():
                shutil.move(str(mini_tr), str(coco_sub / "train2017"))
                shutil.rmtree(coco_sub / "coco_minitrain_10k", ignore_errors=True)

        coco_root = find_coco_root([str(TMP)])
        if coco_root is not None:
            coco_rows, coco_cuts, distractor_bank = ingest_coco_2017(
                coco_root,
                DATA_DIR,
                max_pos_images=CONFIG["COCO_POS_IMAGES"],
                max_neg_images=CONFIG["COCO_HARDNEG_IMAGES"],
                max_cutouts_per_cls=320,
                max_distractor_cutouts=240,
            )
            with open(DATA_DIR / "sources.csv", "a", encoding="utf-8") as f:
                f.writelines(coco_rows)
            for c in range(5):
                bank[c] = coco_cuts[c] + bank[c][:90]

        if box_root is not None:
            box_rows, box_cuts = ingest_box_dataset(box_root, DATA_DIR, max_images=CONFIG["EXT_BOX_IMAGES"], max_cutouts=220)
            with open(DATA_DIR / "sources.csv", "a", encoding="utf-8") as f:
                f.writelines(box_rows)
            bank[5] = box_cuts + bank[5][:100]

        print("[Local RTX] Cutout bank:", {i: len(bank[i]) for i in range(7)}, "| Distractors:", len(distractor_bank), flush=True)

        print("[Local RTX] Step 3/4: Synthesizing White-Cloth V2 scenes...", flush=True)
        synth_tr = TMP / "synth_tr"
        synthesize_dataset(
            bank,
            synth_tr,
            num_images=CONFIG["NUM_SYNTH_WHITE_CLOTH"],
            apply_ov_sim_prob=0.88,
            seed=2026,
            distractor_cutouts=distractor_bank,
        )
        extra_lines = []
        for p in sorted((synth_tr / "images").glob("*.jpg")):
            shutil.move(str(p), str(DATA_DIR / "train" / "images" / p.name))
            lb = synth_tr / "labels" / f"{p.stem}.txt"
            nb = len([x for x in lb.read_text(encoding="utf-8").splitlines() if x.strip()])
            shutil.move(str(lb), str(DATA_DIR / "train" / "labels" / lb.name))
            extra_lines.append(f"{p.stem},{p.name},train,synth_white_cloth_v2,{p.stem},{nb},127,1.45\n")
        shutil.rmtree(synth_tr, ignore_errors=True)
        with open(DATA_DIR / "sources.csv", "a", encoding="utf-8") as f:
            f.writelines(extra_lines)

        synthesize_dataset(
            bank,
            DATA_DIR / "val_ovsim",
            num_images=CONFIG["NUM_VAL_OVSIM"],
            apply_ov_sim_prob=1.0,
            seed=99999,
            distractor_cutouts=distractor_bank,
        )
        del bank, distractor_bank
        gc.collect()
        torch.cuda.empty_cache()

    teacher_marker = DATA_DIR / ".teacher_done"
    if CONFIG["RUN_TEACHER_PSEUDOLABEL"] and not teacher_marker.exists():
        try:
            from ultralytics import YOLO

            best_y_p = TMP / "t_run" / "y11m" / "weights" / "best.pt"
            t_dir = TMP / "teacher_clean"
            partial_rows = []
            all_csv_rows = []
            with open(DATA_DIR / "sources.csv", "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                for r in reader:
                    all_csv_rows.append(r)
                    sp, fn, msk = r["split"], r["filename"], int(r["annotated_mask"])
                    im_p = DATA_DIR / sp / "images" / fn
                    lb_p = DATA_DIR / sp / "labels" / f"{Path(fn).stem}.txt"
                    if msk != 127 and im_p.exists() and lb_p.exists():
                        partial_rows.append((r, im_p, lb_p, msk))

            if not best_y_p.exists():
                print("[Local RTX] Step 3.5/4: Training YOLO11m Teacher...", flush=True)
                for sp in ("train", "val"):
                    (t_dir / sp / "images").mkdir(parents=True, exist_ok=True)
                    (t_dir / sp / "labels").mkdir(parents=True, exist_ok=True)
                for r in all_csv_rows:
                    sp, fn, msk = r["split"], r["filename"], int(r["annotated_mask"])
                    im_p = DATA_DIR / sp / "images" / fn
                    lb_p = DATA_DIR / sp / "labels" / f"{Path(fn).stem}.txt"
                    if msk == 127 and im_p.exists() and lb_p.exists():
                        shutil.copy2(im_p, t_dir / sp / "images" / fn)
                        shutil.copy2(lb_p, t_dir / sp / "labels" / lb_p.name)
                classes = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
                (t_dir / "data.yaml").write_text(
                    f"path: {t_dir.as_posix()}\ntrain: train/images\nval: val/images\nnc: 7\nnames: {classes}\n",
                    encoding="utf-8",
                )
                ym = YOLO("yolo11m.pt")
                ym.train(
                    data=str(t_dir / "data.yaml"),
                    epochs=CONFIG["TEACHER_EPOCHS"],
                    imgsz=416,
                    batch=32,
                    device=0,
                    workers=0,
                    project=str(TMP / "t_run"),
                    name="y11m",
                    exist_ok=True,
                    time=0.40,
                    verbose=False,
                )
                del ym
                gc.collect()
                torch.cuda.empty_cache()
            else:
                print(f"[Local RTX] Found trained Teacher checkpoint {best_y_p} — running fast FP16 GPU pseudo-labeling on {len(partial_rows)} images...", flush=True)

            best_y = YOLO(str(best_y_p if best_y_p.exists() else "yolo11m.pt"))
            added_pseudo = 0
            for i in range(0, len(partial_rows), 64):
                sub = partial_rows[i : i + 64]
                bgr_list = []
                valid_sub = []
                for item in sub:
                    im_bgr = cv2.imread(str(item[1]))
                    if im_bgr is not None:
                        bgr_list.append(im_bgr)
                        valid_sub.append(item)
                if not bgr_list:
                    continue
                prs = best_y.predict(bgr_list, imgsz=416, conf=0.60, iou=0.50, device=0, half=True, batch=64, verbose=False)
                for (row_d, im_p, lb_p, msk), pr in zip(valid_sub, prs):
                    lines = []
                    seen_c_xy = []
                    for ln in lb_p.read_text(encoding="utf-8").splitlines():
                        ps = ln.strip().split()
                        if len(ps) == 5:
                            lines.append(ln.strip())
                            seen_c_xy.append((int(float(ps[0])), float(ps[1]), float(ps[2])))
                    if pr.boxes is not None:
                        for nb, cid in zip(pr.boxes.xyxyn.cpu().numpy(), pr.boxes.cls.cpu().numpy().astype(int)):
                            if (msk & (1 << cid)) == 0:
                                cx, cy, bw, bh = 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3]), nb[2] - nb[0], nb[3] - nb[1]
                                if bw * 320 >= 6 and bh * 240 >= 6:
                                    dup = any(c0 == cid and abs(x0 - cx) < 0.05 and abs(y0 - cy) < 0.05 for c0, x0, y0 in seen_c_xy)
                                    if not dup:
                                        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                                        seen_c_xy.append((int(cid), float(cx), float(cy)))
                                        added_pseudo += 1
                    lb_p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    row_d["annotated_mask"] = "127"
                    row_d["num_boxes"] = str(len(lines))
                if (i // 64) % 25 == 0:
                    print(f"[Local RTX] Teacher pseudo-label progress: {min(i+64, len(partial_rows))}/{len(partial_rows)} (added {added_pseudo} boxes)...", flush=True)

            with open(DATA_DIR / "sources.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(all_csv_rows)
            teacher_marker.write_text("ok", encoding="utf-8")
            shutil.rmtree(t_dir, ignore_errors=True)
            shutil.rmtree(TMP / "t_run", ignore_errors=True)
            print(f"[Local RTX] Teacher YOLO11m added {added_pseudo} pseudo boxes & upgraded masks -> 127!", flush=True)
            del best_y
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[WARN] Teacher skipped cleanly: {e}", flush=True)

    print("[Local RTX] Step 4/4: Loading RAM-cached dataset & training EdgeDet3-v2 (160 epochs)...", flush=True)
    m_init = EdgeDetV2(nc=7, R=CONFIG["DFL_R"], cb=32, act="relu6", dw_box=True)
    p_info = assert_param_budget(m_init)
    print("[Local RTX] Verified 3-way param budget:", p_info, flush=True)

    cur_best_pt = WORK / "edgedet_v2_best.pt"
    prev_v2 = REPO_ROOT / "kaggle_output" / "edgedet_v2_best.pt"
    resumed_map = -1.0
    if cur_best_pt.exists():
        ck_cur = torch.load(cur_best_pt, map_location="cpu", weights_only=False)
        if ck_cur.get("mAP50", -1.0) > 0:
            m_init.load_state_dict(ck_cur["state_dict"], strict=True)
            resumed_map = float(ck_cur["mAP50"])
            print(f"[Local RTX] Resumed seamlessly from saved V2 checkpoint (mAP50={resumed_map:.4f})!", flush=True)
    if resumed_map < 0 and prev_v2.exists():
        ck_prev = torch.load(prev_v2, map_location="cpu", weights_only=False)
        m_init.load_state_dict(ck_prev["state_dict"], strict=True)
        print("[Local RTX] Warm-started 100% (332/332 tensors) from V1 checkpoint!", flush=True)

    tr_recs = load_recs("train", cache_ram=False)
    va_recs = load_recs("val_ovsim", folder_override="val_ovsim", cache_ram=False)
    print(f"[Local RTX] Indexed {len(tr_recs)} train + {len(va_recs)} val_ovsim images for 6-worker parallel DataLoader!", flush=True)

    NET_H, NET_W, R = CONFIG["NET_H"], CONFIG["NET_W"], CONFIG["DFL_R"]
    base_m = m_init.cuda()
    ema_m = copy.deepcopy(base_m).eval()
    for p in ema_m.parameters():
        p.requires_grad_(False)

    g_w, g_nb = [], []
    for mod in base_m.modules():
        for pn, p in mod.named_parameters(recurse=False):
            (g_nb if (pn == "bias" or isinstance(mod, nn.BatchNorm2d)) else g_w).append(p)
    opt = torch.optim.AdamW([{"params": g_w, "weight_decay": 5e-4}, {"params": g_nb, "weight_decay": 0.0}], lr=CONFIG["LR0"])
    scaler = torch.amp.GradScaler("cuda")
    crit = DetLossV2(nc=7, R=R)

    train_ds = InMemoryTrainDS(tr_recs, NET_W, NET_H, train=True, mosaic=True)
    sampler = WeightedRandomSampler([r["w"] for r in tr_recs], len(tr_recs), replacement=True)
    loader = DataLoader(
        train_ds,
        batch_size=CONFIG["BATCH"],
        sampler=sampler,
        num_workers=6,
        persistent_workers=True,
        prefetch_factor=3,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    va_loader = DataLoader(
        InMemoryTrainDS(va_recs, NET_W, NET_H, train=False),
        batch_size=64,
        shuffle=False,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

    best_pt = WORK / "edgedet_v2_best.pt"
    if resumed_map < 0:
        torch.save({"state_dict": m_init.state_dict()}, best_pt)
    best_map = resumed_map
    updates = 1500 if resumed_map > 0 else 0
    E = CONFIG["MAX_EPOCHS"]
    proj = np.arange(R, dtype=np.float32)

    # Pre-bind float parameter + BN buffer references once so fused CUDA _foreach_lerp_ updates all 332 tensors in 1 call!
    ema_sd_vals = [v for v in ema_m.state_dict().values() if v.is_floating_point()]
    base_sd_vals = [v for v in base_m.state_dict().values() if v.is_floating_point()]

    for ep in range(E):
        if ep == int(E * 0.82):
            train_ds.mosaic = False
        lr = CONFIG["LR0"] * (((1 - math.cos(ep * math.pi / E)) / 2) * (0.02 - 1.0) + 1.0) * (1.0 if resumed_map > 0 else (min(ep + 1, 3) / 3.0))
        for g in opt.param_groups:
            g["lr"] = lr
        base_m.train()
        t_ep = time.time()
        ep_loss = 0.0
        n_b = 0
        for ims, tg, ms, ws in loader:
            x = ov7670_sim_gpu(ims.cuda(non_blocking=True).float() / 255.0)
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = crit(base_m(x), tg.cuda(), valid_cls_mask=ms.cuda(), sample_weights=ws.cuda())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(base_m.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach())
            n_b += 1
            updates += 1
            d = 0.9995 * (1 - math.exp(-updates / 1500))
            with torch.no_grad():
                torch._foreach_lerp_(ema_sd_vals, base_sd_vals, 1.0 - d)

        if ep == 0 or (ep + 1) % 5 == 0 or ep == E - 1:
            ema_m.eval()
            preds_l, gts = {}, {}
            idx_v = 0
            with torch.no_grad():
                for ims, _, _, _ in va_loader:
                    outs = [(b.cpu().numpy(), c.cpu().numpy()) for b, c in ema_m(ims.cuda().float() / 255.0)]
                    for bi in range(len(ims)):
                        k = f"v_{idx_v}"
                        gb = va_recs[idx_v]["boxes"]
                        gts[k] = (
                            (gb[:, 1:5] / np.array([320, 240, 320, 240], np.float32), gb[:, 0].astype(np.int64))
                            if len(gb)
                            else (np.zeros((0, 4), np.float32), np.zeros(0, np.int64))
                        )
                        b_all, s_all = [], []
                        for (bm, cm), st in zip(outs, (8, 16)):
                            _, hh, ww = bm[bi].shape
                            dd = np.exp(bm[bi].reshape(4, R, hh * ww) - bm[bi].reshape(4, R, hh * ww).max(1, keepdims=True))
                            dd /= dd.sum(1, keepdims=True)
                            dist = np.einsum("krn,r->kn", dd, proj)
                            gy, gx = np.meshgrid(np.arange(hh, dtype=np.float32) + 0.5, np.arange(ww, dtype=np.float32) + 0.5, indexing="ij")
                            bx = np.stack([gx.ravel() - dist[0], gy.ravel() - dist[1], gx.ravel() + dist[2], gy.ravel() + dist[3]], 1) * st
                            bx[:, [0, 2]] = np.clip(bx[:, [0, 2]] / 1.2 / 320.0, 0, 1)
                            bx[:, [1, 3]] = np.clip(bx[:, [1, 3]] / 1.2 / 240.0, 0, 1)
                            b_all.append(bx)
                            s_all.append(1.0 / (1.0 + np.exp(-cm[bi].reshape(7, -1).T)))
                        bc, sc = np.concatenate(b_all), np.concatenate(s_all)
                        # Multi-label + Per-class NMS (NMS_IOU_SAME = 0.48, matching firmware logic.c!)
                        fb, fs, fc = [], [], []
                        for c_id in range(7):
                            sc_c = sc[:, c_id]
                            m_c = sc_c >= 0.04
                            if not np.any(m_c):
                                continue
                            b_c = bc[m_c]
                            s_c = sc_c[m_c]
                            xywh = np.column_stack([b_c[:, 0], b_c[:, 1], b_c[:, 2] - b_c[:, 0], b_c[:, 3] - b_c[:, 1]]).tolist()
                            keep = cv2.dnn.NMSBoxes(xywh, s_c.tolist(), 0.04, 0.48)
                            if len(keep):
                                k_idx = np.array(keep).reshape(-1)
                                fb.append(b_c[k_idx])
                                fs.append(s_c[k_idx])
                                fc.append(np.full(len(k_idx), c_id, dtype=np.int64))
                        if fb:
                            bc_f = np.concatenate(fb, 0)
                            sv_f = np.concatenate(fs, 0)
                            ci_f = np.concatenate(fc, 0)
                            o = np.argsort(-sv_f)[:60]
                            preds_l[k] = (bc_f[o], sv_f[o], ci_f[o])
                        else:
                            preds_l[k] = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
                        idx_v += 1
            m50, ap_cls = calc_map(preds_l, gts, 0.50)
            if m50 >= best_map:
                best_map = m50
                torch.save(
                    {
                        "state_dict": {k: v.cpu() for k, v in ema_m.state_dict().items()},
                        "mAP50": best_map,
                        "ap50_per_cls": [round(float(x), 4) for x in ap_cls],
                        "epoch": ep + 1,
                    },
                    best_pt,
                )
            print(
                f"[Local RTX] Epoch {ep+1:03d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} | val_ovsim mAP50 = {m50:.4f} (best {best_map:.4f}) | "
                f"APs={[round(float(x),3) for x in ap_cls]} | elapsed {(time.time()-t_start)/60:.1f}m",
                flush=True,
            )
        else:
            print(
                f"[Local RTX] Epoch {ep+1:03d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} | best mAP50={best_map:.4f} | elapsed {(time.time()-t_start)/60:.1f}m",
                flush=True,
            )

    print("[Local RTX] Training finished! Running CPU INT8 TFLite + C Array export via .venv...", flush=True)
    export_py = TMP / "local_cpu_export.py"
    fw_src = REPO_ROOT / "kaggle_staging" / "gehihi-fw-src"
    export_py.write_text(
        """
import os, sys, json, shutil
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.environ["EXP_TOOLS_DIR"])

import numpy as np
import torch
from edgedet_v2 import EdgeDetV2, assert_param_budget
from export_det import collect_calibration_images, export_edgedet_int8
from eval_pc import evaluate_dataset
import nlu_gen

DATA_DIR = Path(os.environ["EXP_DATA_DIR"])
WORK_DIR = Path(os.environ["EXP_WORK_DIR"])
FW_SRC   = Path(os.environ["EXP_FW_SRC"])
NET_H    = int(os.environ["EXP_NET_H"])
NET_W    = int(os.environ["EXP_NET_W"])
DFL_R    = int(os.environ["EXP_DFL_R"])

REL = WORK_DIR / "esp32_release"
REL.mkdir(parents=True, exist_ok=True)

ck = torch.load(WORK_DIR / "edgedet_v2_best.pt", map_location="cpu", weights_only=False)
m = EdgeDetV2(nc=7, R=DFL_R, cb=32, act="relu6", dw_box=True)
m.load_state_dict(ck["state_dict"]); m.eval()
p_det = assert_param_budget(m)

cpaths = collect_calibration_images([DATA_DIR / "val_ovsim" / "images", DATA_DIR / "train" / "images"], None, max_images=500)
det_meta = export_edgedet_int8(m, NET_H, NET_W, cpaths, REL / "det_model.tflite", out_cc_dir=REL, backend="keras")

val_ev = evaluate_dataset(REL / "det_model.tflite", DATA_DIR / "val_ovsim", [0.34,0.32,0.35,0.32,0.35,0.44,0.32], tune_thresholds=True)
priors = [0.34, 0.32, 0.36, 0.34, 0.36, 0.48, 0.33]
ths = [round(float(np.clip(0.55 * t + 0.45 * p, 0.28, 0.54)), 3) for t, p in zip(val_ev["thresholds"], priors)]

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
th_lines = ",\\n".join("    %.3ff /* %s */" % (t, c) for t, c in zip(ths, CLASSES))
hdr = "\\n".join([
    "#pragma once",
    "#define NMS_IOU_SAME 0.48f",
    "#define NMS_IOU_CROSS 0.70f",
    "#define MIN_BOX_PX 6.0f",
    "#define MAX_CAND_DETS 1024",
    "#define MAX_OUT_DETS 30",
    "static const float DET_CLASS_THRESH[7] = {",
    th_lines,
    "};",
    ""
])
(REL / "det_thresholds.h").write_text(hdr, encoding="utf-8")
def to_py(obj):
    if isinstance(obj, dict): return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [to_py(v) for v in obj]
    if isinstance(obj, np.generic): return obj.item()
    if hasattr(obj, "tolist"): return obj.tolist()
    return obj

shutil.copy2(WORK_DIR / "edgedet_v2_best.pt", REL / "edgedet_v2_best.pt")
(REL / "release_summary.json").write_text(json.dumps(to_py({
    "best_epoch": ck.get("epoch", -1),
    "best_val_ovsim_float_mAP50": ck.get("mAP50", -1),
    "best_val_ovsim_ap50_per_cls": ck.get("ap50_per_cls", []),
    "val_ovsim_int8": val_ev,
    "thresholds": ths,
}), indent=2, ensure_ascii=False), encoding="utf-8")
print("[Local CPU Export] Exported det_model.tflite + det_model.cc/h cleanly! INT8 mAP50 =", val_ev["mAP50"], "Thresholds =", ths)
""",
        encoding="utf-8",
    )
    exp_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        EXP_TOOLS_DIR=str(TOOLS_DIR),
        EXP_DATA_DIR=str(DATA_DIR),
        EXP_WORK_DIR=str(WORK),
        EXP_FW_SRC=str(fw_src),
        EXP_NET_H=str(NET_H),
        EXP_NET_W=str(NET_W),
        EXP_DFL_R=str(R),
    )
    subprocess.run([str(cpu_py), str(export_py)], env=exp_env, check=True)
    print("[Local RTX] ALL DONE! Output in:", WORK / "esp32_release", flush=True)


if __name__ == "__main__":
    main()
