"""
coco_and_box_ingest.py - Clean Real-World Multi-Class & Hard-Negative Ingestion from Public Kaggle Datasets:
1. `awsaf49/coco-2017-dataset` (`coco2017/annotations/instances_train2017.json` + `instances_val2017.json`):
   - Maps exact COCO categories to Competition IDs:
       44 (bottle)     -> 0: bottle
       47 (cup)        -> 1: cup
       77 (cell phone) -> 2: phone
       84 (book)       -> 3: book
       74 (mouse)      -> 4: mouse
   - Extracts PIXEL-EXACT polygon segmentation foreground cutouts (`(crop_rgb, alpha_u8)`) for all 5 classes
     PLUS real distractor cutouts (`person` hands/arms, `laptop`, `keyboard`, `remote`, `bowl`, `vase`, `suitcase`)
     so `synth.py` V2 can paste real hands, laptops, and off-cloth clutter as UNLABELED hard negatives!
   - Exports up to `max_pos_images` (default 6,000) real tabletop COCO scenes (resized to 320x240 JPEG for fast I/O,
     `annotated_mask = 31` covering classes 0..4) + `max_neg_images` (default 1,600) hard-negative real scenes
     (`person` close-ups, `laptop`, `keyboard`, `dining table`, `suitcase`, `handbag`, `vase`, `bowl`, `remote`
     with ZERO target objects, `annotated_mask = 127`!).
2. `udaysankarmukherjee/box-dataset` (`BOX/images/...`, `BOX/labels/...`):
   - Extracts clean real cardboard/shipping box cutouts (`cls = 5: box`) + up to `max_box_images` (default 1,400)
     downscaled 320x240 training scenes (`annotated_mask = (1 << 5)`).
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

COCO_CAT_TO_CLS = {
    44: 0,  # bottle
    47: 1,  # cup
    77: 2,  # phone (cell phone)
    84: 3,  # book
    74: 4,  # mouse
}

# Hard-negative distractor categories in COCO that caused V1 false positives on real OV7670 scenes:
# 1=person (hands/arms), 31=handbag, 33=suitcase (plastic/hard cases!), 46=wine glass, 51=bowl,
# 67=dining table, 72=tv/monitor, 73=laptop, 75=remote, 76=keyboard, 86=vase, 87=scissors
COCO_HARD_NEG_CATS = {1, 31, 33, 46, 51, 67, 72, 73, 75, 76, 86, 87}


def find_coco_root(search_roots: list[str] = ["/kaggle/input", "."]) -> Optional[Path]:
    for r in search_roots:
        if not os.path.exists(r):
            continue
        hits = glob.glob(f"{r}/**/instances_train2017.json", recursive=True)
        if hits:
            # .../coco2017/annotations/instances_train2017.json -> parent.parent is coco2017
            return Path(hits[0]).parent.parent
    return None


def download_coco_subset_fast(
    dst_root: Path,
    max_pos_images: int = 6000,
    max_neg_images: int = 1600,
    workers: int = 32,
    seed: int = 2026,
) -> Path:
    """
    Downloads ONLY `annotations_trainval2017.zip` (241 MB) + the exact ~7,600 needed COCO JPEGs (~1.0 GB)
    over HTTPS using 32 parallel threads instead of mounting/copying the entire 27 GB 165,000-file COCO archive!
    """
    import urllib.request
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    dst_root.mkdir(parents=True, exist_ok=True)
    ann_dir = dst_root / "annotations"
    if not (ann_dir / "instances_train2017.json").exists():
        z_path = dst_root / "annotations_trainval2017.zip"
        if not z_path.exists():
            print("[COCO-Fast] Downloading annotations_trainval2017.zip (241 MB)...")
            urllib.request.urlretrieve(
                "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                str(z_path),
            )
        with zipfile.ZipFile(z_path, "r") as zf:
            zf.extractall(dst_root)
        if z_path.exists():
            z_path.unlink()

    rng = random.Random(seed)
    pos_items = []
    neg_items = []

    for split_folder, ann_name in [("train2017", "instances_train2017.json"), ("val2017", "instances_val2017.json")]:
        ann_p = ann_dir / ann_name
        if not ann_p.exists():
            continue
        data = json.loads(ann_p.read_text(encoding="utf-8"))
        id_to_meta = {im["id"]: (split_folder, im["file_name"], im["width"], im["height"]) for im in data["images"]}
        has_target = set()
        has_hard_neg = set()
        target_anns = defaultdict(list)
        for a in data["annotations"]:
            if a.get("iscrowd", 0):
                continue
            iid, cid = a["image_id"], a["category_id"]
            if cid in COCO_CAT_TO_CLS:
                has_target.add(iid)
                target_anns[iid].append(a)
            elif cid in COCO_HARD_NEG_CATS:
                has_hard_neg.add(iid)

        for iid in sorted(has_target):
            if iid in id_to_meta:
                sp_f, fn, w, h = id_to_meta[iid]
                good = [a for a in target_anns[iid] if (a["bbox"][2] / w) >= 0.045 and (a["bbox"][3] / h) >= 0.045]
                if good:
                    classes_here = {COCO_CAT_TO_CLS[a["category_id"]] for a in target_anns[iid]}
                    pos_items.append((iid, sp_f, fn, classes_here))
        for iid in sorted(has_hard_neg - has_target):
            if iid in id_to_meta:
                sp_f, fn, _, _ = id_to_meta[iid]
                neg_items.append((iid, sp_f, fn))

    by_c = {c: [] for c in range(5)}
    for it in pos_items:
        for c in it[3]:
            by_c[c].append(it)
    for c in range(5):
        rng.shuffle(by_c[c])

    to_fetch = []
    seen = set()
    quota = max(400, max_pos_images // 5)
    for c in [4, 2, 3, 1, 0]:
        cnt = 0
        for iid, sp_f, fn, _ in by_c[c]:
            if iid not in seen:
                seen.add(iid)
                to_fetch.append((sp_f, fn))
                cnt += 1
                if cnt >= quota or len(to_fetch) >= max_pos_images:
                    break
    rng.shuffle(neg_items)
    for _, sp_f, fn in neg_items[:max_neg_images]:
        to_fetch.append((sp_f, fn))

    for sp_f in ("train2017", "val2017"):
        (dst_root / sp_f).mkdir(parents=True, exist_ok=True)

    def _fetch_one(job):
        sp_f, fn = job
        out_p = dst_root / sp_f / fn
        if out_p.exists() and out_p.stat().st_size > 500:
            return True
        url = f"http://images.cocodataset.org/{sp_f}/{fn}"
        for _ in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    raw = r.read()
                if len(raw) > 500:
                    out_p.write_bytes(raw)
                    return True
            except Exception:
                pass
        return False

    print(f"[COCO-Fast] Downloading {len(to_fetch)} targeted COCO JPEGs with {workers} threads...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        ok = sum(1 for x in ex.map(_fetch_one, to_fetch) if x)
    print(f"[COCO-Fast] Downloaded {ok}/{len(to_fetch)} COCO images cleanly!")
    return dst_root


def find_box_dataset_root(search_roots: list[str] = ["/kaggle/input", "."]) -> Optional[Path]:
    for r in search_roots:
        if not os.path.exists(r):
            continue
        for pat in ("BOX/images/train", "box-dataset/**/images/train"):
            hits = glob.glob(f"{r}/**/{pat}", recursive=True)
            if hits:
                return Path(hits[0]).parent.parent
    return None


def download_box_dataset_fast(dst_dir: Path) -> Optional[Path]:
    """Downloads public `udaysankarmukherjee/box-dataset` zip over HTTPS without needing API keys."""
    import urllib.request
    import zipfile

    dst_dir.mkdir(parents=True, exist_ok=True)
    found = find_box_dataset_root([str(dst_dir)])
    if found is not None:
        return found
    z_p = dst_dir / "box_dataset.zip"
    if not z_p.exists():
        print("[BoxDS-Fast] Downloading box-dataset archive over HTTPS...")
        req = urllib.request.Request(
            "https://www.kaggle.com/api/v1/datasets/download/udaysankarmukherjee/box-dataset",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as r, open(z_p, "wb") as f:
            while True:
                chunk = r.read(4 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    with zipfile.ZipFile(z_p, "r") as zf:
        zf.extractall(dst_dir)
    if z_p.exists():
        z_p.unlink()
    return find_box_dataset_root([str(dst_dir)])


def _poly_to_mask(segmentation, h: int, w: int) -> Optional[np.ndarray]:
    if not isinstance(segmentation, list) or not segmentation:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    polys = []
    for seg in segmentation:
        if isinstance(seg, list) and len(seg) >= 6:
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2)
            polys.append(np.round(pts).astype(np.int32))
    if not polys:
        return None
    cv2.fillPoly(mask, polys, 255)
    return mask


def ingest_coco_2017(
    coco_root: Path,
    out_data_dir: Path,
    max_pos_images: int = 6000,
    max_neg_images: int = 1600,
    max_cutouts_per_cls: int = 320,
    max_distractor_cutouts: int = 240,
    seed: int = 2026,
) -> tuple[list[str], dict[int, list[tuple[np.ndarray, np.ndarray]]], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Returns `(csv_rows, cls_cutout_bank, distractor_cutouts)`.
    Writes 320x240 JPEG images + YOLO labels directly into `out_data_dir/{train,val}/{images,labels}`.
    """
    rng = random.Random(seed)
    csv_rows: list[str] = []
    cutouts: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in range(7)}
    distractors: list[tuple[np.ndarray, np.ndarray]] = []

    ann_files = [
        ("train2017", coco_root / "annotations" / "instances_train2017.json"),
        ("val2017", coco_root / "annotations" / "instances_val2017.json"),
    ]
    pos_candidates = []
    neg_candidates = []

    for split_folder, ann_p in ann_files:
        if not ann_p.exists():
            continue
        img_folder = coco_root / split_folder
        if not img_folder.exists():
            continue
        print(f"[COCO] Parsing {ann_p.name}...")
        data = json.loads(ann_p.read_text(encoding="utf-8"))
        id_to_img = {im["id"]: (img_folder / im["file_name"], im["width"], im["height"]) for im in data["images"]}

        anns_by_img = defaultdict(list)
        has_target = set()
        has_hard_neg = set()
        for a in data["annotations"]:
            if a.get("iscrowd", 0):
                continue
            iid = a["image_id"]
            cid = a["category_id"]
            if cid in COCO_CAT_TO_CLS:
                has_target.add(iid)
                anns_by_img[iid].append(a)
            elif cid in COCO_HARD_NEG_CATS:
                has_hard_neg.add(iid)
                # Keep up to a few distractor annotations for cutout extraction
                if len(anns_by_img[iid]) < 4 and iid not in has_target:
                    anns_by_img[iid].append(a)

        for iid in sorted(has_target):
            if iid in id_to_img:
                im_p, w, h = id_to_img[iid]
                t_anns = [a for a in anns_by_img[iid] if a["category_id"] in COCO_CAT_TO_CLS]
                # Prefer images where objects are tabletop-scale (not microscopic background specks)
                good = [a for a in t_anns if (a["bbox"][2] / w) >= 0.045 and (a["bbox"][3] / h) >= 0.045]
                if good:
                    pos_candidates.append((iid, im_p, w, h, t_anns))

        for iid in sorted(has_hard_neg - has_target):
            if iid in id_to_img:
                im_p, w, h = id_to_img[iid]
                neg_candidates.append((iid, im_p, w, h, anns_by_img[iid]))

    # Prioritize underrepresented tabletop classes (`mouse`, `phone`, `book`, `cup`, `bottle`) fairly!
    by_cls_imgs: dict[int, list] = {c: [] for c in range(5)}
    for item in pos_candidates:
        present_c = {COCO_CAT_TO_CLS[a["category_id"]] for a in item[4] if a["category_id"] in COCO_CAT_TO_CLS}
        for c in present_c:
            by_cls_imgs[c].append(item)
    for c in range(5):
        rng.shuffle(by_cls_imgs[c])

    selected_pos = []
    seen_iids = set()
    per_cls_quota = max(400, max_pos_images // 5)
    for c in [4, 2, 3, 1, 0]:  # mouse, phone, book, cup, bottle
        added_c = 0
        for item in by_cls_imgs[c]:
            if item[0] not in seen_iids:
                seen_iids.add(item[0])
                selected_pos.append(item)
                added_c += 1
                if added_c >= per_cls_quota or len(selected_pos) >= max_pos_images:
                    break

    rng.shuffle(selected_pos)
    selected_pos = selected_pos[:max_pos_images]
    rng.shuffle(neg_candidates)
    selected_neg = neg_candidates[:max_neg_images]

    coco_mask_5 = 0b0011111  # classes 0..4 exhaustively labeled in COCO!
    kept_pos = 0
    for idx, (iid, im_p, w0, h0, anns) in enumerate(selected_pos):
        if not im_p.exists():
            continue
        bgr = cv2.imread(str(im_p))
        if bgr is None:
            continue
        hh, ww = bgr.shape[:2]
        yolo_lines = []
        for a in anns:
            if a["category_id"] not in COCO_CAT_TO_CLS:
                continue
            gc = COCO_CAT_TO_CLS[a["category_id"]]
            bx, by, bw, bh = a["bbox"]
            x1 = max(0.0, bx / ww)
            y1 = max(0.0, by / hh)
            x2 = min(1.0, (bx + bw) / ww)
            y2 = min(1.0, (by + bh) / hh)
            if (x2 - x1) * 320 < 5.0 or (y2 - y1) * 240 < 5.0:
                continue
            yolo_lines.append(f"{gc} {0.5*(x1+x2):.6f} {0.5*(y1+y2):.6f} {x2-x1:.6f} {y2-y1:.6f}")

            # Extract pixel-exact polygon cutout if quota not full & object is crisp tabletop size
            if len(cutouts[gc]) < max_cutouts_per_cls and bw >= 28 and bh >= 28 and (bw / ww) <= 0.75 and (bh / hh) <= 0.75:
                pmask = _poly_to_mask(a.get("segmentation"), hh, ww)
                if pmask is not None:
                    ix1, iy1 = max(0, int(bx)), max(0, int(by))
                    ix2, iy2 = min(ww, int(math.ceil(bx + bw))), min(hh, int(math.ceil(by + bh)))
                    if (ix2 - ix1) >= 24 and (iy2 - iy1) >= 24:
                        crop_rgb = bgr[iy1:iy2, ix1:ix2, ::-1].copy()
                        crop_a = cv2.GaussianBlur(pmask[iy1:iy2, ix1:ix2], (3, 3), 0.6)
                        if float((crop_a > 127).mean()) >= 0.18:
                            cutouts[gc].append((crop_rgb, crop_a))

        if not yolo_lines:
            continue
        sp = "val" if (idx % 12 == 0) else "train"
        uid = f"coco_{iid:012d}"
        im_small = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_data_dir / sp / "images" / f"{uid}.jpg"), im_small, [cv2.IMWRITE_JPEG_QUALITY, 91])
        (out_data_dir / sp / "labels" / f"{uid}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        csv_rows.append(f"{uid},{uid}.jpg,{sp},coco2017,{uid},{len(yolo_lines)},{coco_mask_5},1.15\n")
        kept_pos += 1

    kept_neg = 0
    for idx, (iid, im_p, w0, h0, neg_anns) in enumerate(selected_neg):
        if not im_p.exists():
            continue
        bgr = cv2.imread(str(im_p))
        if bgr is None:
            continue
        hh, ww = bgr.shape[:2]
        # Extract distractor cutouts (hands, laptops, cases, bowls, vases, remotes)
        if len(distractors) < max_distractor_cutouts:
            for a in neg_anns:
                if len(distractors) >= max_distractor_cutouts:
                    break
                bx, by, bw, bh = a["bbox"]
                if bw >= 32 and bh >= 32 and (bw / ww) <= 0.65 and (bh / hh) <= 0.65:
                    pmask = _poly_to_mask(a.get("segmentation"), hh, ww)
                    if pmask is not None:
                        ix1, iy1 = max(0, int(bx)), max(0, int(by))
                        ix2, iy2 = min(ww, int(math.ceil(bx + bw))), min(hh, int(math.ceil(by + bh)))
                        crop_rgb = bgr[iy1:iy2, ix1:ix2, ::-1].copy()
                        crop_a = cv2.GaussianBlur(pmask[iy1:iy2, ix1:ix2], (3, 3), 0.6)
                        if float((crop_a > 127).mean()) >= 0.20:
                            distractors.append((crop_rgb, crop_a))

        sp = "val" if (idx % 12 == 0) else "train"
        uid = f"coconeg_{iid:012d}"
        im_small = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_data_dir / sp / "images" / f"{uid}.jpg"), im_small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (out_data_dir / sp / "labels" / f"{uid}.txt").write_text("", encoding="utf-8")
        csv_rows.append(f"{uid},{uid}.jpg,{sp},coco_hardneg,{uid},0,127,1.0\n")
        kept_neg += 1

    print(
        f"[COCO] Added {kept_pos} real tabletop scenes + {kept_neg} hard-negative scenes | "
        f"Polygon cutouts: {[len(cutouts[c]) for c in range(5)]} | Distractor cutouts: {len(distractors)}"
    )
    return csv_rows, cutouts, distractors


def ingest_box_dataset(
    box_root: Path,
    out_data_dir: Path,
    max_images: int = 1400,
    max_cutouts: int = 220,
    seed: int = 2026,
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]]]:
    """Ingest `udaysankarmukherjee/box-dataset` (`cls = 5: box`)."""
    from synth import extract_alpha_mask_grabcut

    rng = random.Random(seed)
    img_files = []
    for sp_sub in ("train", "val", "valid", "test"):
        im_d = box_root / "images" / sp_sub
        lb_d = box_root / "labels" / sp_sub
        if im_d.exists() and lb_d.exists():
            for p in sorted(im_d.iterdir()):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    lp = lb_d / f"{p.stem}.txt"
                    if lp.exists():
                        img_files.append((p, lp))

    rng.shuffle(img_files)
    img_files = img_files[:max_images]
    csv_rows: list[str] = []
    box_cutouts: list[tuple[np.ndarray, np.ndarray]] = []
    kept = 0

    for idx, (im_p, lb_p) in enumerate(img_files):
        txt = lb_p.read_text(encoding="utf-8", errors="ignore").strip()
        if not txt:
            continue
        bgr = cv2.imread(str(im_p))
        if bgr is None:
            continue
        hh, ww = bgr.shape[:2]
        lines = []
        for ln in txt.splitlines():
            ps = ln.strip().split()
            if len(ps) >= 5:
                vals = [float(v) for v in ps[1:]]
                if len(vals) == 4:
                    cx, cy, bw, bh = vals
                else:
                    xs, ys = vals[0::2], vals[1::2]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                    cx, cy, bw, bh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1
                if bw * 320 >= 8.0 and bh * 240 >= 8.0 and bw <= 0.92 and bh <= 0.92:
                    lines.append(f"5 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    if len(box_cutouts) < max_cutouts and bw >= 0.12 and bh >= 0.12 and bw <= 0.75 and bh <= 0.75:
                        ix1 = max(0, int((cx - bw / 2) * ww))
                        iy1 = max(0, int((cy - bh / 2) * hh))
                        ix2 = min(ww, int(math.ceil((cx + bw / 2) * ww)))
                        iy2 = min(hh, int(math.ceil((cy + bh / 2) * hh)))
                        crop_bgr = bgr[iy1:iy2, ix1:ix2]
                        if max(crop_bgr.shape[:2]) > 220:
                            sc = 220.0 / max(crop_bgr.shape[:2])
                            crop_bgr = cv2.resize(crop_bgr, (max(20, int(crop_bgr.shape[1] * sc)), max(20, int(crop_bgr.shape[0] * sc))))
                        if crop_bgr.shape[0] >= 24 and crop_bgr.shape[1] >= 24:
                            alpha = extract_alpha_mask_grabcut(crop_bgr)
                            box_cutouts.append((crop_bgr[..., ::-1].copy(), alpha))

        if not lines:
            continue
        sp = "val" if (idx % 12 == 0) else "train"
        uid = f"extbox_{idx:05d}"
        im_small = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_data_dir / sp / "images" / f"{uid}.jpg"), im_small, [cv2.IMWRITE_JPEG_QUALITY, 91])
        (out_data_dir / sp / "labels" / f"{uid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        csv_rows.append(f"{uid},{uid}.jpg,{sp},ext_box_ds,{uid},{len(lines)},{1 << 5},1.0\n")
        kept += 1

    print(f"[BoxDS] Added {kept} real cardboard box scenes | Box cutouts: {len(box_cutouts)}")
    return csv_rows, box_cutouts
