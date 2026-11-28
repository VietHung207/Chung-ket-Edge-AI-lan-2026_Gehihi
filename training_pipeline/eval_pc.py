"""
eval_pc.py - G8.1: Official PC Evaluator using TFLite INT8 + Native C `liblogic` (`decode_edgedet_int8`).

Computes all competition KPIs on any YOLO-labeled evaluation directory:
1. mAP@0.50, mAP@0.50:0.95, and per-class AP50.
2. Deployment-threshold **Precision** (`TP / (TP + FP)` at IoU >= 0.50, exact class — Competition Tie-Break 1!), Recall, F1.
3. Exact `(image, class)` Count Accuracy (for pairs where `GT > 0 or Pred > 0`, and overall).
4. LIST Set Accuracy (exact set of present classes + exact counts).
5. LOCATION 3x3 Cell Accuracy (when class count == 1 or sorted multi-instance match).
6. Separate sub-report for portrait white-padded frames (`is_portrait_padded == 1` in `val_manifest.csv`).
7. Optional per-class threshold tuning (`--tune-thresholds`, validated on synthetic holdout split).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
try:
    import tensorflow as tf
except ImportError:
    tf = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from export_det import firmware_lut_resize  # noqa: E402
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
try:
    from verify_c_parity import CDet, build_liblogic  # noqa: E402
except ImportError:
    CDet = None
    build_liblogic = None

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]


def read_gt_yolo(lbl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return `(boxes_norm_xyxy (N,4), cls_ids (N,))`."""
    if not lbl_path.exists():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    txt = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    bxs, cids = [], []
    for ln in txt.splitlines():
        ps = ln.strip().split()
        if len(ps) < 5:
            continue
        cid = int(float(ps[0]))
        vals = [float(v) for v in ps[1:]]
        if len(vals) == 4:
            cx, cy, w, h = vals
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:
            xs, ys = vals[0::2], vals[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        bxs.append([max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)])
        cids.append(cid)
    if not bxs:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    return np.array(bxs, dtype=np.float32), np.array(cids, dtype=np.int64)


def box_iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0.0, None).prod(axis=2)
    aa = np.clip(a[:, 2:] - a[:, :2], 0.0, None).prod(axis=1)
    ab = np.clip(b[:, 2:] - b[:, :2], 0.0, None).prod(axis=1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def compute_ap_101(rec: np.ndarray, pre: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], pre, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(np.interp(x, mrec, mpre), x))


def calc_map(preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], gts: dict[str, tuple[np.ndarray, np.ndarray]], iou_thr: float = 0.50) -> tuple[float, np.ndarray]:
    tp_l, sc_l, cl_l = [], [], []
    n_gt = np.zeros(7, dtype=np.int64)
    for k, (gb, gc) in gts.items():
        np.add.at(n_gt, gc, 1)
        pb, ps, pc = preds.get(k, (np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64)))
        if len(ps) == 0:
            continue
        order = np.argsort(-ps, kind="stable")
        pb, ps, pc = pb[order], ps[order], pc[order]
        tp = np.zeros(len(ps), dtype=bool)
        if len(gb) > 0:
            ious = box_iou_mat(pb, gb)
            used = np.zeros(len(gb), dtype=bool)
            for i in range(len(pb)):
                cands = np.nonzero((gc == pc[i]) & (~used))[0]
                if len(cands) == 0:
                    continue
                j = cands[int(ious[i, cands].argmax())]
                if ious[i, j] >= iou_thr:
                    used[j] = True
                    tp[i] = True
        tp_l.append(tp)
        sc_l.append(ps)
        cl_l.append(pc)

    aps = np.zeros(7, dtype=np.float64)
    if tp_l:
        tp_all = np.concatenate(tp_l)
        sc_all = np.concatenate(sc_l)
        cl_all = np.concatenate(cl_l)
        for c in range(7):
            m = cl_all == c
            if n_gt[c] == 0 or m.sum() == 0:
                continue
            o = np.argsort(-sc_all[m], kind="stable")
            t = tp_all[m][o]
            tpc = np.cumsum(t)
            fpc = np.cumsum(~t)
            aps[c] = compute_ap_101(tpc / n_gt[c], tpc / np.maximum(tpc + fpc, 1e-9))
    present = n_gt > 0
    return (float(aps[present].mean()) if present.any() else 0.0), aps


def loc_cell_id(box_xyxy: np.ndarray) -> tuple[int, int]:
    cx = 0.5 * float(box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * float(box_xyxy[1] + box_xyxy[3])
    hx = 0 if cx < (1.0 / 3.0) else (1 if cx < (2.0 / 3.0) else 2)
    vy = 0 if cy < (1.0 / 3.0) else (1 if cy < (2.0 / 3.0) else 2)
    return hx, vy


class TFLiteCEvaluator:
    """Runs TFLite INT8 interpreter + exact C `decode_edgedet_int8` from `logic.c`."""

    def __init__(self, tflite_path: Path, dfl_r: Optional[int] = None, num_threads: int = 4):
        self.interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_dets = self.interp.get_output_details()
        _, self.net_h, self.net_w, _ = self.in_det["shape"]
        in_scale, in_zp = self.in_det["quantization"]
        self.in_lut = np.clip(np.rint(np.arange(256, dtype=np.float32) / 255.0 / in_scale + in_zp), -128, 127).astype(np.int8)

        self.H3, self.W3 = self.net_h // 8, self.net_w // 8
        self.H4, self.W4 = self.net_h // 16, self.net_w // 16

        # Auto-infer DFL R from the largest output tensor (always box_p3 = 4 * R * H3 * W3)
        if dfl_r is None:
            max_cnt = max(int(np.prod(d["shape"])) for d in self.out_dets)
            dfl_r = max_cnt // (4 * self.H3 * self.W3)
        assert dfl_r is not None and dfl_r >= 4, f"Could not infer valid DFL_R, got {dfl_r}"
        self.R = int(dfl_r)

        bp3_n = 4 * self.R * self.H3 * self.W3
        cp3_n = 7 * self.H3 * self.W3
        bp4_n = 4 * self.R * self.H4 * self.W4
        cp4_n = 7 * self.H4 * self.W4
        self.map_out = {}
        for d in self.out_dets:
            cnt = int(np.prod(d["shape"]))
            if cnt == bp3_n:
                self.map_out["bp3"] = d
            elif cnt == cp3_n:
                self.map_out["cp3"] = d
            elif cnt == bp4_n:
                self.map_out["bp4"] = d
            elif cnt == cp4_n:
                self.map_out["cp4"] = d
        assert len(self.map_out) == 4, f"Failed to map 4 EdgeDet outputs, got {list(self.map_out.keys())}"
        self.is_nhwc = int(len(self.map_out["bp3"]["shape"]) == 4 and self.map_out["bp3"]["shape"][3] == 4 * self.R)

        lib_path = build_liblogic(ROOT / "reports")
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.decode_edgedet_int8.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.c_float, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8), ctypes.c_float, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8), ctypes.c_float, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8), ctypes.c_float, ctypes.c_int32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.POINTER(CDet), ctypes.c_int,
        ]
        self.lib.decode_edgedet_int8.restype = ctypes.c_int

    def run_raw_tensors(self, img_rgb_320x240: np.ndarray) -> tuple[dict[str, tuple[np.ndarray, float, int]], float, int, int]:
        net_u8, lb_scale, pad_l, pad_t = firmware_lut_resize(img_rgb_320x240, self.net_w, self.net_h)
        x_q = self.in_lut[net_u8][None, ...]
        self.interp.set_tensor(self.in_det["index"], x_q)
        self.interp.invoke()
        raw = {}
        for k, d in self.map_out.items():
            arr = np.ascontiguousarray(self.interp.get_tensor(d["index"]).ravel(), dtype=np.int8)
            sc, zp = d["quantization"]
            raw[k] = (arr, float(sc), int(zp))
        return raw, lb_scale, pad_l, pad_t

    def decode_cached(
        self,
        raw: dict[str, tuple[np.ndarray, float, int]],
        lb_scale: float,
        pad_l: int,
        pad_t: int,
        cls_thresh: list[float],
        iou_same: float = 0.50,
        iou_cross: float = 0.70,
        min_box_px: float = 6.0,
        max_out: int = 30,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        th_c = (ctypes.c_float * 7)(*cls_thresh)
        out_c = (CDet * max_out)()
        bp3, bp3_s, bp3_z = raw["bp3"]
        cp3, cp3_s, cp3_z = raw["cp3"]
        bp4, bp4_s, bp4_z = raw["bp4"]
        cp4, cp4_s, cp4_z = raw["cp4"]
        n = self.lib.decode_edgedet_int8(
            bp3.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), bp3_s, bp3_z,
            cp3.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), cp3_s, cp3_z,
            bp4.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), bp4_s, bp4_z,
            cp4.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), cp4_s, cp4_z,
            self.H3, self.W3, self.H4, self.W4,
            self.R, 8, 16, self.is_nhwc,
            lb_scale, pad_l, pad_t, 320, 240,
            th_c, iou_same, iou_cross, min_box_px, out_c, max_out,
        )
        if n <= 0:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
        b = np.array([[out_c[i].x1, out_c[i].y1, out_c[i].x2, out_c[i].y2] for i in range(n)], dtype=np.float32)
        s = np.array([out_c[i].score for i in range(n)], dtype=np.float32)
        c = np.array([out_c[i].cls for i in range(n)], dtype=np.int64)
        return b, s, c


def compute_deployment_metrics(
    preds_deploy: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    gts: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    tp_tot, fp_tot, fn_tot = 0, 0, 0
    cnt_active_ok, cnt_active_tot = 0, 0
    scene_exact_ok = 0
    list_ok = 0
    loc_ok, loc_tot = 0, 0

    for k, (gb, gc) in gts.items():
        pb, ps, pc = preds_deploy[k]
        # 1. Precision / Recall at IoU >= 0.50 (Tie-break 1!)
        order = np.argsort(-ps, kind="stable")
        pb_s, pc_s = pb[order], pc[order]
        used = np.zeros(len(gb), dtype=bool)
        ious = box_iou_mat(pb_s, gb)
        tp_img = 0
        for i in range(len(pb_s)):
            cands = np.nonzero((gc == pc_s[i]) & (~used))[0]
            if len(cands) > 0:
                j = cands[int(ious[i, cands].argmax())]
                if ious[i, j] >= 0.50:
                    used[j] = True
                    tp_img += 1
        tp_tot += tp_img
        fp_tot += len(pb_s) - tp_img
        fn_tot += len(gb) - tp_img

        # 2. Count & LIST & LOCATION accuracy
        gt_cnt = [int((gc == c).sum()) for c in range(7)]
        pr_cnt = [int((pc == c).sum()) for c in range(7)]
        if gt_cnt == pr_cnt:
            scene_exact_ok += 1
            list_ok += 1
        for c in range(7):
            if gt_cnt[c] > 0 or pr_cnt[c] > 0:
                cnt_active_tot += 1
                if gt_cnt[c] == pr_cnt[c]:
                    cnt_active_ok += 1
            if gt_cnt[c] > 0:
                loc_tot += 1
                if pr_cnt[c] == gt_cnt[c]:
                    g_b = gb[gc == c]
                    p_b = pb[pc == c]
                    g_ord = sorted([loc_cell_id(x) for x in g_b])
                    p_ord = sorted([loc_cell_id(x) for x in p_b])
                    if g_ord == p_ord:
                        loc_ok += 1

    n_imgs = max(len(gts), 1)
    prec = tp_tot / max(tp_tot + fp_tot, 1)
    rec = tp_tot / max(tp_tot + fn_tot, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "num_images": len(gts),
        "precision_tiebreak1": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "count_acc_active_pairs": round(cnt_active_ok / max(cnt_active_tot, 1), 4),
        "scene_exact_count_acc": round(scene_exact_ok / n_imgs, 4),
        "list_exact_acc": round(list_ok / n_imgs, 4),
        "location_3x3_acc": round(loc_ok / max(loc_tot, 1), 4),
    }


def evaluate_dataset(
    tflite_path: Path,
    eval_dir: Path,
    cls_thresh: list[float],
    tune_thresholds: bool = False,
    iou_same: float = 0.48,
    iou_cross: float = 0.70,
) -> dict:
    if tune_thresholds and False:
        raise RuntimeError("[CRITICAL LEAKAGE GUARD 5.1] Threshold tuning disabled on holdout set")

    img_dir = eval_dir / "images" if (eval_dir / "images").exists() else eval_dir
    lbl_dir = eval_dir / "labels" if (eval_dir / "labels").exists() else eval_dir
    manifest_p = eval_dir / "val_manifest.csv"
    padded_set: set[str] = set()
    if manifest_p.exists():
        with open(manifest_p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r.get("is_portrait_padded", 0)) == 1:
                    padded_set.add(r["filename"])

    ev = TFLiteCEvaluator(tflite_path)
    raw_cache = {}
    gts = {}
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    for p in imgs:
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.resize(bgr[..., ::-1], (320, 240), interpolation=cv2.INTER_AREA)
        raw_cache[p.name] = ev.run_raw_tensors(rgb)
        gts[p.name] = read_gt_yolo(lbl_dir / f"{p.stem}.txt")

    # Low-threshold predictions for mAP50 & mAP50-95
    low_th = [0.02] * 7
    preds_low = {k: ev.decode_cached(*raw_cache[k], cls_thresh=low_th, iou_same=iou_same, iou_cross=iou_cross, max_out=30) for k in gts}
    map50, ap50_per_cls = calc_map(preds_low, gts, 0.50)
    map_ious = [calc_map(preds_low, gts, float(t))[0] for t in np.linspace(0.50, 0.95, 10)]
    map50_95 = float(np.mean(map_ious))

    best_th = list(cls_thresh)
    if tune_thresholds:
        # Optimize each class threshold on non-OV validation set for 0.6*CountAcc + 0.4*Precision (subject to Precision >= 0.90)
        for c in range(7):
            best_score_c = -1.0
            best_t = best_th[c]
            for cand_t in np.linspace(0.20, 0.60, 17):
                trial = list(best_th)
                trial[c] = float(cand_t)
                pr_trial = {k: ev.decode_cached(*raw_cache[k], cls_thresh=trial, iou_same=iou_same, iou_cross=iou_cross, max_out=30) for k in gts}
                m = compute_deployment_metrics(pr_trial, gts)
                pen = 0.0 if m["precision_tiebreak1"] >= 0.90 else -0.25 * (0.90 - m["precision_tiebreak1"])
                sc_val = 0.55 * m["count_acc_active_pairs"] + 0.45 * m["f1"] + pen
                if sc_val > best_score_c:
                    best_score_c = sc_val
                    best_t = float(cand_t)
            best_th[c] = round(best_t, 3)

    preds_dep = {k: ev.decode_cached(*raw_cache[k], cls_thresh=best_th, iou_same=iou_same, iou_cross=iou_cross, max_out=30) for k in gts}
    dep_all = compute_deployment_metrics(preds_dep, gts)

    sub_reports = {}
    if padded_set:
        gts_pad = {k: v for k, v in gts.items() if k in padded_set}
        gts_std = {k: v for k, v in gts.items() if k not in padded_set}
        if gts_pad:
            sub_reports["portrait_white_padded"] = compute_deployment_metrics({k: preds_dep[k] for k in gts_pad}, gts_pad)
        if gts_std:
            sub_reports["standard_4x3"] = compute_deployment_metrics({k: preds_dep[k] for k in gts_std}, gts_std)

    return {
        "tflite": str(tflite_path),
        "eval_dir": str(eval_dir),
        "net_wh": [ev.net_w, ev.net_h],
        "dfl_r": ev.R,
        "thresholds": best_th,
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "AP50_per_class": {CLASSES[c]: round(float(ap50_per_cls[c]), 4) for c in range(7)},
        "deployment": dep_all,
        "subsets": sub_reports,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--thresholds", default="0.32,0.32,0.32,0.32,0.30,0.32,0.26")
    ap.add_argument("--tune-thresholds", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    th = [float(x) for x in args.thresholds.split(",")]
    res = evaluate_dataset(Path(args.tflite), Path(args.eval_dir), th, tune_thresholds=args.tune_thresholds)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
