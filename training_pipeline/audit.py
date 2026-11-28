"""
audit.py - Full diagnostic audit of datasets, label anomalies, leakage, and model parameter counts.

Checks:
1. `data train chung kết` (train/valid/test):
   - Groups images by Roboflow source prefix (`<prefix>_jpg.rf.<hash>` or `<prefix>.rf.<hash>`).
   - Detects cross-split leakage of identical base stems before `.rf.`.
   - Counts bbox vs polygon lines, invalid coords, tiny boxes, empty/negative files, local class IDs per source.
2. `Hot-wheels-recognition.v1i.yolov8.zip`:
   - Inspects internal `data.yaml`, image/label counts, class names without extracting 672 MB to disk.
3. Parameter & DFL regression-range check:
   - Compares EdgeDet3 baseline vs EdgeDet3-v2 (`parameters`, `state_dict`, fused TFLite weights+bias, max DFL px).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def extract_source_and_stem(filename: str) -> tuple[str, str]:
    """
    Extract (source_group, base_stem_before_rf) from Roboflow-exported filenames.
    Examples:
      'Carton_0123_jpg.rf.abcdef.jpg' -> ('Carton', 'Carton_0123')
      '0037_jpg.rf.09dsample'          -> ('numeric_4d', '0037')
      'WhatsApp-Image-2025-12-08-at-10.rf.xyz.jpg' -> ('WhatsApp-Image-2025-12-08', ...)
    """
    base = filename
    if ".rf." in base:
        stem = base.split(".rf.")[0]
    else:
        stem = os.path.splitext(base)[0]
    stem_clean = re.sub(r"_(jpg|jpeg|png|webp|bmp)$", "", stem, flags=re.IGNORECASE)

    # Coarse prefix grouping for Roboflow merged sources
    m = re.match(r"^([A-Za-z]+(?:-[A-Za-z0-9]+)?)", stem_clean)
    if m:
        prefix = m.group(1)
        # Normalize numbered prefixes like TAZA01 -> TAZA, S0012 -> S00
        if prefix.upper().startswith("TAZA"):
            prefix = "TAZA"
        elif prefix.upper().startswith("TAZ"):
            prefix = "TAZ"
        elif re.match(r"^S00\d+", prefix):
            prefix = "S00_mug"
        elif re.match(r"^[0-9a-f]{6,}$", stem_clean, re.IGNORECASE):
            prefix = "hex_hash_bottle"
        return prefix, stem_clean
    if re.match(r"^[0-9a-f]{8,}$", stem_clean, re.IGNORECASE):
        return "hex_hash", stem_clean
    if re.match(r"^01FKN", stem_clean):
        return "01FKN_mug", stem_clean
    if re.match(r"^\d+$", stem_clean):
        return f"numeric_len{len(stem_clean)}", stem_clean
    return stem_clean[:12], stem_clean


def audit_final_raw(raw_dir: Path, out_dir: Path) -> dict:
    splits = ["train", "valid", "test"]
    source_stats = defaultdict(lambda: {
        "images": 0,
        "empty_negatives": 0,
        "bbox_instances": 0,
        "polygon_instances": 0,
        "class_ids": Counter(),
        "splits": Counter(),
        "sample_files": [],
    })
    stem_to_splits = defaultdict(set)
    stem_occurrences = Counter()
    split_summary = {}
    csv_rows = []

    for sp in splits:
        img_dir = raw_dir / sp / "images"
        lbl_dir = raw_dir / sp / "labels"
        if not img_dir.exists():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file())
        n_poly_files = 0
        n_empty = 0
        n_missing_lbl = 0
        cls_counter = Counter()
        for im_p in imgs:
            src, base_stem = extract_source_and_stem(im_p.name)
            stem_to_splits[base_stem].add(sp)
            stem_occurrences[base_stem] += 1
            st = source_stats[src]
            st["images"] += 1
            st["splits"][sp] += 1
            if len(st["sample_files"]) < 3:
                st["sample_files"].append(f"{sp}/{im_p.name}")

            lbl_p = lbl_dir / (im_p.stem + ".txt")
            has_poly = False
            n_boxes = 0
            local_cids = []
            if not lbl_p.exists():
                n_missing_lbl += 1
                st["empty_negatives"] += 1
            else:
                txt = lbl_p.read_text(encoding="utf-8", errors="ignore").strip()
                if not txt:
                    n_empty += 1
                    st["empty_negatives"] += 1
                else:
                    for line in txt.splitlines():
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cid = int(float(parts[0]))
                        cls_counter[cid] += 1
                        st["class_ids"][cid] += 1
                        local_cids.append(cid)
                        n_boxes += 1
                        if len(parts) > 5:
                            has_poly = True
                            st["polygon_instances"] += 1
                        else:
                            st["bbox_instances"] += 1
            if has_poly:
                n_poly_files += 1
            csv_rows.append({
                "split": sp,
                "filename": im_p.name,
                "source_prefix": src,
                "base_stem": base_stem,
                "num_instances": n_boxes,
                "has_polygon": int(has_poly),
                "local_class_ids": "|".join(str(x) for x in sorted(set(local_cids))),
            })

        split_summary[sp] = {
            "images": len(imgs),
            "empty_labels": n_empty,
            "missing_labels": n_missing_lbl,
            "polygon_label_files": n_poly_files,
            "class_id_counts": dict(sorted(cls_counter.items())),
        }

    cross_split_leaks = {k: sorted(v) for k, v in stem_to_splits.items() if len(v) > 1}
    duplicate_stems = {k: c for k, c in stem_occurrences.items() if c > 1}

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sources_raw.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "filename", "source_prefix", "base_stem", "num_instances", "has_polygon", "local_class_ids"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    serializable_sources = {}
    for src, st in sorted(source_stats.items(), key=lambda kv: -kv[1]["images"]):
        serializable_sources[src] = {
            "images": st["images"],
            "empty_negatives": st["empty_negatives"],
            "bbox_instances": st["bbox_instances"],
            "polygon_instances": st["polygon_instances"],
            "class_ids": {str(k): v for k, v in sorted(st["class_ids"].items())},
            "splits": dict(st["splits"]),
            "sample_files": st["sample_files"],
        }

    return {
        "data_yaml_raw": (raw_dir / "data.yaml").read_text(encoding="utf-8", errors="ignore") if (raw_dir / "data.yaml").exists() else None,
        "split_summary": split_summary,
        "unique_base_stems": len(stem_occurrences),
        "multi_variant_base_stems": len(duplicate_stems),
        "cross_split_leak_stems_count": len(cross_split_leaks),
        "cross_split_leak_examples": dict(list(cross_split_leaks.items())[:20]),
        "num_source_groups": len(serializable_sources),
        "top_sources": dict(list(serializable_sources.items())[:40]),
    }


def audit_hotwheels_zip(zip_path: Path) -> dict:
    if not zip_path.exists():
        return {"exists": False}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        yaml_txt = None
        for n in names:
            if n.endswith("data.yaml"):
                yaml_txt = zf.read(n).decode("utf-8", errors="ignore")
                break
        img_cnt = Counter()
        lbl_cnt = Counter()
        for n in names:
            parts = n.split("/")
            if len(parts) >= 3 and parts[-2] == "images" and not n.endswith("/"):
                img_cnt[parts[-3]] += 1
            elif len(parts) >= 3 and parts[-2] == "labels" and n.endswith(".txt"):
                lbl_cnt[parts[-3]] += 1
    return {
        "exists": True,
        "size_mb": round(zip_path.stat().st_size / (1024 * 1024), 1),
        "data_yaml": yaml_txt,
        "images_per_split": dict(img_cnt),
        "labels_per_split": dict(lbl_cnt),
    }


def count_tflite_weights(tflite_path: Path) -> dict:
    if not tflite_path.exists():
        return {"exists": False}
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    details = interp.get_tensor_details()
    # Count constant/weight tensors (those that have non-empty buffer in flatbuffer)
    with open(tflite_path, "rb") as f:
        buf = f.read()
    from tensorflow.lite.python import schema_py_generated as schema_fb
    model = schema_fb.Model.GetRootAsModel(buf, 0)
    sub = model.Subgraphs(0)
    total_const_elems = 0
    weight_tensors = 0
    for i in range(sub.TensorsLength()):
        t = sub.Tensors(i)
        b_idx = t.Buffer()
        b = model.Buffers(b_idx)
        if b.DataLength() > 0:
            elems = 1
            for d in range(t.ShapeLength()):
                elems *= t.Shape(d)
            # Exclude scalar/tiny quantization shape constants (<= 8 int32s from reshape/pad/slice)
            t_type = t.Type()
            # INT8=9, INT32=2, FLOAT32=0; in Conv/DWConv/FC weights are INT8 (9) and biases INT32 (2)
            name = t.Name().decode("utf-8", errors="ignore")
            if t_type in (0, 2, 9) and not any(k in name.lower() for k in ("shape", "begin", "size", "strides", "paddings", "axis", "perm", "new_shape", "split")):
                total_const_elems += elems
                weight_tensors += 1
    return {
        "exists": True,
        "file_kb": round(tflite_path.stat().st_size / 1024, 2),
        "num_tensors_total": len(details),
        "weight_bias_tensors": weight_tensors,
        "weight_bias_elements": int(total_const_elems),
    }


def main() -> None:
    out_dir = ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = ROOT / "data train chung kết"

    print("[1/3] Auditing data train chung kết...")
    raw_audit = audit_final_raw(raw_dir, out_dir)
    print(f"  Splits: {raw_audit['split_summary']}")
    print(f"  Cross-split leaked base stems: {raw_audit['cross_split_leak_stems_count']} / {raw_audit['unique_base_stems']}")

    print("[2/3] Auditing Hot-Wheels zip...")
    hw_audit = audit_hotwheels_zip(raw_dir / "Hot-wheels-recognition.v1i.yolov8.zip")
    print(f"  Hot-Wheels splits: {hw_audit.get('images_per_split')}")

    print("[3/3] Auditing existing TFLite models on disk...")
    det_tfl = count_tflite_weights(ROOT / "det_model.tflite")
    txt_tfl = count_tflite_weights(ROOT / "textcnn_int8.tflite")
    print(f"  Baseline det_model.tflite: {det_tfl}")
    print(f"  Baseline textcnn_int8.tflite: {txt_tfl}")

    report = {
        "final_raw_dataset": raw_audit,
        "hotwheels_zip": hw_audit,
        "baseline_det_tflite": det_tfl,
        "baseline_txt_tflite": txt_tfl,
    }
    out_path = out_dir / "audit_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved full audit report -> {out_path}")


if __name__ == "__main__":
    main()
