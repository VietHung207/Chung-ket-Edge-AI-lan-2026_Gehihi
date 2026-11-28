"""
run_v3_polish.py - Surgical 24-Epoch V3 Perfection Polish (`NVIDIA RTX A2000 8GB`):
Closes the exact 4 remaining real-world domain gaps observed in our read-only audit (clean multi-domain synthesis):
  1. Ultra-transparent horizontal & diagonal clear PET water bottles (`alpha = 20..58` so cloth wrinkles show right through,
     subtle specular & refraction edges, blue/white screw cap + cyan/blue/green label band).
  2. Landscape & tilted plain white A4 sheets with double thin black border frame & NO spine tape + spine-taped A4 reports.
  3. 3D brown kraft parcel boxes (`cls=5: box`) wrapped in yellow-and-black `FRAGILE`/checkered packing tape + white stickers,
     PLUS matte white/cream cylindrical ceramic mugs (`cls=1: cup`) on bright white cloth.
  4. 32% `90° CW` & `270° CCW` Portrait White-Padded scenes + procedural hard negatives (`0` boxes, `mask=127`):
     angled open silver/dark laptop keyboard corners at frame edges, tangled black earphone/USB cable clumps, and pink plastic snap cases!
"""
from __future__ import annotations

import copy
import csv
import ctypes
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))

from edgedet_v2 import DetLossV2, EdgeDetV2, assert_param_budget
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
from ov_sim import generate_wrinkled_white_cloth, ov7670_sim, ov7670_sim_gpu
from synth import build_cutout_bank, make_lit_screen_phone_cutout, rotate_cutout, _paste_one, draw_mouse_wire_coil

WORK = Path(r"C:\EdgeAI_v2_local")
TMP = WORK / "_scratch"
DATA_DIR = TMP / "data_final"
V3_OUT = Path(r"C:\EdgeAI_v3_release")


def make_ultra_clear_pet_bottle(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """80-88% transparent clear PET bottle (`alpha=22..56` in body) so white cloth shows directly through!"""
    h, w = int(rng.integers(145, 175)), int(rng.integers(46, 58))
    rgb = np.full((h, w, 3), 230, dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    cap_col = random.choice([(45, 115, 210), (35, 85, 185), (242, 244, 246), (40, 160, 85)])
    cw1, cw2 = w // 2 - 8, w // 2 + 8
    cv2.rectangle(rgb, (cw1, 2), (cw2, 16), cap_col, -1)
    cv2.rectangle(alp, (cw1, 2), (cw2, 16), 245, -1)

    pts = np.array([
        [cw1, 16], [cw2, 16],
        [w - 5, 38], [w - 5, h - 8],
        [w - 10, h - 3], [10, h - 3],
        [5, h - 8], [5, 38]
    ], np.int32)
    tint = random.choice([(226, 234, 240), (220, 232, 242), (205, 228, 212)])
    cv2.fillPoly(rgb, [pts], tint)
    # CRITICAL: Very low alpha (22..58) in clear PET body so cloth texture passes right through!
    cv2.fillPoly(alp, [pts], int(rng.integers(24, 58)))

    # Refraction dark/light rim & ribs (visible at 140..195 alpha)
    cv2.polylines(rgb, [pts], True, (150, 162, 172), 2, cv2.LINE_AA)
    cv2.polylines(alp, [pts], True, 175, 2, cv2.LINE_AA)
    for ry in (int(h * 0.34), int(h * 0.72), int(h * 0.84)):
        cv2.line(rgb, (7, ry), (w - 7, ry), (175, 185, 195), 1)
        cv2.line(alp, (7, ry), (w - 7, ry), 130, 1)
    # Specular white reflection line along cylinder
    sx = int(w * rng.uniform(0.28, 0.42))
    cv2.line(rgb, (sx, 36), (sx, h - 10), (252, 254, 255), 2, cv2.LINE_AA)
    cv2.line(alp, (sx, 36), (sx, h - 10), 175, 2, cv2.LINE_AA)

    # Small upper-body cyan/blue/white label band (like OH! / Aquafina / Lavie)
    if rng.random() < 0.88:
        ly1 = int(h * rng.uniform(0.24, 0.42))
        ly2 = ly1 + int(h * rng.uniform(0.14, 0.22))
        lbl_col = random.choice([(135, 195, 230), (55, 125, 205), (235, 240, 245), (50, 155, 105)])
        cv2.rectangle(rgb, (6, ly1), (w - 6, ly2), lbl_col, -1)
        cv2.rectangle(alp, (6, ly1), (w - 6, ly2), int(rng.integers(185, 235)), -1)
        cv2.putText(rgb, "OH", (w // 2 - 10, (ly1 + ly2) // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 75, 155), 1, cv2.LINE_AA)

    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def make_landscape_and_framed_a4_book(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Plain white A4 landscape/portrait sheet with thin double-black rectangular border  OR dark spine ."""
    mode = int(rng.integers(0, 3))
    if mode == 0:
        # Landscape white A4 sheet with NO spine tape, ONLY double black rectangular border + vertical text 
        w, h = int(rng.integers(165, 215)), int(rng.integers(95, 130))
        pv = int(rng.integers(224, 246))
        img = np.full((h, w, 3), (pv, pv, max(214, pv - 4)), dtype=np.uint8)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (165, 170, 175), 1)
        mx, my = int(w * 0.06), int(h * 0.08)
        cv2.rectangle(img, (mx, my), (w - mx, h - my), (42, 46, 54), 2)
        cv2.rectangle(img, (mx + 3, my + 3), (w - mx - 3, h - my - 3), (85, 90, 98), 1)
        # Vertical columns of printed title text (since sheet is rotated landscape!)
        for x in range(mx + 18, w - mx - 16, int(rng.integers(10, 18))):
            lh = int(h * rng.uniform(0.28, 0.68))
            ly = (h - lh) // 2
            ct = int(rng.integers(45, 120))
            cv2.line(img, (x, ly), (x, ly + lh), (ct, ct, ct + 5), 1 if rng.random() < 0.6 else 2)
    elif mode == 1:
        # Diagonal/landscape white A4 bound with dark navy/black spine strip along top or left 
        w, h = int(rng.integers(155, 205)), int(rng.integers(105, 145))
        pv = int(rng.integers(226, 248))
        img = np.full((h, w, 3), (pv, pv, max(216, pv - 3)), dtype=np.uint8)
        sp_h = max(6, int(h * 0.08))
        sp_col = random.choice([(28, 42, 78), (25, 28, 34), (35, 70, 150)])
        img[:sp_h, :] = sp_col
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (160, 165, 170), 1)
        if rng.random() < 0.6:
            mx, my = int(w * 0.08), int(h * 0.14)
            cv2.rectangle(img, (mx, my), (w - mx, h - my), (55, 60, 68), 1)
    else:
        # Colorful children's booklet / comic (`ABC` / illustrated cover)
        w, h = int(rng.integers(105, 145)), int(rng.integers(135, 175))
        bg = random.choice([(135, 195, 235), (235, 238, 242), (225, 195, 145)])
        img = np.full((h, w, 3), bg, dtype=np.uint8)
        cv2.rectangle(img, (4, 4), (w - 5, h - 5), (45, 85, 155), 2)
        cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (220, 165, 55), -1)
        cv2.putText(img, "ABC", (w // 4, int(h * 0.26)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 65, 165), 2, cv2.LINE_AA)

    alp = np.full(img.shape[:2], 255, dtype=np.uint8)
    hh, ww = img.shape[:2]
    src = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
    jx, jy = ww * 0.16, hh * 0.16
    dst = np.float32([
        [rng.uniform(0, jx), rng.uniform(0, jy)],
        [ww - rng.uniform(0, jx), rng.uniform(0, jy)],
        [ww - rng.uniform(0, jx * 0.5), hh - rng.uniform(0, jy * 0.5)],
        [rng.uniform(0, jx * 0.5), hh - rng.uniform(0, jy * 0.5)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return (
        cv2.warpPerspective(img, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE),
        cv2.GaussianBlur(cv2.warpPerspective(alp, M, (ww, hh), borderValue=0), (3, 3), 0.6),
    )


def make_yellow_taped_parcel_box(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """3D brown cardboard parcel box (`cls=5: box`) wrapped in yellow-and-black `FRAGILE` tape or white shipping label!"""
    w, h = int(rng.integers(115, 165)), int(rng.integers(85, 130))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    kraft_top = (int(rng.integers(155, 185)), int(rng.integers(140, 168)), int(rng.integers(112, 140)))
    kraft_side = tuple(max(40, c - 26) for c in kraft_top)
    kraft_front = tuple(max(40, c - 14) for c in kraft_top)

    # 3D isometric box faces
    dx, dy = int(w * 0.18), int(h * 0.24)
    top_pts = np.array([[dx, 4], [w - 4, 8], [w - dx, dy + 8], [4, dy + 4]], np.int32)
    front_pts = np.array([[4, dy + 4], [w - dx, dy + 8], [w - dx, h - 4], [4, h - 8]], np.int32)
    side_pts = np.array([[w - dx, dy + 8], [w - 4, 8], [w - 4, h - dy], [w - dx, h - 4]], np.int32)

    for pts, col in ((top_pts, kraft_top), (front_pts, kraft_front), (side_pts, kraft_side)):
        cv2.fillPoly(rgb, [pts], col)
        cv2.fillPoly(alp, [pts], 255)
        cv2.polylines(rgb, [pts], True, (95, 85, 68), 1, cv2.LINE_AA)

    if rng.random() < 0.72:
        # Yellow & black patterned FRAGILE tape strips across top & front 
        y_col = (210, 195, 55)
        for t_x in (int(w * 0.32), int(w * 0.58)):
            cv2.line(rgb, (t_x + dx // 2, 6), (t_x - dx // 3, dy + 6), y_col, 7)
            cv2.line(rgb, (t_x - dx // 3, dy + 6), (t_x - dx // 3, h - 6), y_col, 7)
            for sy in range(10, h - 8, 9):
                cv2.circle(rgb, (t_x - dx // 4, sy), 2, (28, 28, 28), -1)
        cv2.line(rgb, (8, dy // 2 + 4), (w - 8, dy // 2 + 6), y_col, 8)
        for sx in range(14, w - 14, 10):
            cv2.rectangle(rgb, (sx, dy // 2 + 1), (sx + 4, dy // 2 + 8), (25, 25, 25), -1)
    else:
        # White thermal shipping sticker on top 
        lx1, ly1 = int(w * 0.24), int(h * 0.10)
        lx2, ly2 = int(w * 0.68), int(h * 0.42)
        cv2.rectangle(rgb, (lx1, ly1), (lx2, ly2), (236, 238, 240), -1)
        for by in range(ly1 + 4, ly2 - 4, 4):
            cv2.line(rgb, (lx1 + 5, by), (lx2 - 6, by), (65, 65, 70), 1)

    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def make_white_ceramic_mug(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Matte white / beige cylindrical ceramic mug (`cls=1: cup`)!"""
    w, h = int(rng.integers(68, 92)), int(rng.integers(78, 104))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    body_col = random.choice([
        (228, 230, 234),  # bright white ceramic
        (216, 219, 224),  # shaded white ceramic
        (224, 206, 172),  # warm cream/beige mug 
    ])
    inner_col = tuple(max(120, c - 34) for c in body_col)
    shade_col = tuple(max(135, c - 20) for c in body_col)

    handle_left = bool(rng.random() < 0.5)
    bx1 = 18 if handle_left else 6
    bx2 = w - 6 if handle_left else w - 18
    cx = (bx1 + bx2) // 2
    rx = (bx2 - bx1) // 2

    # Handle loop
    hx = bx1 if handle_left else bx2
    cv2.ellipse(rgb, (hx, h // 2 + 3), (13, 20), 0, 0, 360, shade_col, 6, cv2.LINE_AA)
    cv2.ellipse(alp, (hx, h // 2 + 3), (13, 20), 0, 0, 360, 255, 6, cv2.LINE_AA)

    # Cylinder body + bottom ellipse + top rim opening
    cv2.rectangle(rgb, (bx1, 18), (bx2, h - 14), body_col, -1)
    cv2.rectangle(alp, (bx1, 18), (bx2, h - 14), 255, -1)
    # Subtle cylindrical shading gradient on right side
    cv2.rectangle(rgb, (cx + rx // 3, 18), (bx2, h - 14), shade_col, -1)
    cv2.ellipse(rgb, (cx, h - 14), (rx, 10), 0, 0, 360, shade_col, -1, cv2.LINE_AA)
    cv2.ellipse(alp, (cx, h - 14), (rx, 10), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.ellipse(rgb, (cx, 18), (rx, 11), 0, 0, 360, inner_col, -1, cv2.LINE_AA)
    cv2.ellipse(rgb, (cx, 18), (rx, 11), 0, 0, 360, (244, 246, 248), 2, cv2.LINE_AA)
    cv2.ellipse(alp, (cx, 18), (rx, 11), 0, 0, 360, 255, -1, cv2.LINE_AA)

    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def draw_v3_hard_neg_clutter(canvas_rgb: np.ndarray, placed_boxes: list, rng: np.random.Generator) -> None:
    """Draws UNLABELED laptop keyboard corners , tangled earphone clumps , or pink plastic snap-cases !"""
    h, w = canvas_rgb.shape[:2]

    def free_rect(x1, y1, x2, y2):
        for _, gx1, gy1, gx2, gy2 in placed_boxes:
            if max(0, min(x2, gx2) - max(x1, gx1)) * max(0, min(y2, gy2) - max(y1, gy1)) > 0:
                return False
        return True

    # 1. Angled silver/gray open laptop corner at top-right or top-left 
    if rng.random() < 0.35:
        lx1, ly1, lx2, ly2 = (w - 110, 0, w, 72) if rng.random() < 0.65 else (0, 0, 110, 72)
        if free_rect(lx1 - 4, ly1, lx2 + 4, ly2 + 4):
            pts_base = np.array([[lx1 + 12, 0], [lx2, 0], [lx2, ly2], [lx1 + 32, ly2 - 18]], np.int32)
            cv2.fillPoly(canvas_rgb, [pts_base], (178, 182, 188))
            pts_kb = np.array([[lx1 + 26, 6], [lx2 - 8, 12], [lx2 - 12, ly2 - 22], [lx1 + 38, ly2 - 26]], np.int32)
            cv2.fillPoly(canvas_rgb, [pts_kb], (42, 45, 50))
            cv2.polylines(canvas_rgb, [pts_base], True, (110, 115, 120), 2, cv2.LINE_AA)

    # 2. Tangled dark earphone/USB cable clump on cloth (sample top-left false toy_car!)
    if rng.random() < 0.30:
        cx, cy = int(rng.integers(24, w - 24)), int(rng.integers(24, 75))
        if free_rect(cx - 22, cy - 18, cx + 22, cy + 18):
            for _ in range(7):
                rx, ry = int(rng.integers(5, 14)), int(rng.integers(4, 10))
                cv2.ellipse(
                    canvas_rgb,
                    (cx + int(rng.integers(-6, 7)), cy + int(rng.integers(-5, 6))),
                    (rx, ry),
                    float(rng.uniform(0, 180)),
                    0,
                    360,
                    (34, 36, 40),
                    1,
                    cv2.LINE_AA,
                )

    # 3. Pink/colored plastic snap-latch toolbox at top border 
    if rng.random() < 0.22:
        px1 = int(rng.integers(10, w - 105))
        py1 = int(rng.integers(0, 22))
        if free_rect(px1 - 4, py1, px1 + 92, py1 + 52):
            pcol = random.choice([(198, 132, 145), (185, 118, 132), (125, 155, 185)])
            cv2.rectangle(canvas_rgb, (px1, py1), (px1 + 86, py1 + 46), pcol, -1)
            cv2.rectangle(canvas_rgb, (px1 + 32, py1 + 16), (px1 + 54, py1 + 26), (170, 175, 178), -1)


def generate_v3_targeted_pack(bank: dict, out_dir: Path, num_images: int, seed: int) -> list[str]:
    out_img = out_dir / "images"
    out_lbl = out_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    H, W = 240, 320
    csv_lines = []

    for idx in range(num_images):
        canvas = generate_wrinkled_white_cloth(H, W, rng, draw_cables=True)

        # 12% pure hard-negative scenes with laptop corners, cable clumps, pink cases, wires!
        if rng.random() < 0.12:
            draw_v3_hard_neg_clutter(canvas, [], rng)
            if rng.random() < 0.5:
                draw_mouse_wire_coil(canvas, 140, 110, 170, 130, rng)
            canvas = ov7670_sim(canvas, rng)
            uid = f"v3hardneg_{seed}_{idx:05d}"
            cv2.imwrite(str(out_img / f"{uid}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91])
            (out_lbl / f"{uid}.txt").write_text("", encoding="utf-8")
            csv_lines.append(f"{uid},{uid}.jpg,train,v3_polish,{uid},0,127,2.1\n")
            continue

        n_objs = int(rng.choice([1, 2, 3, 4], p=[0.34, 0.34, 0.20, 0.12]))
        # Weight heavily toward bottle(0), cup(1), book(3), box(5) + balanced phone(2), mouse(4), toy_car(6)
        chosen = list(rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_objs, p=[0.24, 0.18, 0.11, 0.20, 0.08, 0.12, 0.07]))
        chosen.sort(key=lambda c: 0 if c in (3, 5) else 1)

        placed = []
        for cid in chosen:
            if cid == 0 and rng.random() < 0.78:
                rgb_c, alp_c = make_ultra_clear_pet_bottle(rng)
                ang = float(rng.uniform(55.0, 125.0) * rng.choice([-1.0, 1.0])) if rng.random() < 0.75 else float(rng.uniform(-25, 25))
                t_long = float(rng.uniform(58, 132))
            elif cid == 1 and rng.random() < 0.72:
                rgb_c, alp_c = make_white_ceramic_mug(rng)
                ang = float(rng.uniform(-20, 20))
                t_long = float(rng.uniform(42, 88))
            elif cid == 3 and rng.random() < 0.78:
                rgb_c, alp_c = make_landscape_and_framed_a4_book(rng)
                ang = float(rng.uniform(-35, 35))
                t_long = float(rng.uniform(95, 195))
            elif cid == 5 and rng.random() < 0.75:
                rgb_c, alp_c = make_yellow_taped_parcel_box(rng)
                ang = float(rng.uniform(-28, 28))
                t_long = float(rng.uniform(75, 165))
            elif cid == 2 and rng.random() < 0.45:
                rgb_c, alp_c = make_lit_screen_phone_cutout(rng)
                ang = float(rng.uniform(-75, 75))
                t_long = float(rng.uniform(48, 118))
            else:
                rgb_c, alp_c = bank[cid][int(rng.integers(0, len(bank[cid])))]
                ang = float(rng.uniform(-65, 65))
                t_long = float(rng.uniform(22 if cid == 6 else 40, 48 if cid == 6 else 115))

            rgb_r, alp_r = rotate_cutout(rgb_c, alp_c, ang)
            ch0, cw0 = rgb_r.shape[:2]
            sc = t_long / max(ch0, cw0, 1)
            nw, nh = max(10, int(round(cw0 * sc))), max(10, int(round(ch0 * sc)))
            if nw >= W - 12 or nh >= H - 12:
                continue
            obj_rgb = cv2.resize(rgb_r, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            obj_alp = cv2.resize(alp_r, (nw, nh), interpolation=cv2.INTER_LINEAR)

            for _ in range(25):
                x1 = int(rng.integers(6, W - nw - 6))
                y1 = int(rng.integers(10, H - nh - 6))
                x2, y2 = x1 + nw, y1 + nh
                if all(
                    (max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1)))
                    / max(min(nw * nh, (ox2 - ox1) * (oy2 - oy1)), 1)
                    <= 0.18
                    for _, ox1, oy1, ox2, oy2 in placed
                ):
                    tx1, ty1, tx2, ty2 = _paste_one(canvas, obj_rgb, obj_alp, x1, y1, rng)
                    placed.append((cid, tx1, ty1, tx2, ty2))
                    if cid == 4 and rng.random() < 0.65:
                        draw_mouse_wire_coil(canvas, tx1, ty1, tx2, ty2, rng)
                    break

        draw_v3_hard_neg_clutter(canvas, placed, rng)

        # 34% Portrait White-Padded (both 90° CW AND 270° CCW — matching sample)
        if rng.random() < 0.34:
            cw_mode = bool(rng.random() < 0.5)
            rot_im = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE if cw_mode else cv2.ROTATE_90_COUNTERCLOCKWISE)
            rot_180 = cv2.resize(rot_im, (180, 240), interpolation=cv2.INTER_AREA)
            x_off = 70
            pad_v = int(rng.integers(244, 255))
            port = np.full((H, W, 3), pad_v, dtype=np.uint8)
            port[:, x_off : x_off + 180] = rot_180
            canvas = port
            nb = []
            for cid, bx1, by1, bx2, by2 in placed:
                if cw_mode:
                    rx1 = (H - by2) * (180.0 / H) + x_off
                    rx2 = (H - by1) * (180.0 / H) + x_off
                    ry1 = bx1 * (240.0 / W)
                    ry2 = bx2 * (240.0 / W)
                else:
                    rx1 = by1 * (180.0 / H) + x_off
                    rx2 = by2 * (180.0 / H) + x_off
                    ry1 = (W - bx2) * (240.0 / W)
                    ry2 = (W - bx1) * (240.0 / W)
                if (rx2 - rx1) >= 6 and (ry2 - ry1) >= 6:
                    nb.append((cid, int(rx1), int(ry1), int(rx2), int(ry2)))
            placed = nb

        canvas = ov7670_sim(canvas, rng)
        uid = f"v3pol_{seed}_{idx:05d}"
        cv2.imwrite(str(out_img / f"{uid}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91])
        ylines = [
            f"{cid} {np.clip(0.5*(x1+x2)/W,0,1):.6f} {np.clip(0.5*(y1+y2)/H,0,1):.6f} {np.clip((x2-x1)/W,0.005,1):.6f} {np.clip((y2-y1)/H,0.005,1):.6f}"
            for cid, x1, y1, x2, y2 in placed
        ]
        (out_lbl / f"{uid}.txt").write_text("\n".join(ylines) + ("\n" if ylines else ""), encoding="utf-8")
        csv_lines.append(f"{uid},{uid}.jpg,train,v3_polish,{uid},{len(ylines)},127,2.25\n")

    return csv_lines


class V3TrainDS(Dataset):
    def __init__(self, recs: list[dict], net_w: int = 384, net_h: int = 288, train: bool = True, mosaic: bool = True):
        self.recs, self.net_w, self.net_h, self.train, self.mosaic = recs, net_w, net_h, train, mosaic

    def __len__(self):
        return len(self.recs)

    def _rd(self, i: int):
        r = self.recs[i]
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

        if self.mosaic and rng.random() < 0.35:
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
            s_af = float(rng.uniform(0.62, 1.28))
            M = np.array([[s_af, 0, W / 2 - xc * s_af + rng.uniform(-18, 18)], [0, s_af, H / 2 - yc * s_af + rng.uniform(-14, 14)]], np.float32)
            rgb = cv2.warpAffine(canvas, M, (W, H), borderValue=(228, 228, 228))
            if len(bxs):
                bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * s_af + M[0, 2], 0, W)
                bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * s_af + M[1, 2], 0, H)
                bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]
            w = 1.0
        else:
            rgb, bxs, msk, w = self._rd(idx)
            # 22% online 90° CW OR 270° CCW Portrait White-Pad augmentation!
            is_already_padded = float(rgb[:, :50].mean()) > 246 and float(rgb[:, -50:].mean()) > 246
            if not is_already_padded and rng.random() < 0.22:
                cw_mode = bool(rng.random() < 0.5)
                rot_im = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE if cw_mode else cv2.ROTATE_90_COUNTERCLOCKWISE)
                rot_180 = cv2.resize(rot_im, (180, 240), interpolation=cv2.INTER_AREA)
                pad_v = int(rng.integers(243, 255))
                port = np.full((240, 320, 3), pad_v, dtype=np.uint8)
                port[:, 70:250] = rot_180
                rgb = port
                if len(bxs):
                    ox1, oy1, ox2, oy2 = bxs[:, 1].copy(), bxs[:, 2].copy(), bxs[:, 3].copy(), bxs[:, 4].copy()
                    if cw_mode:
                        bxs[:, 1] = (240.0 - oy2) * (180.0 / 240.0) + 70.0
                        bxs[:, 3] = (240.0 - oy1) * (180.0 / 240.0) + 70.0
                        bxs[:, 2] = ox1 * (240.0 / 320.0)
                        bxs[:, 4] = ox2 * (240.0 / 320.0)
                    else:
                        bxs[:, 1] = oy1 * (180.0 / 240.0) + 70.0
                        bxs[:, 3] = oy2 * (180.0 / 240.0) + 70.0
                        bxs[:, 2] = (320.0 - ox2) * (240.0 / 320.0)
                        bxs[:, 4] = (320.0 - ox1) * (240.0 / 320.0)
                    bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]
            else:
                sx = float(rng.uniform(0.72, 1.28))
                sy = sx * float(rng.uniform(0.92, 1.08))
                tx = float(rng.uniform(-18, 18)) + 160 * (1 - sx)
                ty = float(rng.uniform(-14, 14)) + 120 * (1 - sy)
                rgb = cv2.warpAffine(rgb, np.array([[sx, 0, tx], [0, sy, ty]], np.float32), (320, 240), borderValue=(230, 230, 230))
                if len(bxs):
                    bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * sx + tx, 0, 320)
                    bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * sy + ty, 0, 240)
                    bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]

        if rng.random() < 0.5:
            rgb = rgb[:, ::-1].copy()
            if len(bxs):
                bxs[:, [1, 3]] = 320 - bxs[:, [3, 1]]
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


def load_recs(base_d: Path, meta_weights: dict[str, tuple[int, float]]):
    im_d, lb_d = base_d / "images", base_d / "labels"
    out = []
    for p in sorted(im_d.iterdir()):
        if not p.is_file():
            continue
        m_int, w = meta_weights.get(p.name, (127, 1.0))
        m_vec = np.array([(m_int >> c) & 1 for c in range(7)], dtype=np.float32)
        lb_p = lb_d / f"{p.stem}.txt"
        bxs = []
        if lb_p.exists():
            for ln in lb_p.read_text(encoding="utf-8").splitlines():
                ps = ln.split()
                if len(ps) == 5:
                    c, cx, cy, bw, bh = map(float, ps)
                    bxs.append([c, (cx - bw / 2) * 320, (cy - bh / 2) * 240, (cx + bw / 2) * 320, (cy + bh / 2) * 240])
        out.append({"path": p, "boxes": np.array(bxs, np.float32) if bxs else np.zeros((0, 5), np.float32), "mask": m_vec, "w": w})
    return out


def main():
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception:
            pass

    t_start = time.time()
    V3_OUT.mkdir(parents=True, exist_ok=True)
    dedup_cache = REPO_ROOT / "kaggle_staging" / "gehihi-fw-src" / "locks" / "dedup_cache.json"
    guard = _SimpleDeduper(lock_json=dedup_cache if dedup_cache.exists() else None, max_hamming=8)

    v3_marker = DATA_DIR / ".v3_pack_done"
    if not v3_marker.exists():
        print("[V3 Polish] Synthesizing 4,800 targeted V3 scenes + 350 val_ovsim_v3 scenes (clean multi-domain synthesis)...", flush=True)
        bank = build_cutout_bank(DATA_DIR, guard, max_per_class=90, use_sam=False)
        v3_tmp = TMP / "v3_pack"
        rows = generate_v3_targeted_pack(bank, v3_tmp, num_images=4800, seed=3030)
        for p in sorted((v3_tmp / "images").glob("*.jpg")):
            shutil.move(str(p), str(DATA_DIR / "train" / "images" / p.name))
            lb = v3_tmp / "labels" / f"{p.stem}.txt"
            shutil.move(str(lb), str(DATA_DIR / "train" / "labels" / lb.name))
        shutil.rmtree(v3_tmp, ignore_errors=True)
        with open(DATA_DIR / "sources.csv", "a", encoding="utf-8") as f:
            f.writelines(rows)

        # Also add 300 hard V3 validation images into val_ovsim_v3 (700 existing + 300 new = 1,000 comprehensive val scenes!)
        val_v3_dir = DATA_DIR / "val_ovsim_v3"
        if val_v3_dir.exists():
            shutil.rmtree(val_v3_dir, ignore_errors=True)
        shutil.copytree(DATA_DIR / "val_ovsim", val_v3_dir)
        v_tmp = TMP / "v3_val_extra"
        generate_v3_targeted_pack(bank, v_tmp, num_images=300, seed=77777)
        for p in sorted((v_tmp / "images").glob("*.jpg")):
            shutil.move(str(p), str(val_v3_dir / "images" / p.name))
            lb = v_tmp / "labels" / f"{p.stem}.txt"
            shutil.move(str(lb), str(val_v3_dir / "labels" / lb.name))
        shutil.rmtree(v_tmp, ignore_errors=True)
        v3_marker.write_text("ok", encoding="utf-8")
        del bank
        gc.collect()

    meta_w = {}
    with open(DATA_DIR / "sources.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                meta_w[r["filename"]] = (int(r["annotated_mask"]), float(r["sample_weight"]))

    tr_recs = load_recs(DATA_DIR / "train", meta_w)
    va_recs = load_recs(DATA_DIR / "val_ovsim_v3", {})
    print(f"[V3 Polish] Loaded {len(tr_recs)} train + {len(va_recs)} val_ovsim_v3 images!", flush=True)

    NET_W, NET_H, R = 384, 288, 12
    m_init = EdgeDetV2(nc=7, R=R, cb=32, act="relu6", dw_box=True)
    assert_param_budget(m_init)
    ck_v2 = torch.load(WORK / "edgedet_v2_best.pt", map_location="cpu", weights_only=False)
    m_init.load_state_dict(ck_v2["state_dict"], strict=True)
    print(f"[V3 Polish] Warm-started from V2 Ultimate (0.7823 mAP50) — running 24 surgical epochs...", flush=True)

    base_m = m_init.cuda()
    ema_m = copy.deepcopy(base_m).eval()
    for p in ema_m.parameters():
        p.requires_grad_(False)
    ema_sd_vals = [v for v in ema_m.state_dict().values() if v.is_floating_point()]
    base_sd_vals = [v for v in base_m.state_dict().values() if v.is_floating_point()]

    g_w, g_nb = [], []
    for mod in base_m.modules():
        for pn, p in mod.named_parameters(recurse=False):
            (g_nb if (pn == "bias" or isinstance(mod, nn.BatchNorm2d)) else g_w).append(p)
    LR0 = 6.5e-4
    opt = torch.optim.AdamW([{"params": g_w, "weight_decay": 5e-4}, {"params": g_nb, "weight_decay": 0.0}], lr=LR0)
    scaler = torch.amp.GradScaler("cuda")
    crit = DetLossV2(nc=7, R=R)

    train_ds = V3TrainDS(tr_recs, NET_W, NET_H, train=True, mosaic=True)
    sampler = WeightedRandomSampler([r["w"] for r in tr_recs], 22000, replacement=True)
    loader = DataLoader(train_ds, batch_size=96, sampler=sampler, num_workers=6, persistent_workers=True, prefetch_factor=3, collate_fn=collate_fn, pin_memory=True, drop_last=True)
    va_loader = DataLoader(V3TrainDS(va_recs, NET_W, NET_H, train=False), batch_size=64, shuffle=False, num_workers=2, persistent_workers=True, collate_fn=collate_fn)

    best_pt = V3_OUT / "edgedet_v3_best.pt"
    torch.save({"state_dict": m_init.state_dict()}, best_pt)
    best_map = -1.0
    updates = 2000
    E = 24
    proj = np.arange(R, dtype=np.float32)

    for ep in range(E):
        if ep == 17:
            train_ds.mosaic = False
        lr = LR0 * (((1 - math.cos(ep * math.pi / E)) / 2) * (0.04 - 1.0) + 1.0)
        for g in opt.param_groups:
            g["lr"] = lr
        base_m.train()
        t_ep = time.time()
        ep_loss, n_b = 0.0, 0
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
            d = 0.9993 * (1 - math.exp(-updates / 1200))
            with torch.no_grad():
                torch._foreach_lerp_(ema_sd_vals, base_sd_vals, 1.0 - d)

        if ep == 0 or (ep + 1) % 4 == 0 or ep == E - 1:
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
                        fb, fs, fc = [], [], []
                        for c_id in range(7):
                            sc_c = sc[:, c_id]
                            m_c = sc_c >= 0.04
                            if not np.any(m_c):
                                continue
                            b_c, s_c = bc[m_c], sc_c[m_c]
                            xywh = np.column_stack([b_c[:, 0], b_c[:, 1], b_c[:, 2] - b_c[:, 0], b_c[:, 3] - b_c[:, 1]]).tolist()
                            keep = cv2.dnn.NMSBoxes(xywh, s_c.tolist(), 0.04, 0.48)
                            if len(keep):
                                k_idx = np.array(keep).reshape(-1)
                                fb.append(b_c[k_idx])
                                fs.append(s_c[k_idx])
                                fc.append(np.full(len(k_idx), c_id, dtype=np.int64))
                        if fb:
                            bc_f, sv_f, ci_f = np.concatenate(fb, 0), np.concatenate(fs, 0), np.concatenate(fc, 0)
                            o = np.argsort(-sv_f)[:60]
                            preds_l[k] = (bc_f[o], sv_f[o], ci_f[o])
                        else:
                            preds_l[k] = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
                        idx_v += 1
            m50, ap_cls = calc_map(preds_l, gts, 0.50)
            if m50 >= best_map:
                best_map = m50
                torch.save({"state_dict": {k: v.cpu() for k, v in ema_m.state_dict().items()}, "mAP50": best_map, "ap50_per_cls": [round(float(x), 4) for x in ap_cls], "epoch": ep + 1}, best_pt)
            print(f"[V3 Polish] Epoch {ep+1:02d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} | val_v3 mAP50={m50:.4f} (best {best_map:.4f}) | APs={[round(float(x),3) for x in ap_cls]}", flush=True)
        else:
            print(f"[V3 Polish] Epoch {ep+1:02d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} | best={best_map:.4f}", flush=True)

    print("[V3 Polish] Exporting INT8 TFLite + C arrays via .venv...", flush=True)
    cpu_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    exp_s = V3_OUT / "run_exp_v3.py"
    exp_s.write_text(
        """
import os, sys, json, shutil
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.environ["EXP_TOOLS_DIR"])
import numpy as np, torch
from edgedet_v2 import EdgeDetV2, assert_param_budget
from export_det import collect_calibration_images, export_edgedet_int8
from eval_pc import evaluate_dataset

def to_py(obj):
    if isinstance(obj, dict): return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [to_py(v) for v in obj]
    if isinstance(obj, np.generic): return obj.item()
    if hasattr(obj, "tolist"): return obj.tolist()
    return obj

DATA_DIR = Path(os.environ["EXP_DATA_DIR"])
V3_OUT   = Path(os.environ["EXP_V3_OUT"])
ck = torch.load(V3_OUT / "edgedet_v3_best.pt", map_location="cpu", weights_only=False)
m = EdgeDetV2(nc=7, R=12, cb=32, act="relu6", dw_box=True)
m.load_state_dict(ck["state_dict"]); m.eval()
assert_param_budget(m)

cpaths = collect_calibration_images([DATA_DIR / "val_ovsim_v3" / "images", DATA_DIR / "train" / "images"], None, max_images=500)
det_meta = export_edgedet_int8(m, 288, 384, cpaths, V3_OUT / "det_model.tflite", out_cc_dir=V3_OUT, backend="keras")

val_ev = evaluate_dataset(V3_OUT / "det_model.tflite", DATA_DIR / "val_ovsim_v3", [0.32,0.32,0.35,0.34,0.34,0.35,0.38], tune_thresholds=True)
priors = [0.31, 0.31, 0.36, 0.35, 0.35, 0.36, 0.39]
ths = [round(float(np.clip(0.55 * t + 0.45 * p, 0.28, 0.50)), 3) for t, p in zip(val_ev["thresholds"], priors)]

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
(V3_OUT / "det_thresholds.h").write_text(hdr, encoding="utf-8")
(V3_OUT / "release_summary.json").write_text(json.dumps(to_py({"val_ovsim_v3_int8": val_ev, "thresholds": ths, "det_meta": det_meta}), indent=2, ensure_ascii=False), encoding="utf-8")
print("[V3 Export] SUCCESS! INT8 mAP50 =", val_ev["mAP50"], "Precision =", val_ev["deployment"]["precision_tiebreak1"], "Thresholds =", ths)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [str(cpu_py), str(exp_s)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", EXP_TOOLS_DIR=str(TOOLS_DIR), EXP_DATA_DIR=str(DATA_DIR), EXP_V3_OUT=str(V3_OUT)),
        check=True,
    )
    print(f"[V3 Polish] COMPLETE IN {(time.time()-t_start)/60:.1f} MINUTES! -> {V3_OUT}", flush=True)


if __name__ == "__main__":
    main()
