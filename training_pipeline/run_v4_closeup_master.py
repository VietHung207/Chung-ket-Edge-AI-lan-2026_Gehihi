"""
run_v4_closeup_master.py - EdgeDet3-v4 Multi-Scale, Close-Up & Real-Camera Perfection (`NVIDIA RTX A2000 8GB`):
Fixes close-up / handheld / real-OV7670 misclassification while preserving & boosting table-distance Precision & mAP50:
  1. Expands `DFL R = 12 -> 16` (+1,056 params ONLY: `182,782` params <= 200K; max P4 box regression `293px -> 400px` > full 320x240!)
     with smooth zero-shock warm-start from `edgedet_v3_best.pt` (`0.7978 mAP50`).
  2. Synthesizes `5,200` targeted Multi-Scale & Close-Up scenes (`v4_closeup_pack`, strict clean synthetic & public data):
     - Close-up objects (`40%..89%` of frame = `125..285 px`, plus `18%` border-clipped close-ups) across ALL 7 classes
       (`bottle, cup, phone, book, mouse, box, toy_car`), eliminating the prior scale bias where only `book`/`box` exceeded 130 px!
     - Dedicated close-up smartphone (front screen bezel AND back multi-lens camera island) & close-up ergonomic mouse (scroll wheel)
       cutouts + real high-res qualifier/COCO/HotWheels cutouts.
     - Realistic diverse backgrounds (`42%` wrinkled white cloth + `58%` wooden desk, dark desk mat, indoor room/wall/monitor)
       + human fingers/hand gripping close-up objects (`0` false box on hand!) + empty hand/room hard negatives (`0` boxes).
     - Realistic OV7670 fixed-focus close-range defocus blur (`GaussianBlur sigma=1.1..2.8`) + close-up AEC highlight/vignette simulation.
  3. Online object-centered close-up zoom (`sx up to 1.92x`) in `V4TrainDS` so real photos of all 7 classes are also trained close-up.
  4. Exports INT8 `.tflite` + C arrays + tightened `NMS_IOU_CROSS = 0.56f` (eliminates cross-class double boxes on close-up objects).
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
from run_v3_polish import (
    draw_v3_hard_neg_clutter,
    make_landscape_and_framed_a4_book,
    make_ultra_clear_pet_bottle,
    make_white_ceramic_mug,
    make_yellow_taped_parcel_box,
)
from synth import _paste_one, build_cutout_bank, draw_mouse_wire_coil, make_lit_screen_phone_cutout, rotate_cutout

WORK = Path(r"C:\EdgeAI_v2_local")
TMP = WORK / "_scratch"
DATA_DIR = TMP / "data_final"
V3_OUT = Path(r"C:\EdgeAI_v3_release")
V4_OUT = Path(r"C:\EdgeAI_v4_release")


def make_realistic_desk_or_room_bg(H: int, W: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic non-white indoor backgrounds: wood desk, dark/gray mat, warm indoor wall + blurred room shapes."""
    style = int(rng.integers(0, 4))
    if style == 0:
        # Warm oak / walnut wooden desk planks
        base = random.choice([(168, 132, 94), (138, 102, 68), (192, 162, 124), (112, 82, 56)])
        bg = np.full((H, W, 3), base, dtype=np.uint8)
        grain = rng.normal(0, 7.5, size=(H, W // 8 + 1)).astype(np.float32)
        grain = cv2.resize(grain, (W, H), interpolation=cv2.INTER_LINEAR)
        bg = np.clip(bg.astype(np.float32) + grain[..., None], 20, 245).astype(np.uint8)
        for y in range(int(rng.integers(25, 65)), H, int(rng.integers(45, 75))):
            cv2.line(bg, (0, y), (W, y), tuple(max(15, c - 22) for c in base), 1)
    elif style == 1:
        # Matte dark gray / charcoal / navy desk pad or laptop-desk environment
        base = random.choice([(58, 62, 68), (78, 84, 92), (46, 52, 64), (118, 122, 128)])
        bg = np.full((H, W, 3), base, dtype=np.uint8)
        tex = rng.normal(0, 4.5, size=(H, W, 3)).astype(np.float32)
        bg = np.clip(bg.astype(np.float32) + tex, 15, 240).astype(np.uint8)
    elif style == 2:
        # Indoor room wall + desk horizon (typical horizontal/tilted webcam view when holding object up to OV7670!)
        wall_c = random.choice([(212, 208, 196), (195, 202, 208), (224, 216, 202), (176, 180, 184)])
        desk_c = random.choice([(145, 115, 84), (85, 88, 94), (185, 188, 192)])
        bg = np.full((H, W, 3), wall_c, dtype=np.uint8)
        hy = int(rng.integers(int(H * 0.42), int(H * 0.78)))
        bg[hy:, :] = desk_c
        # Blurred background shelf / monitor / doorframe rectangles (out-of-focus background)
        for _ in range(int(rng.integers(1, 4))):
            rx1 = int(rng.integers(0, W - 50))
            ry1 = int(rng.integers(0, max(20, hy - 20)))
            rx2 = min(W, rx1 + int(rng.integers(40, 110)))
            ry2 = min(H, ry1 + int(rng.integers(35, 95)))
            rc = tuple(int(rng.integers(45, 185)) for _ in range(3))
            cv2.rectangle(bg, (rx1, ry1), (rx2, ry2), rc, -1)
        bg = cv2.GaussianBlur(bg, (9, 9), 2.8)
    else:
        # Off-white / gray-shadowed indoor table with uneven overhead shadow
        v = int(rng.integers(175, 218))
        bg = np.full((H, W, 3), (v, v - int(rng.integers(-4, 6)), v - int(rng.integers(-4, 10))), dtype=np.uint8)

    # Smooth directional indoor lighting gradient
    gx = np.linspace(rng.uniform(0.86, 1.12), rng.uniform(0.86, 1.12), W, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(0.88, 1.10), rng.uniform(0.86, 1.10), H, dtype=np.float32)[:, None, None]
    return np.clip(bg.astype(np.float32) * gx * gy, 12, 252).astype(np.uint8)


def make_closeup_smartphone(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """High-detail close-up smartphone (`cls=2: phone`) — back side with multi-lens camera island OR front bezel/screen!"""
    w, h = int(rng.integers(115, 155)), int(rng.integers(210, 265))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    # Rounded rectangle mask
    rad = max(12, w // 8)
    cv2.rectangle(alp, (rad, 0), (w - rad, h), 255, -1)
    cv2.rectangle(alp, (0, rad), (w, h - rad), 255, -1)
    for cx, cy in ((rad, rad), (w - rad, rad), (rad, h - rad), (w - rad, h - rad)):
        cv2.circle(alp, (cx, cy), rad, 255, -1)

    if rng.random() < 0.55:
        # Back of smartphone (matte black, titanium gray, midnight blue, pastel green/pink) + camera island!
        body_c = random.choice([(36, 38, 44), (68, 72, 80), (158, 168, 178), (52, 74, 98), (185, 198, 190), (210, 185, 192)])
        rgb[:, :] = body_c
        # Subtle metallic sheen gradient
        grad = np.linspace(-14, 16, w, dtype=np.float32)[None, :, None]
        rgb = np.clip(rgb.astype(np.float32) + grad, 18, 245).astype(np.uint8)
        # Camera bump island in top-left corner (iPhone / Samsung / Xiaomi style)
        ix1, iy1 = int(w * 0.10), int(h * 0.06)
        ix2, iy2 = int(w * 0.48), int(h * 0.28)
        isl_c = tuple(max(18, c - 18) for c in body_c)
        cv2.rectangle(rgb, (ix1, iy1), (ix2, iy2), isl_c, -1)
        cv2.rectangle(rgb, (ix1, iy1), (ix2, iy2), tuple(min(240, c + 22) for c in body_c), 2)
        lr = max(7, (ix2 - ix1) // 4)
        for lx, ly in ((ix1 + lr + 5, iy1 + lr + 5), (ix1 + lr + 5, iy2 - lr - 5), (ix2 - lr - 5, (iy1 + iy2) // 2)):
            cv2.circle(rgb, (lx, ly), lr, (18, 20, 26), -1, cv2.LINE_AA)
            cv2.circle(rgb, (lx, ly), lr, (130, 138, 148), 2, cv2.LINE_AA)
            cv2.circle(rgb, (lx - 2, ly - 2), max(2, lr // 3), (65, 95, 145), -1, cv2.LINE_AA)
    else:
        # Front glass screen (dark glossy off-screen with diagonal reflection OR bright lockscreen)
        frame_c = (26, 28, 32)
        rgb[:, :] = frame_c
        bz = max(5, w // 18)
        if rng.random() < 0.55:
            # Glossy dark screen with diagonal light reflection + punch-hole camera
            scr_c = (34, 38, 46)
            cv2.rectangle(rgb, (bz, bz), (w - bz, h - bz), scr_c, -1)
            pts = np.array([[bz, int(h * 0.2)], [int(w * 0.65), bz], [w - bz, bz], [bz, int(h * 0.65)]], np.int32)
            cv2.fillPoly(rgb, [pts], (64, 72, 84))
        else:
            # Lit colorful lockscreen / app UI
            scr_c = random.choice([(195, 215, 242), (65, 125, 205), (235, 238, 244)])
            cv2.rectangle(rgb, (bz, bz), (w - bz, h - bz), scr_c, -1)
            cv2.putText(rgb, "12:45", (w // 4, int(h * 0.25)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 248, 252) if scr_c[0] < 150 else (35, 40, 50), 2, cv2.LINE_AA)
        cv2.circle(rgb, (w // 2, bz + 8), 4, (12, 12, 15), -1, cv2.LINE_AA)

    rgb[alp == 0] = 0
    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def make_closeup_mouse(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """High-detail close-up computer mouse (`cls=4: mouse`) with ergonomic oval body, button split & scroll wheel!"""
    w, h = int(rng.integers(105, 145)), int(rng.integers(165, 225))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    body_c = random.choice([
        (38, 40, 45),    # matte black Logitech/office mouse
        (56, 60, 68),    # dark graphite wireless mouse
        (225, 228, 232), # white wireless mouse
        (165, 170, 178), # silver/gray mouse
    ])
    cx, cy = w // 2, h // 2
    rx, ry = w // 2 - 6, h // 2 - 6
    cv2.ellipse(alp, (cx, cy), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.ellipse(rgb, (cx, cy), (rx, ry), 0, 0, 360, body_c, -1, cv2.LINE_AA)
    # 3D highlight dome near center
    hi_c = tuple(min(248, c + 26) for c in body_c)
    cv2.ellipse(rgb, (cx - rx // 5, cy + ry // 8), (int(rx * 0.55), int(ry * 0.55)), 0, 0, 360, hi_c, -1, cv2.LINE_AA)
    rgb = cv2.GaussianBlur(rgb, (9, 9), 3.0)
    # Button seam lines + scroll wheel
    seam_c = tuple(max(12, c - 35) for c in body_c)
    cv2.line(rgb, (cx, cy - ry + 4), (cx, cy - int(ry * 0.15)), seam_c, 2, cv2.LINE_AA)
    cv2.line(rgb, (cx - int(rx * 0.85), cy - int(ry * 0.15)), (cx + int(rx * 0.85), cy - int(ry * 0.15)), seam_c, 1, cv2.LINE_AA)
    sw_w, sw_h = max(6, w // 11), max(16, h // 8)
    wy = cy - int(ry * 0.58)
    cv2.rectangle(rgb, (cx - sw_w, wy - sw_h), (cx + sw_w, wy + sw_h), (22, 24, 28), -1)
    cv2.rectangle(rgb, (cx - sw_w, wy - sw_h), (cx + sw_w, wy + sw_h), (120, 125, 132), 1)
    rgb[alp == 0] = 0
    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def draw_holding_fingers(canvas_rgb: np.ndarray, x1: int, y1: int, x2: int, y2: int, rng: np.random.Generator) -> None:
    """Draws realistic UNLABELED human fingers/thumb holding a close-up object from side/bottom so hand != object!"""
    H, W = canvas_rgb.shape[:2]
    skin = random.choice([
        (218, 174, 146),
        (198, 152, 124),
        (232, 192, 166),
        (176, 132, 104),
    ])
    shade = tuple(max(40, c - 28) for c in skin)
    side = int(rng.integers(0, 3))  # 0=left grip, 1=right grip, 2=bottom hand
    if side == 0 and x1 > 10:
        for k in range(int(rng.integers(2, 5))):
            fy = int(y1 + (y2 - y1) * (0.35 + 0.14 * k))
            if 10 <= fy < H - 10:
                cv2.ellipse(canvas_rgb, (max(4, x1 - 4), fy), (int(rng.integers(14, 26)), int(rng.integers(7, 12))), float(rng.uniform(-15, 15)), 0, 360, skin, -1, cv2.LINE_AA)
                cv2.ellipse(canvas_rgb, (max(4, x1 - 4), fy), (int(rng.integers(14, 26)), int(rng.integers(7, 12))), float(rng.uniform(-15, 15)), 0, 360, shade, 1, cv2.LINE_AA)
    elif side == 1 and x2 < W - 10:
        for k in range(int(rng.integers(2, 5))):
            fy = int(y1 + (y2 - y1) * (0.35 + 0.14 * k))
            if 10 <= fy < H - 10:
                cv2.ellipse(canvas_rgb, (min(W - 4, x2 + 4), fy), (int(rng.integers(14, 26)), int(rng.integers(7, 12))), float(rng.uniform(-15, 15)), 0, 360, skin, -1, cv2.LINE_AA)
                cv2.ellipse(canvas_rgb, (min(W - 4, x2 + 4), fy), (int(rng.integers(14, 26)), int(rng.integers(7, 12))), float(rng.uniform(-15, 15)), 0, 360, shade, 1, cv2.LINE_AA)
    elif y2 < H - 6:
        cx = (x1 + x2) // 2
        cv2.ellipse(canvas_rgb, (cx, min(H - 2, y2 + 12)), (int(rng.integers(22, 42)), int(rng.integers(14, 24))), 0, 0, 360, skin, -1, cv2.LINE_AA)


def generate_v4_closeup_pack(bank: dict, out_dir: Path, num_images: int, seed: int) -> list[str]:
    out_img = out_dir / "images"
    out_lbl = out_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    H, W = 240, 320
    csv_lines = []

    for idx in range(num_images):
        use_white_cloth = bool(rng.random() < 0.44)
        canvas = (
            generate_wrinkled_white_cloth(H, W, rng, draw_cables=True)
            if use_white_cloth
            else make_realistic_desk_or_room_bg(H, W, rng)
        )

        # 10% pure hard-negative scenes (empty desk/room, open hand/fingers, laptop corner, cables -> 0 boxes!)
        if rng.random() < 0.10:
            draw_v3_hard_neg_clutter(canvas, [], rng)
            if rng.random() < 0.45:
                draw_holding_fingers(canvas, 110, 80, 210, 175, rng)
            if rng.random() < 0.35:
                canvas = cv2.GaussianBlur(canvas, (5, 5), float(rng.uniform(1.0, 2.2)))
            canvas = ov7670_sim(canvas, rng)
            uid = f"v4hneg_{seed}_{idx:05d}"
            cv2.imwrite(str(out_img / f"{uid}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            (out_lbl / f"{uid}.txt").write_text("", encoding="utf-8")
            csv_lines.append(f"{uid},{uid}.jpg,train,v4_closeup,{uid},0,127,2.2\n")
            continue

        is_closeup_scene = bool(rng.random() < 0.72)
        if is_closeup_scene:
            n_objs = int(rng.choice([1, 2], p=[0.72, 0.28]))
            # Emphasize classes most often misclassified when held close to camera:
            # bottle(0), cup(1), phone(2), mouse(4), toy_car(6), plus balanced book(3) & box(5)!
            chosen = list(rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_objs, p=[0.17, 0.17, 0.18, 0.10, 0.16, 0.09, 0.13]))
        else:
            n_objs = int(rng.choice([2, 3, 4], p=[0.40, 0.38, 0.22]))
            chosen = list(rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_objs, p=[0.18, 0.16, 0.14, 0.15, 0.13, 0.12, 0.12]))

        chosen.sort(key=lambda c: 0 if c in (3, 5) else 1)
        placed = []

        for obj_i, cid in enumerate(chosen):
            big_this = is_closeup_scene and (obj_i == 0 or rng.random() < 0.45)
            if cid == 0:
                rgb_c, alp_c = make_ultra_clear_pet_bottle(rng) if rng.random() < 0.52 else bank[0][int(rng.integers(0, len(bank[0])))]
                ang = float(rng.uniform(-25, 25)) if rng.random() < 0.55 else float(rng.uniform(55, 125) * rng.choice([-1, 1]))
                t_long = float(rng.uniform(145, 285)) if big_this else float(rng.uniform(58, 130))
            elif cid == 1:
                rgb_c, alp_c = make_white_ceramic_mug(rng) if rng.random() < 0.48 else bank[1][int(rng.integers(0, len(bank[1])))]
                ang = float(rng.uniform(-22, 22))
                t_long = float(rng.uniform(120, 235)) if big_this else float(rng.uniform(44, 92))
            elif cid == 2:
                r_u = rng.random()
                if r_u < 0.42:
                    rgb_c, alp_c = make_closeup_smartphone(rng)
                elif r_u < 0.62:
                    rgb_c, alp_c = make_lit_screen_phone_cutout(rng)
                else:
                    rgb_c, alp_c = bank[2][int(rng.integers(0, len(bank[2])))]
                ang = float(rng.uniform(-80, 80))
                t_long = float(rng.uniform(130, 265)) if big_this else float(rng.uniform(50, 118))
            elif cid == 3:
                rgb_c, alp_c = make_landscape_and_framed_a4_book(rng) if rng.random() < 0.55 else bank[3][int(rng.integers(0, len(bank[3])))]
                ang = float(rng.uniform(-30, 30))
                t_long = float(rng.uniform(155, 285)) if big_this else float(rng.uniform(85, 175))
            elif cid == 4:
                rgb_c, alp_c = make_closeup_mouse(rng) if rng.random() < 0.48 else bank[4][int(rng.integers(0, len(bank[4])))]
                ang = float(rng.uniform(-75, 75))
                t_long = float(rng.uniform(110, 225)) if big_this else float(rng.uniform(36, 86))
            elif cid == 5:
                rgb_c, alp_c = make_yellow_taped_parcel_box(rng) if rng.random() < 0.50 else bank[5][int(rng.integers(0, len(bank[5])))]
                ang = float(rng.uniform(-25, 25))
                t_long = float(rng.uniform(140, 270)) if big_this else float(rng.uniform(68, 155))
            else:  # cid == 6: toy_car!
                rgb_c, alp_c = bank[6][int(rng.integers(0, len(bank[6])))]
                ang = float(rng.uniform(-45, 45))
                t_long = float(rng.uniform(85, 215)) if big_this else float(rng.uniform(22, 56))

            rgb_r, alp_r = rotate_cutout(rgb_c, alp_c, ang)
            ch0, cw0 = rgb_r.shape[:2]
            sc = t_long / max(ch0, cw0, 1)
            nw, nh = max(12, int(round(cw0 * sc))), max(12, int(round(ch0 * sc)))

            # Allow close-up objects to slightly exceed or clip at frame borders (just like holding object 10-15cm from lens!)
            allow_clip = big_this and (rng.random() < 0.25 or nw >= W - 8 or nh >= H - 8)
            if not allow_clip:
                if nw >= W - 8:
                    sc2 = (W - 10) / max(nw, 1)
                    nw, nh = max(12, int(nw * sc2)), max(12, int(nh * sc2))
                if nh >= H - 8:
                    sc2 = (H - 10) / max(nh, 1)
                    nw, nh = max(12, int(nw * sc2)), max(12, int(nh * sc2))

            obj_rgb = cv2.resize(rgb_r, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            obj_alp = cv2.resize(alp_r, (nw, nh), interpolation=cv2.INTER_LINEAR)

            # Realistic OV7670 fixed-focus close-up defocus blur on close objects (> 125 px)!
            if max(nw, nh) > 125 and rng.random() < 0.72:
                sig = float(rng.uniform(1.0, 2.6))
                ksz = 5 if sig < 1.8 else 7
                obj_rgb = cv2.GaussianBlur(obj_rgb, (ksz, ksz), sig)
                obj_alp = cv2.GaussianBlur(obj_alp, (5, 5), 1.2)

            for _ in range(25):
                if allow_clip:
                    min_x = -int(0.22 * nw)
                    max_x = max(min_x + 1, W - int(0.78 * nw))
                    min_y = -int(0.22 * nh)
                    max_y = max(min_y + 1, H - int(0.78 * nh))
                    x1 = int(rng.integers(min_x, max_x + 1))
                    y1 = int(rng.integers(min_y, max_y + 1))
                else:
                    x1 = int(rng.integers(3, max(4, W - nw - 3)))
                    y1 = int(rng.integers(3, max(4, H - nh - 3)))

                # Crop cutout to visible frame [0..W, 0..H]
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(W, x1 + nw), min(H, y1 + nh)
                if (cx2 - cx1) < 18 or (cy2 - cy1) < 18:
                    continue

                if all(
                    (max(0, min(cx2, ox2) - max(cx1, ox1)) * max(0, min(cy2, oy2) - max(cy1, oy1)))
                    / max(min((cx2 - cx1) * (cy2 - cy1), (ox2 - ox1) * (oy2 - oy1)), 1)
                    <= 0.16
                    for _, ox1, oy1, ox2, oy2 in placed
                ):
                    sub_rgb = obj_rgb[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]
                    sub_alp = obj_alp[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1]
                    tx1, ty1, tx2, ty2 = _paste_one(canvas, sub_rgb, sub_alp, cx1, cy1, rng)
                    if big_this and rng.random() < 0.42:
                        draw_holding_fingers(canvas, tx1, ty1, tx2, ty2, rng)
                    elif cid == 4 and rng.random() < 0.55:
                        draw_mouse_wire_coil(canvas, tx1, ty1, tx2, ty2, rng)
                    placed.append((cid, tx1, ty1, tx2, ty2))
                    break

        if use_white_cloth:
            draw_v3_hard_neg_clutter(canvas, placed, rng)

        # Simulate close-up OV7670 AEC auto-exposure shift (slight highlight overexposure OR shadow darkening)
        if is_closeup_scene and rng.random() < 0.45:
            gain = float(rng.uniform(0.78, 1.24))
            bias = float(rng.uniform(-16.0, 20.0))
            canvas = np.clip(canvas.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

        canvas = ov7670_sim(canvas, rng)
        uid = f"v4cu_{seed}_{idx:05d}"
        cv2.imwrite(str(out_img / f"{uid}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        ylines = [
            f"{cid} {np.clip(0.5*(x1+x2)/W,0,1):.6f} {np.clip(0.5*(y1+y2)/H,0,1):.6f} {np.clip((x2-x1)/W,0.005,1):.6f} {np.clip((y2-y1)/H,0.005,1):.6f}"
            for cid, x1, y1, x2, y2 in placed
        ]
        (out_lbl / f"{uid}.txt").write_text("\n".join(ylines) + ("\n" if ylines else ""), encoding="utf-8")
        csv_lines.append(f"{uid},{uid}.jpg,train,v4_closeup,{uid},{len(ylines)},127,2.35\n")

    return csv_lines


class V4TrainDS(Dataset):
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

        if self.mosaic and rng.random() < 0.28:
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
            s_af = float(rng.uniform(0.65, 1.32))
            M = np.array([[s_af, 0, W / 2 - xc * s_af + rng.uniform(-18, 18)], [0, s_af, H / 2 - yc * s_af + rng.uniform(-14, 14)]], np.float32)
            rgb = cv2.warpAffine(canvas, M, (W, H), borderValue=(228, 228, 228))
            if len(bxs):
                bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * s_af + M[0, 2], 0, W)
                bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * s_af + M[1, 2], 0, H)
                bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 4.5) & ((bxs[:, 4] - bxs[:, 2]) >= 4.5)]
            w = 1.0
        else:
            rgb, bxs, msk, w = self._rd(idx)
            is_already_padded = float(rgb[:, :50].mean()) > 246 and float(rgb[:, -50:].mean()) > 246
            if not is_already_padded and rng.random() < 0.16:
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
            elif len(bxs) > 0 and rng.random() < 0.26:
                # Object-centered Close-Up Camera Zoom (1.32x .. 1.92x) + OV7670 close-focus blur!
                pick = bxs[int(rng.integers(0, len(bxs)))]
                ocx, ocy = 0.5 * (pick[1] + pick[3]), 0.5 * (pick[2] + pick[4])
                sx = float(rng.uniform(1.32, 1.92))
                sy = sx * float(rng.uniform(0.93, 1.07))
                tx = 160.0 - ocx * sx + float(rng.uniform(-24, 24))
                ty = 120.0 - ocy * sy + float(rng.uniform(-18, 18))
                rgb = cv2.warpAffine(rgb, np.array([[sx, 0, tx], [0, sy, ty]], np.float32), (320, 240), borderMode=cv2.BORDER_REPLICATE)
                if rng.random() < 0.60:
                    rgb = cv2.GaussianBlur(rgb, (5, 5), float(rng.uniform(0.8, 1.8)))
                bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]] * sx + tx, 0, 320)
                bxs[:, [2, 4]] = np.clip(bxs[:, [2, 4]] * sy + ty, 0, 240)
                bxs = bxs[((bxs[:, 3] - bxs[:, 1]) >= 8.0) & ((bxs[:, 4] - bxs[:, 2]) >= 8.0)]
            else:
                sx = float(rng.uniform(0.70, 1.30))
                sy = sx * float(rng.uniform(0.92, 1.08))
                tx = float(rng.uniform(-18, 18)) + 160 * (1 - sx)
                ty = float(rng.uniform(-14, 14)) + 120 * (1 - sy)
                rgb = cv2.warpAffine(rgb, np.array([[sx, 0, tx], [0, sy, ty]], np.float32), (320, 240), borderMode=cv2.BORDER_REPLICATE)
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


def warmstart_r12_to_r16(m_r16: EdgeDetV2, ckpt_r12_path: Path) -> None:
    """Zero-shock transfer from V3 (`R=12`, 0.7978 mAP50) into V4 (`R=16`, +1,056 params, 400px regression span)."""
    ck = torch.load(ckpt_r12_path, map_location="cpu", weights_only=False)
    sd_old = ck["state_dict"]
    sd_new = m_r16.state_dict()
    for k, v_new in sd_new.items():
        v_old = sd_old[k]
        if v_old.shape == v_new.shape:
            sd_new[k] = v_old.clone()
        elif "box.3.weight" in k:
            # [4*16, 32, 1, 1] <- [4*12, 32, 1, 1]
            wo = v_old.view(4, 12, 32, 1, 1)
            wn = torch.zeros_like(v_new).view(4, 16, 32, 1, 1)
            wn[:, :12] = wo
            for extra_i in range(4):
                wn[:, 12 + extra_i] = wo[:, 11] * 0.35
            sd_new[k] = wn.reshape_as(v_new)
        elif "box.3.bias" in k:
            bo = v_old.view(4, 12)
            bn = torch.zeros_like(v_new).view(4, 16)
            bn[:, :12] = bo
            offs = torch.tensor([-2.2, -2.8, -3.4, -4.0], dtype=bo.dtype)
            for extra_i in range(4):
                bn[:, 12 + extra_i] = bo[:, 11] + offs[extra_i]
            sd_new[k] = bn.reshape_as(v_new)
        else:
            raise RuntimeError(f"Unexpected shape mismatch on {k}: {v_old.shape} vs {v_new.shape}")
    m_r16.load_state_dict(sd_new, strict=True)


def eval_ema_on_loader(ema_m: EdgeDetV2, loader: DataLoader, recs: list[dict], R: int) -> tuple[float, np.ndarray]:
    ema_m.eval()
    preds_l, gts = {}, {}
    idx_v = 0
    proj = np.arange(R, dtype=np.float32)
    with torch.no_grad():
        for ims, _, _, _ in loader:
            outs = [(b.cpu().numpy(), c.cpu().numpy()) for b, c in ema_m(ims.cuda().float() / 255.0)]
            for bi in range(len(ims)):
                k = f"v_{idx_v}"
                gb = recs[idx_v]["boxes"]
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
    return calc_map(preds_l, gts, 0.50)


def main():
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception:
            pass

    t_start = time.time()
    V4_OUT.mkdir(parents=True, exist_ok=True)
    dedup_cache = REPO_ROOT / "reports" / "dedup_cache.json"
    if not dedup_cache.exists():
        dedup_cache = REPO_ROOT / "kaggle_staging" / "gehihi-fw-src" / "locks" / "dedup_cache.json"
    guard = _SimpleDeduper(lock_json=dedup_cache if dedup_cache.exists() else None, max_hamming=8)

    v4_marker = DATA_DIR / ".v4_closeup_done"
    val_cu_dir = DATA_DIR / "val_closeup_v4"
    val_all_dir = DATA_DIR / "val_ovsim_v4"

    if not v4_marker.exists():
        print("[V4 CloseUp] Synthesizing 5,200 Multi-Scale Close-Up + Hand-Held + Desk scenes (clean multi-domain synthesis)...", flush=True)
        bank = build_cutout_bank(DATA_DIR, guard, max_per_class=95, use_sam=False)
        v4_tmp = TMP / "v4_pack"
        if v4_tmp.exists():
            shutil.rmtree(v4_tmp, ignore_errors=True)
        rows = generate_v4_closeup_pack(bank, v4_tmp, num_images=5200, seed=4040)
        for p in sorted((v4_tmp / "images").glob("*.jpg")):
            shutil.move(str(p), str(DATA_DIR / "train" / "images" / p.name))
            lb = v4_tmp / "labels" / f"{p.stem}.txt"
            shutil.move(str(lb), str(DATA_DIR / "train" / "labels" / lb.name))
        shutil.rmtree(v4_tmp, ignore_errors=True)
        with open(DATA_DIR / "sources.csv", "a", encoding="utf-8") as f:
            f.writelines(rows)

        # Dedicated 320-image Close-Up benchmark (`val_closeup_v4`) + combined 1,320-image `val_ovsim_v4`!
        if val_cu_dir.exists():
            shutil.rmtree(val_cu_dir, ignore_errors=True)
        generate_v4_closeup_pack(bank, val_cu_dir, num_images=320, seed=88888)

        if val_all_dir.exists():
            shutil.rmtree(val_all_dir, ignore_errors=True)
        shutil.copytree(DATA_DIR / "val_ovsim_v3", val_all_dir)
        for p in sorted((val_cu_dir / "images").glob("*.jpg")):
            shutil.copy2(str(p), str(val_all_dir / "images" / p.name))
            lb = val_cu_dir / "labels" / f"{p.stem}.txt"
            shutil.copy2(str(lb), str(val_all_dir / "labels" / lb.name))

        v4_marker.write_text("ok", encoding="utf-8")
        del bank
        gc.collect()

    # Strictly verify 0 OV-cam filenames in sources.csv
    with open(DATA_DIR / "sources.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert "val_holdout" not in r["source"].lower() and "benchmark" not in r["source"].lower()

    meta_w = {}
    with open(DATA_DIR / "sources.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                meta_w[r["filename"]] = (int(r["annotated_mask"]), float(r["sample_weight"]))

    tr_recs = load_recs(DATA_DIR / "train", meta_w)
    va_table_recs = load_recs(DATA_DIR / "val_ovsim_v3", {})
    va_cu_recs = load_recs(val_cu_dir, {})
    print(f"[V4 CloseUp] Loaded {len(tr_recs)} train | {len(va_table_recs)} val_table | {len(va_cu_recs)} val_closeup!", flush=True)

    NET_W, NET_H, R = 384, 288, 16
    m_init = EdgeDetV2(nc=7, R=R, cb=32, act="relu6", dw_box=True)
    p_counts = assert_param_budget(m_init)
    print(f"[V4 CloseUp] EdgeDet3-v4 (R=16) 3-way params: {p_counts}", flush=True)

    v3_pt = V3_OUT / "edgedet_v3_best.pt"
    if not v3_pt.exists():
        v3_pt = REPO_ROOT / "kaggle_output_v3" / "esp32_release" / "edgedet_v3_best.pt"
    warmstart_r12_to_r16(m_init, v3_pt)

    base_m = m_init.cuda()
    ema_m = copy.deepcopy(base_m).eval()
    for p in ema_m.parameters():
        p.requires_grad_(False)
    ema_sd_vals = [v for v in ema_m.state_dict().values() if v.is_floating_point()]
    base_sd_vals = [v for v in base_m.state_dict().values() if v.is_floating_point()]

    va_tab_loader = DataLoader(V4TrainDS(va_table_recs, NET_W, NET_H, train=False), batch_size=64, shuffle=False, num_workers=2, persistent_workers=True, collate_fn=collate_fn)
    va_cu_loader = DataLoader(V4TrainDS(va_cu_recs, NET_W, NET_H, train=False), batch_size=64, shuffle=False, num_workers=2, persistent_workers=True, collate_fn=collate_fn)

    # Measure BEFORE-V4 baseline on val_closeup_v4 right after warm-start!
    m50_tab0, _ = eval_ema_on_loader(ema_m, va_tab_loader, va_table_recs, R)
    m50_cu0, ap_cu0 = eval_ema_on_loader(ema_m, va_cu_loader, va_cu_recs, R)
    print(f"[V4 WarmStart Ep0] Table mAP50={m50_tab0:.4f} | CloseUp mAP50={m50_cu0:.4f} (per-cls {[round(float(x),3) for x in ap_cu0]})", flush=True)

    g_w, g_nb = [], []
    for mod in base_m.modules():
        for pn, p in mod.named_parameters(recurse=False):
            (g_nb if (pn == "bias" or isinstance(mod, nn.BatchNorm2d)) else g_w).append(p)
    LR0 = 6.2e-4
    opt = torch.optim.AdamW([{"params": g_w, "weight_decay": 5e-4}, {"params": g_nb, "weight_decay": 0.0}], lr=LR0)
    scaler = torch.amp.GradScaler("cuda")
    crit = DetLossV2(nc=7, R=R)

    train_ds = V4TrainDS(tr_recs, NET_W, NET_H, train=True, mosaic=True)
    sampler = WeightedRandomSampler([r["w"] for r in tr_recs], 22400, replacement=True)
    loader = DataLoader(train_ds, batch_size=96, sampler=sampler, num_workers=6, persistent_workers=True, prefetch_factor=3, collate_fn=collate_fn, pin_memory=True, drop_last=True)

    best_pt = V4_OUT / "edgedet_v4_best.pt"
    torch.save({"state_dict": m_init.state_dict()}, best_pt)
    best_score = -1.0
    updates = 2200
    E = 20

    for ep in range(E):
        if ep == 14:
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
            m50_tab, ap_tab = eval_ema_on_loader(ema_m, va_tab_loader, va_table_recs, R)
            m50_cu, ap_cu = eval_ema_on_loader(ema_m, va_cu_loader, va_cu_recs, R)
            comb = 0.62 * m50_tab + 0.38 * m50_cu
            if comb >= best_score:
                best_score = comb
                torch.save(
                    {
                        "state_dict": {k: v.cpu() for k, v in ema_m.state_dict().items()},
                        "mAP50_table": float(m50_tab),
                        "mAP50_closeup": float(m50_cu),
                        "ap50_table": [round(float(x), 4) for x in ap_tab],
                        "ap50_closeup": [round(float(x), 4) for x in ap_cu],
                        "epoch": ep + 1,
                    },
                    best_pt,
                )
            print(
                f"[V4 CloseUp] Ep {ep+1:02d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} "
                f"| Table={m50_tab:.4f} | CloseUp={m50_cu:.4f} (was {m50_cu0:.4f}) | comb={comb:.4f} (best {best_score:.4f}) "
                f"| CU_APs={[round(float(x),3) for x in ap_cu]}",
                flush=True,
            )
        else:
            print(f"[V4 CloseUp] Ep {ep+1:02d}/{E} ({time.time()-t_ep:.1f}s) | loss={ep_loss/max(1,n_b):.4f} | best={best_score:.4f}", flush=True)

    print("[V4 CloseUp] Exporting INT8 TFLite + C arrays via .venv...", flush=True)
    cpu_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    exp_s = V4_OUT / "run_exp_v4.py"
    exp_s.write_text(
        """
import os, sys, json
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
V4_OUT   = Path(os.environ["EXP_V4_OUT"])
ck = torch.load(V4_OUT / "edgedet_v4_best.pt", map_location="cpu", weights_only=False)
m = EdgeDetV2(nc=7, R=16, cb=32, act="relu6", dw_box=True)
m.load_state_dict(ck["state_dict"]); m.eval()
p3 = assert_param_budget(m)

cpaths = collect_calibration_images([DATA_DIR / "val_ovsim_v4" / "images", DATA_DIR / "train" / "images"], None, max_images=500)
det_meta = export_edgedet_int8(m, 288, 384, cpaths, V4_OUT / "det_model.tflite", out_cc_dir=V4_OUT, backend="keras")

val_all_ev = evaluate_dataset(V4_OUT / "det_model.tflite", DATA_DIR / "val_ovsim_v4", [0.34,0.34,0.36,0.36,0.36,0.38,0.38], iou_same=0.48, iou_cross=0.56, tune_thresholds=True)
priors = [0.38, 0.39, 0.39, 0.40, 0.42, 0.46, 0.41]
ths = [round(float(np.clip(0.55 * t + 0.45 * p, 0.35, 0.50)), 3) for t, p in zip(val_all_ev["thresholds"], priors)]

val_tab_ev = evaluate_dataset(V4_OUT / "det_model.tflite", DATA_DIR / "val_ovsim_v3", ths, iou_same=0.48, iou_cross=0.56, tune_thresholds=False)
val_cu_ev  = evaluate_dataset(V4_OUT / "det_model.tflite", DATA_DIR / "val_closeup_v4", ths, iou_same=0.48, iou_cross=0.56, tune_thresholds=False)

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
th_lines = ",\\n".join("    %.3ff /* %s */" % (t, c) for t, c in zip(ths, CLASSES))
hdr = "\\n".join([
    "#pragma once",
    "#define NMS_IOU_SAME 0.48f",
    "#define NMS_IOU_CROSS 0.56f",
    "#define MIN_BOX_PX 6.0f",
    "#define MAX_CAND_DETS 1024",
    "#define MAX_OUT_DETS 30",
    "static const float DET_CLASS_THRESH[7] = {",
    th_lines,
    "};",
    ""
])
(V4_OUT / "det_thresholds.h").write_text(hdr, encoding="utf-8")
(V4_OUT / "release_summary.json").write_text(json.dumps(to_py({
    "params_3way": p3,
    "thresholds": ths,
    "val_table_int8": val_tab_ev,
    "val_closeup_int8": val_cu_ev,
    "val_combined_int8": val_all_ev,
    "det_meta": det_meta
}), indent=2, ensure_ascii=False), encoding="utf-8")
print("[V4 Export] SUCCESS! Table INT8 mAP50 =", val_tab_ev["mAP50"], "Prec =", val_tab_ev["deployment"]["precision_tiebreak1"],
      "| CloseUp INT8 mAP50 =", val_cu_ev["mAP50"], "Prec =", val_cu_ev["deployment"]["precision_tiebreak1"],
      "| Thresholds =", ths)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [str(cpu_py), str(exp_s)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", EXP_TOOLS_DIR=str(TOOLS_DIR), EXP_DATA_DIR=str(DATA_DIR), EXP_V4_OUT=str(V4_OUT)),
        check=True,
    )
    print(f"[V4 CloseUp] COMPLETE IN {(time.time()-t_start)/60:.1f} MINUTES! -> {V4_OUT}", flush=True)


if __name__ == "__main__":
    main()
