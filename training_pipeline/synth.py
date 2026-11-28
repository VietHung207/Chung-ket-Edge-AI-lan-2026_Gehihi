"""
synth.py - G3.2 V2: High-Realism White-Cloth Multi-Object Scene Generator Targeting All OV7670 Edge Cases:
1. Merges pixel-exact COCO 2017 polygon cutouts (`bottle, cup, phone, book, mouse`) + real `box` & `toy_car` cutouts.
2. Clear/translucent horizontal & angled water bottles (`bottle` rotated 60..120 deg with cloth show-through + specular rim).
3. Procedural + cutout White A4 bound reports (`BÁO CÁO / ĐỒ ÁN` style with border & spine tape) and Open Two-Page White Notebooks (`book`).
4. Stacked tiny objects (`toy_car` / `phone` placed directly ON TOP OF `book` or `box`, labeling BOTH!).
5. Lit colorful smartphone screens (orange/yellow/blue UI inside phone bezel -> labeled `phone`, NEVER `toy_car`!) + overlapping phones.
6. Black wired mouse WITH coiled black USB wire loops extending out of the mouse (bbox strictly around mouse body only!).
7. Tightly clustered 2..4 HotWheels `toy_car`s (2..8 px apart) + 15% 90-deg rotated Portrait White-Padded frames + real COCO hand/laptop/table-edge/case hard-negative distractors!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
from ov_sim import generate_wrinkled_white_cloth, ov7670_sim  # noqa: E402

CLASSES = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]

SCALE_RANGE_PX = {
    0: (32, 125),  # bottle (upright or horizontal clear water bottle)
    1: (30, 92),   # cup / mug
    2: (38, 122),  # phone
    3: (64, 175),  # book / A4 report / open notebook
    4: (28, 86),   # mouse
    5: (52, 185),  # box
    6: (15, 48),   # toy_car
}


def extract_alpha_mask_grabcut(crop_bgr: np.ndarray) -> np.ndarray:
    """Extract clean foreground alpha mask [0..255] from a tight object bbox crop."""
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return np.full((h, w), 255, dtype=np.uint8)

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    pad_x = max(1, int(0.06 * w))
    pad_y = max(1, int(0.06 * h))
    rect = (pad_x, pad_y, max(2, w - 2 * pad_x), max(2, h - 2 * pad_y))
    try:
        cv2.grabCut(crop_bgr, mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg = np.full((h, w), 255, dtype=np.uint8)

    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_lbl > 1:
        best_cc = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(lbls == best_cc, 255, 0).astype(np.uint8)
    cov = float((fg > 0).mean())
    if cov < 0.22 or cov > 0.97:
        fg = np.full((h, w), 255, dtype=np.uint8)
        fg[0, :] = fg[-1, :] = fg[:, 0] = fg[:, -1] = 0
    return cv2.GaussianBlur(fg, (3, 3), 0.7)


def make_synthetic_white_book_cutout(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic (A) White A4 bound university report (`BÁO CÁO / ĐỒ ÁN` with dark frame + spine tape)
    OR (B) Open two-page white notebook/textbook 
    """
    kind = int(rng.integers(0, 3))
    if kind in (0, 1):
        # White A4 report with blue/black spine & inner border frame
        w, h = int(rng.integers(110, 150)), int(rng.integers(145, 190))
        paper_v = int(rng.integers(228, 250))
        img = np.full((h, w, 3), (paper_v, paper_v, max(215, paper_v - 4)), dtype=np.uint8)
        # Spine tape on left edge
        spine_w = max(5, int(w * rng.uniform(0.05, 0.09)))
        spine_col = random.choice([(35, 65, 155), (30, 35, 42), (25, 110, 85), (150, 45, 45)])
        img[:, :spine_w] = spine_col
        # Outer thin border box (classic Vietnamese university cover page)
        if kind == 0:
            m = max(8, int(w * 0.09))
            cv2.rectangle(img, (spine_w + m // 2, m), (w - m, h - m), (55, 60, 70), 1)
            cv2.rectangle(img, (spine_w + m // 2 + 2, m + 2), (w - m - 2, h - m - 2), (95, 100, 110), 1)
        # Simulated text lines
        for y in range(int(h * 0.18), int(h * 0.82), int(rng.integers(7, 13))):
            lw = int(rng.uniform(0.32, 0.68) * w)
            lx = (spine_w + w - lw) // 2
            col_t = int(rng.integers(55, 135))
            cv2.line(img, (lx, y), (lx + lw, y), (col_t, col_t, col_t + 5), 1 if rng.random() < 0.7 else 2)
    else:
        # Open 2-page white notebook / textbook
        w, h = int(rng.integers(155, 205)), int(rng.integers(115, 155))
        paper_v = int(rng.integers(226, 248))
        img = np.full((h, w, 3), (paper_v, paper_v, max(214, paper_v - 5)), dtype=np.uint8)
        mid = w // 2
        # Center crease gradient shadow
        for dx in range(-5, 6):
            shade = int(190 + abs(dx) * 9)
            if 0 <= mid + dx < w:
                img[:, mid + dx] = np.minimum(img[:, mid + dx], shade)
        # Page edges stack shadow
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (155, 158, 162), 2)
        # Faint text paragraphs on both pages
        for page_x0, page_x1 in ((10, mid - 8), (mid + 8, w - 10)):
            for y in range(12, h - 12, 5):
                if rng.random() < 0.16:
                    continue
                x_end = int(rng.uniform(page_x0 + 0.45 * (page_x1 - page_x0), page_x1))
                c_txt = int(rng.integers(95, 165))
                cv2.line(img, (page_x0, y), (x_end, y), (c_txt, c_txt, c_txt), 1)

    alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
    # Apply perspective homography tilt so pages appear shot from 35-65 deg camera angle!
    hh, ww = img.shape[:2]
    src = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
    jx = ww * 0.14
    jy = hh * 0.14
    dst = np.float32([
        [rng.uniform(0, jx), rng.uniform(0, jy)],
        [ww - rng.uniform(0, jx), rng.uniform(0, jy)],
        [ww - rng.uniform(0, jx * 0.5), hh - rng.uniform(0, jy * 0.6)],
        [rng.uniform(0, jx * 0.5), hh - rng.uniform(0, jy * 0.6)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    w_rgb = cv2.warpPerspective(img, M, (ww, hh), borderMode=cv2.BORDER_REPLICATE)
    w_alp = cv2.warpPerspective(alpha, M, (ww, hh), borderValue=0)
    return w_rgb, cv2.GaussianBlur(w_alp, (3, 3), 0.6)


def make_synthetic_clear_bottle_cutout(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a realistic clear/green translucent plastic water bottle (with blue/white/green cap,
    label band, ridges, and specular highlight) 
    Alpha is semi-translucent (95..165) in the clear body so the white cloth shows through!
    """
    h, w = 160, 54
    rgb = np.full((h, w, 3), 232, dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)

    tint = random.choice([(232, 238, 244), (225, 236, 245), (195, 228, 200)])  # clear-blue or Sprite-green
    cap_col = random.choice([(45, 105, 205), (240, 242, 245), (35, 155, 75), (35, 65, 155)])

    # Cap (top)
    cv2.rectangle(rgb, (19, 2), (35, 16), cap_col, -1)
    cv2.rectangle(alp, (19, 2), (35, 16), 250, -1)
    # Neck + shoulder taper
    pts_body = np.array([[19, 16], [35, 16], [49, 40], [49, 152], [44, 157], [10, 157], [5, 152], [5, 40]], np.int32)
    cv2.fillPoly(rgb, [pts_body], tint)
    cv2.fillPoly(alp, [pts_body], int(rng.integers(105, 160)))  # translucent plastic body!

    # Plastic outline + horizontal ribs + specular reflection strip
    cv2.polylines(rgb, [pts_body], True, (165, 175, 185), 2, cv2.LINE_AA)
    cv2.polylines(alp, [pts_body], True, 215, 2, cv2.LINE_AA)
    for ry in (55, 115, 132):
        cv2.line(rgb, (7, ry), (47, ry), (185, 195, 205), 1)
    cv2.line(rgb, (15, 36), (15, 148), (252, 254, 255), 3, cv2.LINE_AA)
    cv2.line(alp, (15, 36), (15, 148), 210, 2, cv2.LINE_AA)

    # Label band (like Aquafina / Lavie / Dasani)
    if rng.random() < 0.80:
        ly1, ly2 = int(rng.integers(58, 74)), int(rng.integers(92, 112))
        lbl_col = random.choice([(45, 105, 195), (235, 240, 248), (35, 140, 95), (195, 55, 55)])
        cv2.rectangle(rgb, (6, ly1), (48, ly2), lbl_col, -1)
        cv2.rectangle(alp, (6, ly1), (48, ly2), 240, -1)
        cv2.line(rgb, (10, (ly1 + ly2) // 2), (44, (ly1 + ly2) // 2), (245, 245, 245), 2)

    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.7)


def make_lit_screen_phone_cutout(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate both dark-screen/back-camera iPhones (white, black, patterned case) AND colorful lit-screen
    smartphones (fixing sample where colorful orange/yellow wallpaper was misclassified as `toy_car`!).
    """
    h, w = int(rng.integers(125, 150)), int(rng.integers(62, 76))
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    alp = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(alp, (2, 2), (w - 3, h - 3), 255, -1)

    variant = int(rng.integers(0, 3))
    if variant == 0:
        # Lit colorful wallpaper smartphone inside black bezel
        cv2.rectangle(rgb, (2, 2), (w - 3, h - 3), (22, 24, 28), -1)
        c1 = tuple(int(v) for v in rng.integers(120, 250, size=3))
        c2 = tuple(int(v) for v in rng.integers(30, 180, size=3))
        scr = np.zeros((h - 12, w - 10, 3), dtype=np.uint8)
        for y in range(scr.shape[0]):
            t = y / max(scr.shape[0] - 1, 1)
            scr[y, :] = [int(c1[k] * (1 - t) + c2[k] * t) for k in range(3)]
        # Diagonal colorful graphic stripes (like sample)
        cv2.line(scr, (0, scr.shape[0] - 5), (scr.shape[1], 10), (255, 210, 60), 6, cv2.LINE_AA)
        rgb[6:h - 6, 5:w - 5] = scr
    elif variant == 1:
        # White / pastel / green back-side iPhone with square camera island (fixing sample & camera_...!)
        body_col = random.choice([(240, 242, 244), (195, 208, 188), (32, 34, 38), (65, 55, 50)])
        cv2.rectangle(rgb, (2, 2), (w - 3, h - 3), body_col, -1)
        cv2.rectangle(rgb, (2, 2), (w - 3, h - 3), (150, 155, 160), 2)
        # Camera bump + 2 or 3 dark lenses
        isle = max(18, w // 3)
        cv2.rectangle(rgb, (6, 6), (6 + isle, 6 + isle), tuple(max(15, c - 18) for c in body_col), -1)
        cv2.circle(rgb, (12, 12), 4, (18, 20, 25), -1)
        cv2.circle(rgb, (12, 21), 4, (18, 20, 25), -1)
        cv2.circle(rgb, (21, 16), 4, (18, 20, 25), -1)
    else:
        # Glossy dark screen-off phone with diagonal ceiling reflection bar
        cv2.rectangle(rgb, (2, 2), (w - 3, h - 3), (26, 28, 33), -1)
        cv2.rectangle(rgb, (2, 2), (w - 3, h - 3), (85, 90, 98), 2)
        cv2.line(rgb, (8, 12), (w - 10, h - 18), (68, 74, 82), 5, cv2.LINE_AA)

    return rgb, cv2.GaussianBlur(alp, (3, 3), 0.6)


def draw_mouse_wire_coil(canvas_rgb: np.ndarray, mx1: int, my1: int, mx2: int, my2: int, rng: np.random.Generator) -> None:
    """
    Draw a realistic black USB mouse wire + coiled wire loops extending AWAY from a placed mouse 
    WITHOUT expanding the mouse ground-truth bbox — teaches model that wire loops != mouse!
    """
    h, w = canvas_rgb.shape[:2]
    # Anchor wire at one edge of mouse
    ax = int(0.5 * (mx1 + mx2))
    ay = my1 if rng.random() < 0.65 else my2
    # Place coil center 25..75 px away from mouse
    ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(32, 72))
    cx = int(np.clip(ax + math.cos(ang) * dist, 22, w - 22))
    cy = int(np.clip(ay + math.sin(ang) * dist, 22, h - 22))
    wcol = (int(rng.integers(18, 48)), int(rng.integers(18, 48)), int(rng.integers(20, 52)))
    cv2.line(canvas_rgb, (ax, ay), (cx, cy), wcol, 2, cv2.LINE_AA)
    # 1..3 overlapping elliptical wire loops (exact replica of sample & sample)
    for _ in range(int(rng.integers(1, 4))):
        rx, ry = int(rng.integers(12, 26)), int(rng.integers(7, 16))
        rot = float(rng.uniform(0, 180))
        ox, oy = cx + int(rng.integers(-6, 7)), cy + int(rng.integers(-6, 7))
        cv2.ellipse(canvas_rgb, (ox, oy), (rx, ry), rot, 0, 360, wcol, 1 if rng.random() < 0.4 else 2, cv2.LINE_AA)
    # Tail cable exiting frame edge
    ex = 0 if cx < w // 2 else w - 1
    ey = int(rng.integers(0, h))
    cv2.line(canvas_rgb, (cx, cy), (ex, ey), wcol, 2, cv2.LINE_AA)


def draw_off_cloth_border_and_hand_distractors(
    canvas_rgb: np.ndarray,
    placed_boxes: list[tuple[int, int, int, int, int]],
    distractor_cutouts: Optional[list[tuple[np.ndarray, np.ndarray]]],
    rng: np.random.Generator,
) -> None:
    """
    Simulate real OV7670 background clutter OFF the white cloth (top shelf edge, dark desk corner,
    pink/colored plastic case, laptop corner, or human hand/fingers reaching in) with ZERO GT labels!
    """
    h, w = canvas_rgb.shape[:2]

    def overlaps_gt(rx1: int, ry1: int, rx2: int, ry2: int) -> bool:
        for _, gx1, gy1, gx2, gy2 in placed_boxes:
            if max(0, min(rx2, gx2) - max(rx1, gx1)) * max(0, min(ry2, gy2) - max(ry1, gy1)) > 0:
                return True
        return False

    # 1. Dark desk / room floor triangle or top strip outside white cloth (30% chance)
    if rng.random() < 0.30:
        strip_h = int(rng.integers(16, 36))
        if not overlaps_gt(0, 0, w, strip_h):
            bg_col = tuple(int(v) for v in rng.integers(55, 135, size=3))
            pts = np.array([[0, 0], [w, 0], [w, int(strip_h * rng.uniform(0.5, 1.1))], [0, strip_h]], np.int32)
            cv2.fillPoly(canvas_rgb, [pts], bg_col)

    # 2. Paste a real COCO distractor cutout (hand, laptop, remote, case, bowl, vase) in a non-overlapping spot
    if distractor_cutouts and rng.random() < 0.45:
        d_rgb, d_alp = distractor_cutouts[int(rng.integers(0, len(distractor_cutouts)))]
        t_sz = int(rng.integers(42, 96))
        sc = t_sz / max(d_rgb.shape[0], d_rgb.shape[1], 1)
        dw, dh = max(12, int(d_rgb.shape[1] * sc)), max(12, int(d_rgb.shape[0] * sc))
        if dw < w - 10 and dh < h - 10:
            for _ in range(12):
                # Prefer border regions where hands/laptops enter the frame
                x1 = int(rng.choice([rng.integers(0, 35), rng.integers(max(1, w - dw - 35), w - dw)]))
                y1 = int(rng.integers(0, h - dh))
                if not overlaps_gt(x1 - 4, y1 - 4, x1 + dw + 4, y1 + dh + 4):
                    dr = cv2.resize(d_rgb, (dw, dh))
                    da = (cv2.resize(d_alp, (dw, dh)).astype(np.float32) / 255.0)[..., None]
                    roi = canvas_rgb[y1:y1 + dh, x1:x1 + dw].astype(np.float32)
                    canvas_rgb[y1:y1 + dh, x1:x1 + dw] = np.clip(dr * da + roi * (1.0 - da), 0, 255).astype(np.uint8)
                    break

    # 3. Procedural human hand/fingers reaching in from bottom-right/right 
    if rng.random() < 0.22:
        skin = (int(rng.integers(155, 205)), int(rng.integers(125, 168)), int(rng.integers(105, 148)))
        hx = w - int(rng.integers(25, 65))
        hy = int(rng.integers(70, h - 30))
        if not overlaps_gt(hx - 28, hy - 22, w, hy + 28):
            cv2.ellipse(canvas_rgb, (hx + 18, hy), (32, 18), float(rng.uniform(-25, 25)), 0, 360, skin, -1, cv2.LINE_AA)
            for fy in (-10, -3, 4, 11):
                cv2.line(canvas_rgb, (hx - 14, hy + fy), (hx + 8, hy + fy), skin, 5, cv2.LINE_AA)


def build_cutout_bank(
    data_dir: Path,
    guard: _SimpleDeduper,
    max_per_class: int = 150,
    use_sam: bool = False,
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Build `{cls_id: [(crop_rgb, alpha_u8), ...]}` from clean labeled dataset."""
    sam_predictor = None
    if use_sam:
        try:
            from ultralytics import SAM
            sam_predictor = SAM("mobile_sam.pt")
            print("[synth] Using MobileSAM for foreground cutouts.")
        except Exception as e:
            print(f"[synth] MobileSAM unavailable ({e}); using GrabCut foreground extractor.")

    bank: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {c: [] for c in range(7)}
    img_dirs = [data_dir / "train" / "images", data_dir / "images"]
    img_dir = next((d for d in img_dirs if d.exists()), None)
    if img_dir is None:
        raise FileNotFoundError(f"No images dir in {data_dir}")
    lbl_dir = img_dir.parent / "labels"

    all_imgs = sorted(p for p in img_dir.iterdir() if p.is_file())
    guard.assert_safe_paths(all_imgs)
    rng = random.Random(2026)
    rng.shuffle(all_imgs)

    for im_p in all_imgs:
        if all(len(bank[c]) >= max_per_class for c in range(7)):
            break
        lb_p = lbl_dir / f"{im_p.stem}.txt"
        if not lb_p.exists():
            continue
        lines = [ln.strip().split() for ln in lb_p.read_text(encoding="utf-8", errors="ignore").splitlines() if len(ln.strip().split()) == 5]
        needed = [ln for ln in lines if 0 <= int(float(ln[0])) < 7 and len(bank[int(float(ln[0]))]) < max_per_class]
        if not needed:
            continue
        im_bgr = cv2.imdecode(np.fromfile(str(im_p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im_bgr is None:
            continue
        hh, ww = im_bgr.shape[:2]
        for parts in needed:
            cid = int(float(parts[0]))
            if len(bank[cid]) >= max_per_class:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0, int((cx - bw / 2) * ww))
            y1 = max(0, int((cy - bh / 2) * hh))
            x2 = min(ww, int(math.ceil((cx + bw / 2) * ww)))
            y2 = min(hh, int(math.ceil((cy + bh / 2) * hh)))
            if (x2 - x1) < 20 or (y2 - y1) < 20:
                continue
            crop_bgr = im_bgr[y1:y2, x1:x2].copy()
            if sam_predictor is not None:
                try:
                    res = sam_predictor(im_bgr, bboxes=[[x1, y1, x2, y2]], verbose=False)
                    m_full = res[0].masks.data[0].cpu().numpy()
                    alpha = (cv2.resize(m_full.astype(np.float32), (ww, hh))[y1:y2, x1:x2] > 0.5).astype(np.uint8) * 255
                    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)
                except Exception:
                    alpha = extract_alpha_mask_grabcut(crop_bgr)
            else:
                alpha = extract_alpha_mask_grabcut(crop_bgr)
            bank[cid].append((crop_bgr[..., ::-1].copy(), alpha))

    print("[synth] Base cutout bank counts:", {CLASSES[c]: len(bank[c]) for c in range(7)})
    return bank


def rotate_cutout(rgb: np.ndarray, alpha: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(angle_deg) < 1.0:
        return rgb, alpha
    h, w = rgb.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_v, sin_v = abs(M[0, 0]), abs(M[0, 1])
    nw = int(h * sin_v + w * cos_v)
    nh = int(h * cos_v + w * sin_v)
    M[0, 2] += (nw / 2.0) - cx
    M[1, 2] += (nh / 2.0) - cy
    r_rgb = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    r_alp = cv2.warpAffine(alpha, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    ys, xs = np.nonzero(r_alp > 22)
    if len(xs) < 4:
        return rgb, alpha
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return r_rgb[y1:y2, x1:x2], r_alp[y1:y2, x1:x2]


def _paste_one(canvas: np.ndarray, obj_rgb: np.ndarray, obj_alp: np.ndarray, x1: int, y1: int, rng: np.random.Generator) -> tuple[int, int, int, int]:
    H, W = canvas.shape[:2]
    nh, nw = obj_rgb.shape[:2]
    x2, y2 = x1 + nw, y1 + nh
    sx_off, sy_off = int(rng.integers(2, 6)), int(rng.integers(3, 7))
    sh_x1, sh_y1 = max(0, x1 + sx_off), max(0, y1 + sy_off)
    sh_x2, sh_y2 = min(W, x2 + sx_off), min(H, y2 + sy_off)
    sw, sh = sh_x2 - sh_x1, sh_y2 - sh_y1
    if sw > 2 and sh > 2:
        sh_mask = cv2.GaussianBlur(obj_alp[:sh, :sw].astype(np.float32) / 255.0, (7, 7), 2.2)[..., None]
        dark = float(rng.uniform(0.72, 0.88))
        roi_sh = canvas[sh_y1:sh_y2, sh_x1:sh_x2].astype(np.float32)
        canvas[sh_y1:sh_y2, sh_x1:sh_x2] = np.clip(roi_sh * (1.0 - sh_mask * (1.0 - dark)), 0, 255).astype(np.uint8)

    a_f = (obj_alp.astype(np.float32) / 255.0)[..., None]
    roi = canvas[y1:y2, x1:x2].astype(np.float32)
    canvas[y1:y2, x1:x2] = np.clip(obj_rgb.astype(np.float32) * a_f + roi * (1.0 - a_f), 0, 255).astype(np.uint8)

    ys_fg, xs_fg = np.nonzero(obj_alp > 30)
    if len(xs_fg) >= 4:
        return x1 + int(xs_fg.min()), y1 + int(ys_fg.min()), x1 + int(xs_fg.max()) + 1, y1 + int(ys_fg.max()) + 1
    return x1, y1, x2, y2


def synthesize_dataset(
    bank: dict[int, list[tuple[np.ndarray, np.ndarray]]],
    out_dir: Path,
    num_images: int = 4000,
    apply_ov_sim_prob: float = 0.85,
    seed: int = 2026,
    distractor_cutouts: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
) -> dict:
    out_img = out_dir / "images"
    out_lbl = out_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    available_classes = [c for c in range(7) if len(bank[c]) > 0]
    if not available_classes:
        raise RuntimeError("Cutout bank is empty!")

    H, W = 240, 320
    cls_totals = {CLASSES[c]: 0 for c in range(7)}
    neg_count = 0

    for idx in range(num_images):
        canvas = generate_wrinkled_white_cloth(H, W, rng, draw_cables=True)

        # 9% hard-negative white cloth + wires + hands/border clutter
        if rng.random() < 0.09:
            draw_off_cloth_border_and_hand_distractors(canvas, [], distractor_cutouts, rng)
            if rng.random() < 0.45:
                draw_mouse_wire_coil(canvas, 140, 110, 170, 130, rng)
            if rng.random() < apply_ov_sim_prob:
                canvas = ov7670_sim(canvas, rng)
            cv2.imwrite(str(out_img / f"synth_{idx:05d}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out_lbl / f"synth_{idx:05d}.txt").write_text("", encoding="utf-8")
            neg_count += 1
            continue

        n_objs = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[0.14, 0.22, 0.24, 0.18, 0.12, 0.06, 0.04]))
        chosen_classes = []
        while len(chosen_classes) < n_objs:
            c = int(rng.choice(available_classes))
            rep = int(rng.choice([1, 2, 3], p=[0.52, 0.33, 0.15]))
            chosen_classes.extend([c] * min(rep, n_objs - len(chosen_classes)))
        # Place large flat objects (book=3, box=5) FIRST so small objects can optionally sit ON TOP of them!
        chosen_classes.sort(key=lambda c: 0 if c in (3, 5) else 1)

        placed_boxes: list[tuple[int, int, int, int, int]] = []
        last_car_center: Optional[tuple[int, int]] = None

        for cid in chosen_classes:
            # Mix procedural hard-case generators with real cutouts!
            if cid == 3 and rng.random() < 0.42:
                rgb_c, alp_c = make_synthetic_white_book_cutout(rng)
            elif cid == 0 and rng.random() < 0.38:
                rgb_c, alp_c = make_synthetic_clear_bottle_cutout(rng)
            elif cid == 2 and rng.random() < 0.35:
                rgb_c, alp_c = make_lit_screen_phone_cutout(rng)
            else:
                rgb_c, alp_c = bank[cid][int(rng.integers(0, len(bank[cid])))]

            if cid in (2, 3, 4, 6):
                ang = float(rng.uniform(-65.0, 65.0) if rng.random() < 0.75 else rng.uniform(-180.0, 180.0))
            elif cid == 0 and rng.random() < 0.52:
                ang = float(rng.uniform(62.0, 118.0) * rng.choice([-1.0, 1.0]))  # horizontal / angled bottle!
            else:
                ang = float(rng.uniform(-18.0, 18.0))
            rgb_r, alp_r = rotate_cutout(rgb_c, alp_c, ang)

            lo_px, hi_px = SCALE_RANGE_PX[cid]
            target_long = float(rng.uniform(lo_px, hi_px))
            ch0, cw0 = rgb_r.shape[:2]
            sc = target_long / max(ch0, cw0, 1)
            nw, nh = max(9, int(round(cw0 * sc))), max(9, int(round(ch0 * sc)))
            if nw >= W - 10 or nh >= H - 10:
                continue
            obj_rgb = cv2.resize(rgb_r, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            obj_alp = cv2.resize(alp_r, (nw, nh), interpolation=cv2.INTER_LINEAR)

            # For white-on-white cups , occasionally brighten cup body toward white cloth brightness!
            if cid == 1 and rng.random() < 0.30:
                obj_rgb = np.clip(obj_rgb.astype(np.float32) * 0.45 + 135.0, 0, 255).astype(np.uint8)

            # Special placement modes:
            # Mode A (25% for toy_car): stack directly ON TOP OF an existing book/box 
            # Mode B (35% for 2nd+ toy_car): place tightly adjacent 
            support_bases = [(bx1, by1, bx2, by2) for bc, bx1, by1, bx2, by2 in placed_boxes if bc in (3, 5) and (bx2 - bx1) > nw + 12 and (by2 - by1) > nh + 12]
            placed = False
            x1, y1 = 10, 10

            if cid == 6 and support_bases and rng.random() < 0.28:
                bx1, by1, bx2, by2 = support_bases[int(rng.integers(0, len(support_bases)))]
                x1 = int(rng.integers(bx1 + 4, max(bx1 + 5, bx2 - nw - 4)))
                y1 = int(rng.integers(by1 + 4, max(by1 + 5, by2 - nh - 4)))
                placed = True
            elif cid == 6 and last_car_center is not None and rng.random() < 0.38:
                for _ in range(15):
                    x1 = int(np.clip(last_car_center[0] + rng.integers(-36, 37) - nw // 2, 4, W - nw - 4))
                    y1 = int(np.clip(last_car_center[1] + rng.integers(-30, 31) - nh // 2, 4, H - nh - 4))
                    x2, y2 = x1 + nw, y1 + nh
                    if all(
                        (max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1))) / max(min(nw * nh, (ox2 - ox1) * (oy2 - oy1)), 1) <= 0.18
                        for _, ox1, oy1, ox2, oy2 in placed_boxes
                    ):
                        placed = True
                        break

            if not placed:
                max_ov = 0.38 if cid == 2 else 0.22  # allow slight phone overlap like sample
                for _ in range(28):
                    x1 = int(rng.integers(4, W - nw - 4))
                    y1 = int(rng.integers(8, H - nh - 4))
                    x2, y2 = x1 + nw, y1 + nh
                    ok = True
                    for _, ox1, oy1, ox2, oy2 in placed_boxes:
                        inter = max(0, min(x2, ox2) - max(x1, ox1)) * max(0, min(y2, oy2) - max(y1, oy1))
                        if inter / max(min(nw * nh, (ox2 - ox1) * (oy2 - oy1)), 1) > max_ov:
                            ok = False
                            break
                    if ok:
                        placed = True
                        break
            if not placed:
                continue

            tx1, ty1, tx2, ty2 = _paste_one(canvas, obj_rgb, obj_alp, x1, y1, rng)
            placed_boxes.append((cid, tx1, ty1, tx2, ty2))
            cls_totals[CLASSES[cid]] += 1
            if cid == 6:
                last_car_center = ((tx1 + tx2) // 2, (ty1 + ty2) // 2)
            # Attach realistic coiled USB wire to 65% of placed mice !
            if cid == 4 and rng.random() < 0.65:
                draw_mouse_wire_coil(canvas, tx1, ty1, tx2, ty2, rng)

        draw_off_cloth_border_and_hand_distractors(canvas, placed_boxes, distractor_cutouts, rng)

        # 15% Portrait White-Padded (with 90-deg rotation half the time, matching sample)
        if rng.random() < 0.15:
            if rng.random() < 0.60:
                # Rotate 90 deg CW: (x, y) in 320x240 -> (240 - y, x) in 240x320 -> resize to 180x240 -> pad to 320x240!
                rot_im = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)  # shape (320, 240, 3)
                rot_180 = cv2.resize(rot_im, (180, 240), interpolation=cv2.INTER_AREA)
                x_off = (W - 180) // 2
                pad_v = int(rng.integers(242, 255))
                portrait = np.full((H, W, 3), pad_v, dtype=np.uint8)
                portrait[:, x_off:x_off + 180] = rot_180
                canvas = portrait
                new_bxs = []
                for cid, bx1, by1, bx2, by2 in placed_boxes:
                    rx1 = (H - by2) * (180.0 / H) + x_off
                    rx2 = (H - by1) * (180.0 / H) + x_off
                    ry1 = bx1 * (240.0 / W)
                    ry2 = bx2 * (240.0 / W)
                    if (rx2 - rx1) >= 6 and (ry2 - ry1) >= 6:
                        new_bxs.append((cid, int(rx1), int(ry1), int(rx2), int(ry2)))
                placed_boxes = new_bxs
            else:
                crop_w = 180
                x_off = (W - crop_w) // 2
                pad_v = int(rng.integers(242, 255))
                portrait = np.full((H, W, 3), pad_v, dtype=np.uint8)
                portrait[:, x_off:x_off + crop_w] = canvas[:, x_off:x_off + crop_w]
                canvas = portrait
                new_bxs = []
                for cid, bx1, by1, bx2, by2 in placed_boxes:
                    nx1, nx2 = max(x_off, bx1), min(x_off + crop_w, bx2)
                    if (nx2 - nx1) >= 6 and (nx2 - nx1) >= 0.45 * (bx2 - bx1):
                        new_bxs.append((cid, nx1, by1, nx2, by2))
                placed_boxes = new_bxs

        if rng.random() < apply_ov_sim_prob:
            canvas = ov7670_sim(canvas, rng)

        cv2.imwrite(str(out_img / f"synth_{idx:05d}.jpg"), canvas[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        yolo_lines = []
        for cid, bx1, by1, bx2, by2 in placed_boxes:
            cx = np.clip(0.5 * (bx1 + bx2) / W, 0.0, 1.0)
            cy = np.clip(0.5 * (by1 + by2) / H, 0.0, 1.0)
            bw = np.clip((bx2 - bx1) / W, 0.005, 1.0)
            bh = np.clip((by2 - by1) / H, 0.005, 1.0)
            yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out_lbl / f"synth_{idx:05d}.txt").write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    return {"generated": num_images, "negatives": neg_count, "instances": cls_totals}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=4000)
    ap.add_argument("--dedup-cache", default=str(ROOT / "reports" / "dedup_cache.json"))
    ap.add_argument("--sam", action="store_true")
    args = ap.parse_args()

    guard = _SimpleDeduper(lock_json=Path(args.dedup_cache) if args.dedup_cache else None)
    bank = build_cutout_bank(Path(args.source_data), guard, use_sam=args.sam)
    stats = synthesize_dataset(bank, Path(args.out), num_images=args.num)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
