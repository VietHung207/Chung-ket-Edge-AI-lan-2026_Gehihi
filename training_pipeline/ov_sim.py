"""
ov_sim.py - OV7670 Camera Domain Simulator & Procedural Wrinkled White Cloth Generator (G3.2, G4.5, Appendix C1).

STRICT RULE (Section 5.1):
- Parameters are fixed from physics / sensor specs & Appendix C1, derived from sensor optical specs.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np


def ov7670_sim(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply OV7670 sensor + lens + MJPEG domain simulation on a 320x240 RGB uint8 image
    BEFORE resizing to network resolution (Appendix C1).
    """
    x = img_rgb.astype(np.float32) / 255.0

    # 1. Blue-ish AWB shift (OV7670 indoor fluorescent/LED on white cloth: B - R > 0)
    if rng.random() < 0.90:
        gains = np.array(
            [rng.uniform(0.84, 1.00), rng.uniform(0.96, 1.05), rng.uniform(1.04, 1.22)],
            dtype=np.float32,
        )
        x = x * gains

    # 2. High AEC exposure (AEW=0xa0/AEB=0x90) + washed-out low contrast
    if rng.random() < 0.90:
        x = x * float(rng.uniform(1.05, 1.60))
        m = float(x.mean())
        x = (x - m) * float(rng.uniform(0.60, 0.95)) + m

    # 3. Low color saturation
    if rng.random() < 0.90:
        g = x.mean(axis=2, keepdims=True)
        x = g + (x - g) * float(rng.uniform(0.30, 0.80))

    # 4. Gamma variation
    if rng.random() < 0.50:
        x = np.clip(x, 0.0, 1.0) ** float(rng.uniform(0.75, 1.25))

    # 5. Lens vignetting
    if rng.random() < 0.55:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r2 = (((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2) / 2.0
        vig = (1.0 - float(rng.uniform(0.10, 0.45)) * r2)[..., None].astype(np.float32)
        x = x * vig

    out = (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)

    # 6. Fixed-focus OV7670 optical softness
    if rng.random() < 0.65:
        out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.45, 1.25)))

    # 7. CMOS read/shot noise
    if rng.random() < 0.60:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 5.0)), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 8. RGB565 quantization (5-6-5 bit truncation in camera framebuffer)
    if rng.random() < 0.75:
        out = out & np.array([0xF8, 0xFC, 0xF8], dtype=np.uint8)

    # 9. Browser / esp32-camera JPEG compression artifacts
    if rng.random() < 0.70:
        q = int(rng.uniform(55, 95))
        ok, enc = cv2.imencode(".jpg", out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec[..., ::-1]

    return out


def ov7670_sim_gpu(x_bchw):
    """
    Fast batched PyTorch GPU photometric OV7670 approximation for high-throughput training.
    `x_bchw`: float32 tensor in [0, 1], shape (B, 3, H, W), RGB order.
    """
    import torch

    B, _, H, W = x_bchw.shape
    dev = x_bchw.device

    # Blue cast
    r_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.85, 1.02)
    g_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.96, 1.05)
    b_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(1.03, 1.20)
    gains = torch.cat([r_g, g_g, b_g], dim=1)
    mask_wb = (torch.rand((B, 1, 1, 1), device=dev) < 0.85).float()
    x = x_bchw * (mask_wb * gains + (1.0 - mask_wb))

    # Over-exposure + reduced contrast
    exp_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(1.04, 1.52)
    con_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.62, 0.95)
    mask_ex = (torch.rand((B, 1, 1, 1), device=dev) < 0.85).float()
    x_ex = x * exp_g
    mean_ex = x_ex.mean(dim=(1, 2, 3), keepdim=True)
    x_ex = (x_ex - mean_ex) * con_g + mean_ex
    x = mask_ex * x_ex + (1.0 - mask_ex) * x

    # Desaturation
    sat_g = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.32, 0.82)
    gray = x.mean(dim=1, keepdim=True)
    x = gray + (x - gray) * sat_g

    # Sensor noise + clamp + RGB565 bit-depth step approximation
    noise_std = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.0, 0.018)
    x = (x + torch.randn_like(x) * noise_std).clamp_(0.0, 1.0)
    return x


def generate_wrinkled_white_cloth(
    h: int = 240,
    w: int = 320,
    rng: np.random.Generator | None = None,
    draw_cables: bool = True,
) -> np.ndarray:
    """
    Generate realistic procedural wrinkled white tablecloth background (RGB uint8 320x240)
    matching the competition setup ("đặt vật thể trên tấm vải trắng").
    """
    if rng is None:
        rng = np.random.default_rng()

    base_val = float(rng.uniform(208.0, 242.0))
    canvas = np.full((h, w), base_val, dtype=np.float32)

    # Multi-scale smooth noise (tablecloth texture + lighting unevenness)
    for gh, gw, amp in ((6, 8, 14.0), (14, 18, 8.0), (32, 42, 4.0)):
        small = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        canvas += up * float(rng.uniform(0.4, 1.0)) * amp

    # Cloth fold ridges (2..6 linear/slightly curved directional creases with light/shadow pair)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n_folds = int(rng.integers(2, 7))
    for _ in range(n_folds):
        theta = float(rng.uniform(0, np.pi))
        cx = float(rng.uniform(0.15 * w, 0.85 * w))
        cy = float(rng.uniform(0.15 * h, 0.85 * h))
        width = float(rng.uniform(5.0, 22.0))
        strength = float(rng.uniform(6.0, 18.0))
        bend = float(rng.uniform(-0.0015, 0.0015))
        along = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
        dist = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta) + bend * (along ** 2)
        # Derivative of Gaussian gives highlight on one side of crease + shadow on other side
        fold_profile = -(dist / width) * np.exp(-0.5 * (dist / width) ** 2)
        canvas += fold_profile * strength

    # Optional table edge / dark corner strip at top of oblique view (p=0.35)
    rgb = np.stack([canvas, canvas, canvas], axis=-1)
    # Slight warm/cool tint before OV-sim
    tint = np.array([rng.uniform(0.97, 1.01), rng.uniform(0.99, 1.01), rng.uniform(0.99, 1.04)], dtype=np.float32)
    rgb = np.clip(rgb * tint, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        edge_y = int(rng.integers(8, 38))
        slope = float(rng.uniform(-0.12, 0.12))
        table_col = np.array([rng.integers(55, 135), rng.integers(55, 130), rng.integers(55, 130)], dtype=np.uint8)
        for x_col in range(w):
            yb = int(edge_y + slope * (x_col - w / 2))
            if yb > 0:
                rgb[: min(h, yb), x_col] = table_col

    # Optional distracting mouse/charger cable across cloth (hard negative against mouse/phone!)
    if draw_cables and rng.random() < 0.35:
        n_cables = int(rng.integers(1, 3))
        for _ in range(n_cables):
            pts = np.array([
                [rng.integers(-20, w + 20), rng.integers(0, h)],
                [rng.integers(30, w - 30), rng.integers(20, h - 20)],
                [rng.integers(-20, w + 20), rng.integers(0, h)],
            ], dtype=np.float32)
            t = np.linspace(0, 1, 60)[:, None]
            curve = ((1 - t) ** 2) * pts[0] + 2 * (1 - t) * t * pts[1] + (t ** 2) * pts[2]
            curve_i = curve.astype(np.int32).reshape((-1, 1, 2))
            c_val = int(rng.choice([rng.integers(25, 65), rng.integers(170, 215)]))
            thick = int(rng.integers(1, 3))
            cv2.polylines(rgb, [curve_i], isClosed=False, color=(c_val, c_val, c_val), thickness=thick, lineType=cv2.LINE_AA)

    return rgb


def compute_domain_stats(imgs_rgb: list[np.ndarray]) -> dict:
    vs, ss, stds, laps, brs, whites = [], [], [], [], [], []
    for im in imgs_rgb:
        bgr = im[..., ::-1]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        vs.append(float(hsv[:, :, 2].mean()))
        ss.append(float(hsv[:, :, 1].mean()))
        stds.append(float(gray.std()))
        laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        brs.append(float(im[:, :, 2].astype(np.float32).mean() - im[:, :, 0].astype(np.float32).mean()))
        whites.append(float((gray > 220).mean() * 100.0))
    return {
        "V_mean": round(float(np.mean(vs)), 1),
        "S_mean": round(float(np.mean(ss)), 1),
        "gray_std": round(float(np.mean(stds)), 1),
        "laplacian_var": round(float(np.mean(laps)), 1),
        "B_minus_R": round(float(np.mean(brs)), 1),
        "white_pct_gt220": round(float(np.mean(whites)), 1),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    raw_train = root / "data train chung kết" / "train" / "images"
    rng = np.random.default_rng(2026)
    sample_files = sorted(raw_train.glob("*.jpg"))[:80]
    orig_imgs, sim_imgs = [], []
    for p in sample_files:
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.resize(bgr[..., ::-1], (320, 240), interpolation=cv2.INTER_AREA)
        orig_imgs.append(rgb)
        sim_imgs.append(ov7670_sim(rgb, rng))

    cloth_imgs = [ov7670_sim(generate_wrinkled_white_cloth(240, 320, rng), rng) for _ in range(40)]
    print("Clean web resized 320x240 stats :", compute_domain_stats(orig_imgs))
    print("After ov7670_sim stats          :", compute_domain_stats(sim_imgs))
    print("Procedural white cloth + OV-sim :", compute_domain_stats(cloth_imgs))

    # Save visual preview strip
    out_dir = root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    row1 = np.concatenate([im[..., ::-1] for im in orig_imgs[:4]], axis=1)
    row2 = np.concatenate([im[..., ::-1] for im in sim_imgs[:4]], axis=1)
    row3 = np.concatenate([im[..., ::-1] for im in cloth_imgs[:4]], axis=1)
    cv2.imwrite(str(out_dir / "ov_sim_preview.jpg"), np.concatenate([row1, row2, row3], axis=0))
    print(f"Saved preview -> {out_dir / 'ov_sim_preview.jpg'}")
