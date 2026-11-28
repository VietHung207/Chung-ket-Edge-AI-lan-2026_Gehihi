"""
edgedet_v2.py - G4: EdgeDet3-v2 Architecture, 3-Way Parameter Budget Verifier, Smart Qualifier Weight Transfer,
and Task-Aligned Detection Loss with Partial-Label Class Masking.

Default EdgeDet3-v2 Configuration (Appendix D, Option B):
- Activation: `nn.ReLU6(inplace=True)` -> fuses directly into TFLite Conv2D/DepthwiseConv2D (ZERO Logistic/Mul ops!).
- Box Head: `DWConv3x3 + PWConv1x1(x->32) -> Conv3x3(32->32) -> Conv1x1(32->4*R)` with fixed `cb=32`, `R=12`.
- Strides: `(8, 16)` (P3 & P4).
- Input: `384 x 288` (`320x240 * 1.2`, exact multiple of 32 -> 0 padding pixels!).
- Parameters:
    * `model.parameters()` : 181,726  (<= 195,000 HARD LIMIT)
    * `model.state_dict()` : 185,028  (<= 199,000 HARD LIMIT, includes BN running_mean/var/num_batches_tracked)
    * Fused TFLite weights : 180,102  (<= 199,000 HARD LIMIT)
- Regression range at P4: `11 * 16 / 1.2 = 146.7 px` per side (`~293 px` total box width in 320x240 frame!).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_act(act_name: str = "relu6") -> nn.Module:
    if act_name == "relu6":
        return nn.ReLU6(inplace=False)
    if act_name == "silu":
        return nn.SiLU(inplace=False)
    if act_name == "relu":
        return nn.ReLU(inplace=False)
    raise ValueError(f"Unsupported activation: {act_name}")


class Conv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1, st: int = 1, g: int = 1, act: str = "relu6"):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, st, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = make_act(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c: int, shortcut: bool = True, act: str = "relu6"):
        super().__init__()
        self.cv1 = Conv(c, c, 3, act=act)
        self.cv2 = Conv(c, c, 3, act=act)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f(nn.Module):
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, act: str = "relu6"):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1, 2 * self.c, 1, act=act)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, act=act)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut, act=act) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 5, act: str = "relu6"):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, act=act)
        self.cv2 = Conv(c_ * 4, c2, 1, act=act)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class HeadV2(nn.Module):
    """EdgeDet3-v2 decoupled head with DW-separable first box conv & fixed cb=32."""

    def __init__(self, x: int, nc: int = 7, R: int = 12, cb: int = 32, act: str = "relu6", dw_box: bool = True):
        super().__init__()
        cc = max(x, nc)
        if dw_box:
            self.box = nn.Sequential(
                Conv(x, x, 3, g=x, act=act),
                Conv(x, cb, 1, act=act),
                Conv(cb, cb, 3, act=act),
                nn.Conv2d(cb, 4 * R, 1),
            )
        else:
            cb_v1 = max(16, x // 4, 4 * R)
            self.box = nn.Sequential(
                Conv(x, cb_v1, 3, act=act),
                Conv(cb_v1, cb_v1, 3, act=act),
                nn.Conv2d(cb_v1, 4 * R, 1),
            )
        self.cls = nn.Sequential(
            Conv(x, x, 3, g=x, act=act),
            Conv(x, cc, 1, act=act),
            Conv(cc, cc, 3, g=cc, act=act),
            Conv(cc, cc, 1, act=act),
            nn.Conv2d(cc, nc, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.box(x), self.cls(x)


class EdgeDetV2(nn.Module):
    def __init__(
        self,
        ch: tuple[int, int, int, int, int] = (16, 32, 32, 40, 48),
        depth: tuple[int, int, int, int] = (1, 2, 2, 1),
        nc: int = 7,
        R: int = 12,
        cb: int = 32,
        act: str = "relu6",
        dw_box: bool = True,
    ):
        super().__init__()
        c1, c2, c3, c4, c5 = ch
        self.nc, self.R, self.strides = nc, R, (8, 16)
        self.act_name = act
        self.dw_box = dw_box
        self.stem = Conv(3, c1, 3, 2, act=act)
        self.s2 = nn.Sequential(Conv(c1, c2, 3, 2, act=act), C2f(c2, c2, depth[0], act=act))
        self.s3 = nn.Sequential(Conv(c2, c3, 3, 2, act=act), C2f(c3, c3, depth[1], act=act))
        self.s4 = nn.Sequential(Conv(c3, c4, 3, 2, act=act), C2f(c4, c4, depth[2], act=act))
        self.s5 = nn.Sequential(Conv(c4, c5, 3, 2, act=act), C2f(c5, c5, depth[3], act=act), SPPF(c5, c5, act=act))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.td4 = C2f(c5 + c4, c4, 1, False, act=act)
        self.td3 = C2f(c4 + c3, c3, 1, False, act=act)
        self.down3 = Conv(c3, c3, 3, 2, act=act)
        self.bu4 = C2f(c3 + c4, c4, 1, False, act=act)
        self.h3 = HeadV2(c3, nc, R, cb=cb, act=act, dw_box=dw_box)
        self.h4 = HeadV2(c4, nc, R, cb=cb, act=act, dw_box=dw_box)
        for h, st in ((self.h3, 8), (self.h4, 16)):
            nn.init.constant_(h.box[-1].bias, 1.0)
            nn.init.constant_(h.cls[-1].bias, math.log(5 / nc / (384 / st) ** 2))

    def forward(self, x: torch.Tensor):
        p3 = self.s3(self.s2(self.stem(x)))
        p4 = self.s4(p3)
        p5 = self.s5(p4)
        t4 = self.td4(torch.cat([self.up(p5), p4], 1))
        n3 = self.td3(torch.cat([self.up(t4), p3], 1))
        n4 = self.bu4(torch.cat([self.down3(n3), t4], 1))
        return [self.h3(n3), self.h4(n4)]


class FlatEdgeDetV2(nn.Module):
    """ONNX-export wrapper returning 4 flat tensors `(box_p3, cls_p3, box_p4, cls_p4)`."""

    def __init__(self, m: EdgeDetV2):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor):
        (b3, c3), (b4, c4) = self.m(x)
        return b3, c3, b4, c4


def count_model_params_3way(model: nn.Module) -> dict:
    """Count parameters by all 3 possible competition definitions (Section 5.2)."""
    n_param = sum(p.numel() for p in model.parameters())
    n_state_tensors = sum(t.numel() for t in model.state_dict().values())
    # Exclude scalar num_batches_tracked or include both
    n_state_float = sum(t.numel() for t in model.state_dict().values() if t.is_floating_point())
    # Analytical fused-BN TFLite weight+bias elements: each Conv+BN loses 2*C BN params & gains 1*C fused bias (-C)
    bn_channels = sum(m.num_features for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    n_fused = n_param - bn_channels
    return {
        "parameters": int(n_param),
        "state_dict_all": int(n_state_tensors),
        "state_dict_float": int(n_state_float),
        "fused_bn_weights_bias": int(n_fused),
    }


def assert_param_budget(model: nn.Module) -> dict:
    counts = count_model_params_3way(model)
    assert counts["parameters"] <= 195_000, f"parameters {counts['parameters']} > 195,000!"
    assert counts["state_dict_all"] <= 199_000, f"state_dict {counts['state_dict_all']} > 199,000!"
    assert counts["fused_bn_weights_bias"] <= 199_000, f"fused {counts['fused_bn_weights_bias']} > 199,000!"
    return counts


def transfer_from_qualifier(model: EdgeDetV2, ckpt_path: str | Path) -> dict:
    """
    Warm-start EdgeDetV2 from Qualifier EdgeDet3 checkpoint (`done_exp100_384x288.pt` or `edgedet3_best.pt`).
    Transfers 100% of Backbone + FPN-PAN + Cls-Head + matching Box-Head middle conv weights!
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ck.get("state_dict", ck.get("state", ck))
    dst_sd = model.state_dict()
    loaded, skipped = [], []

    # Remap box.1 (32->32 3x3) in v1 -> box.2 (32->32 3x3) in v2 if shapes match
    remap = {
        "h3.box.2.": "h3.box.1.",
        "h4.box.2.": "h4.box.1.",
    }
    for k, v in dst_sd.items():
        sk = k
        for new_p, old_p in remap.items():
            if k.startswith(new_p):
                sk = old_p + k[len(new_p):]
                break
        if sk in src_sd and src_sd[sk].shape == v.shape:
            dst_sd[k] = src_sd[sk].clone()
            loaded.append(k)
        elif k in src_sd and src_sd[k].shape == v.shape:
            dst_sd[k] = src_sd[k].clone()
            loaded.append(k)
        else:
            skipped.append(k)

    model.load_state_dict(dst_sd)
    return {"loaded_tensors": len(loaded), "skipped_tensors": len(skipped), "skipped_keys": skipped[:12]}


# ====== YOLOv8 Task-Aligned Loss with Partial-Label Class Masking ======

def make_anchors(shapes, strides, device, offset: float = 0.5):
    pts, sts = [], []
    for (h, w), s in zip(shapes, strides):
        sy = torch.arange(int(h), device=device, dtype=torch.float32) + offset
        sx = torch.arange(int(w), device=device, dtype=torch.float32) + offset
        yy, xx = torch.meshgrid(sy, sx, indexing="ij")
        pts.append(torch.stack((xx, yy), -1).view(-1, 2))
        sts.append(torch.full((int(h) * int(w), 1), float(s), device=device))
    return torch.cat(pts), torch.cat(sts)


def dist2bbox(distance: torch.Tensor, anchor_points: torch.Tensor) -> torch.Tensor:
    lt, rb = distance.chunk(2, -1)
    return torch.cat((anchor_points - lt, anchor_points + rb), -1)


def bbox2dist(anchor_points: torch.Tensor, bbox: torch.Tensor, reg_max: int) -> torch.Tensor:
    x1y1, x2y2 = bbox.chunk(2, -1)
    return torch.cat((anchor_points - x1y1, x2y2 - anchor_points), -1).clamp_(0, reg_max - 0.01)


def bbox_ciou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    (b1x1, b1y1, b1x2, b1y2), (b2x1, b2y1, b2x2, b2y2) = box1.chunk(4, -1), box2.chunk(4, -1)
    w1, h1 = b1x2 - b1x1, (b1y2 - b1y1).clamp(eps)
    w2, h2 = b2x2 - b2x1, (b2y2 - b2y1).clamp(eps)
    inter = (b1x2.minimum(b2x2) - b1x1.maximum(b2x1)).clamp(0) * (b1y2.minimum(b2y2) - b1y1.maximum(b2y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = b1x2.maximum(b2x2) - b1x1.minimum(b2x1)
    ch = b1y2.maximum(b2y2) - b1y1.minimum(b2y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2x1 + b2x2 - b1x1 - b1x2).pow(2) + (b2y1 + b2y2 - b1y1 - b1y2).pow(2)) / 4
    v = (4 / math.pi ** 2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)


def dfl_loss(pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    tl = target.long()
    tr = tl + 1
    wl = tr.float() - target
    wr = 1.0 - wl
    return (
        F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
        + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
    ).mean(-1, keepdim=True)


class TaskAlignedAssigner(nn.Module):
    def __init__(self, topk: int = 10, num_classes: int = 7, alpha: float = 0.5, beta: float = 6.0, eps: float = 1e-9):
        super().__init__()
        self.topk, self.num_classes, self.alpha, self.beta, self.eps = topk, num_classes, alpha, beta, eps

    @torch.no_grad()
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        bs, n_max = pd_scores.shape[0], gt_bboxes.shape[1]
        if n_max == 0:
            return (
                torch.full_like(pd_scores[..., 0], self.num_classes),
                torch.zeros_like(pd_bboxes),
                torch.zeros_like(pd_scores),
                torch.zeros_like(pd_scores[..., 0]).bool(),
                torch.zeros_like(pd_scores[..., 0]),
            )
        na = pd_bboxes.shape[-2]
        dev = pd_scores.device
        lt, rb = gt_bboxes.reshape(-1, 1, 4).chunk(2, 2)
        mask_in_gts = torch.cat((anc_points[None] - lt, rb - anc_points[None]), dim=2).view(bs, n_max, na, -1).amin(3).gt_(self.eps)

        valid = (mask_in_gts * mask_gt).bool()
        overlaps = torch.zeros([bs, n_max, na], dtype=pd_bboxes.dtype, device=dev)
        bbox_scores = torch.zeros([bs, n_max, na], dtype=pd_scores.dtype, device=dev)
        ind0 = torch.arange(end=bs, device=dev).view(-1, 1).expand(-1, n_max)
        ind1 = gt_labels.squeeze(-1).long().clamp_(0, self.num_classes - 1)
        bbox_scores[valid] = pd_scores[ind0, :, ind1][valid]
        pd_b = pd_bboxes.unsqueeze(1).expand(-1, n_max, -1, -1)[valid]
        gt_b = gt_bboxes.unsqueeze(2).expand(-1, -1, na, -1)[valid]
        overlaps[valid] = bbox_ciou(gt_b, pd_b).squeeze(-1).clamp_(0)
        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)

        topk_metrics, topk_idxs = torch.topk(align_metric, self.topk, dim=-1, largest=True)
        topk_mask = mask_gt.expand(-1, -1, self.topk).bool()
        topk_idxs.masked_fill_(~topk_mask, 0)
        count = torch.zeros(align_metric.shape, dtype=torch.int8, device=dev)
        ones = torch.ones_like(topk_idxs[:, :, :1], dtype=torch.int8)
        for k in range(self.topk):
            count.scatter_add_(-1, topk_idxs[:, :, k:k + 1], ones)
        count.masked_fill_(count > 1, 0)
        mask_pos = count.to(align_metric.dtype) * mask_in_gts * mask_gt

        fg_mask = mask_pos.sum(-2)
        if fg_mask.max() > 1:
            mask_multi = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max, -1)
            max_ov_idx = overlaps.argmax(1)
            is_max = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=dev)
            is_max.scatter_(1, max_ov_idx.unsqueeze(1), 1)
            mask_pos = torch.where(mask_multi, is_max, mask_pos).float()
            fg_mask = mask_pos.sum(-2)
        target_gt_idx = mask_pos.argmax(-2)

        batch_ind = torch.arange(end=bs, dtype=torch.int64, device=dev)[..., None]
        flat_idx = target_gt_idx + batch_ind * n_max
        target_labels = gt_labels.long().flatten()[flat_idx].clamp_(0)
        target_bboxes = gt_bboxes.reshape(-1, 4)[flat_idx]
        target_scores = torch.zeros((bs, na, self.num_classes), dtype=torch.float32, device=dev)
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1.0)
        target_scores = torch.where(fg_mask.unsqueeze(-1) > 0, target_scores, torch.zeros_like(target_scores))

        align_metric *= mask_pos
        pos_align = align_metric.amax(dim=-1, keepdim=True)
        pos_ov = (overlaps * mask_pos).amax(dim=-1, keepdim=True)
        norm_align = (align_metric * pos_ov / (pos_align + self.eps)).amax(-2).unsqueeze(-1)
        target_scores = target_scores * norm_align
        return target_labels, target_bboxes, target_scores, fg_mask.bool(), target_gt_idx


class DetLossV2:
    """Supports both standard batches and partial-label `valid_cls_mask` (shape `[B, nc]` bool/float)."""

    def __init__(self, nc: int = 7, R: int = 12, strides: tuple[int, ...] = (8, 16), box_w: float = 7.5, cls_w: float = 0.5, dfl_w: float = 1.5):
        self.nc, self.R, self.strides = nc, R, strides
        self.box_w, self.cls_w, self.dfl_w = box_w, cls_w, dfl_w
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.assigner = TaskAlignedAssigner(topk=10, num_classes=nc, alpha=0.5, beta=6.0)
        self.proj: Optional[torch.Tensor] = None

    def decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        b, a, c = pred_dist.shape
        if self.proj is None or self.proj.device != pred_dist.device:
            self.proj = torch.arange(self.R, dtype=torch.float32, device=pred_dist.device)
        return dist2bbox(pred_dist.reshape(b, a, 4, c // 4).softmax(3).matmul(self.proj), anchor_points)

    def __call__(self, outs, targets: torch.Tensor, valid_cls_mask: Optional[torch.Tensor] = None, sample_weights: Optional[torch.Tensor] = None):
        box = torch.cat([b.float().flatten(2) for b, _ in outs], 2).permute(0, 2, 1).contiguous()
        cls = torch.cat([c.float().flatten(2) for _, c in outs], 2).permute(0, 2, 1).contiguous()
        dev, B = box.device, box.shape[0]
        anchor_points, stride_tensor = make_anchors([b.shape[2:] for b, _ in outs], self.strides, dev)

        if targets.shape[0]:
            bi = targets[:, 0].long()
            counts = torch.bincount(bi, minlength=B)
            M = int(counts.max())
            order = torch.argsort(bi, stable=True)
            bi_s = bi[order]
            pos = torch.arange(len(bi_s), device=dev) - (torch.cumsum(counts, 0) - counts)[bi_s]
            gt = torch.zeros(B, M, 5, device=dev)
            gt[bi_s, pos] = targets[order, 1:].float()
        else:
            gt = torch.zeros(B, 0, 5, device=dev)

        gt_labels, gt_bboxes = gt.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.decode(anchor_points, box)
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            cls.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        tss = max(float(target_scores.sum()), 1.0)
        bce_raw = self.bce(cls, target_scores.to(cls.dtype))  # (B, A, nc)

        if valid_cls_mask is not None:
            # Partial-label masking: on negative anchors, only penalize classes included in valid_cls_mask!
            # Positive anchors always supervise all classes.
            v_mask = valid_cls_mask.to(cls.dtype).unsqueeze(1)  # (B, 1, nc)
            pos_3d = fg_mask.unsqueeze(-1).to(cls.dtype)
            eff_mask = torch.clamp(v_mask + pos_3d, 0.0, 1.0)
            bce_raw = bce_raw * eff_mask

        if sample_weights is not None:
            sw = sample_weights.to(cls.dtype).view(B, 1, 1)
            bce_raw = bce_raw * sw

        loss_cls = bce_raw.sum() / tss
        loss_box = torch.zeros((), device=dev)
        loss_dfl = torch.zeros((), device=dev)
        if fg_mask.sum():
            tb = target_bboxes / stride_tensor
            weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
            if sample_weights is not None:
                sw_fg = sample_weights.to(cls.dtype).view(B, 1).expand_as(fg_mask)[fg_mask].unsqueeze(-1)
                weight = weight * sw_fg
            loss_box = ((1.0 - bbox_ciou(pred_bboxes[fg_mask], tb[fg_mask])) * weight).sum() / tss
            tltrb = bbox2dist(anchor_points, tb, self.R - 1)
            loss_dfl = (dfl_loss(box[fg_mask].view(-1, self.R), tltrb[fg_mask]) * weight).sum() / tss

        loss = self.box_w * loss_box + self.cls_w * loss_cls + self.dfl_w * loss_dfl
        return loss * B, torch.stack([loss_box, loss_cls, loss_dfl]).detach()


if __name__ == "__main__":
    import os
    m_v2 = EdgeDetV2(ch=(16, 32, 32, 40, 48), depth=(1, 2, 2, 1), nc=7, R=12, cb=32, act="relu6", dw_box=True)
    counts = assert_param_budget(m_v2)
    print("EdgeDet3-v2 (ReLU6, DW-box cb=32, R=12) parameter counts:")
    print(json.dumps(counts, indent=2))

    x = torch.randn(2, 3, 288, 384)
    outs = m_v2(x)
    print("Output shapes @ 384x288:", [tuple(t.shape) for pair in outs for t in pair])

    # Test qualifier weight transfer
    q_pt = Path(os.path.expanduser("~")) / "Downloads" / "EdgeAI2026_Gehihi_VongLoai" / "4_phu_luc" / "done_exp100_384x288.pt"
    if not q_pt.exists():
        q_pt = Path(os.path.expanduser("~")) / "Downloads" / "EdgeAI2026_Gehihi_VongLoai" / "2_mo_hinh" / "edgedet3_best.pt"
    if q_pt.exists():
        tr_info = transfer_from_qualifier(m_v2, q_pt)
        print("Qualifier warm-start transfer:", tr_info)

    # Test forward + loss with partial-label class masking after transfer
    outs = m_v2(x)
    crit = DetLossV2(nc=7, R=12, strides=(8, 16))
    tg = torch.tensor([[0.0, 2.0, 40.0, 50.0, 120.0, 160.0], [1.0, 6.0, 180.0, 100.0, 210.0, 125.0]])
    pmask = torch.tensor([[0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32)
    loss, parts = crit(outs, tg, valid_cls_mask=pmask)
    loss.backward()
    print(f"Loss backward OK: total={float(loss):.3f}, parts={parts.tolist()}")
