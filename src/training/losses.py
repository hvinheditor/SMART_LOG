"""Loss functions for YOLOv8 Detection (CIoU, BCE, DFL) and CRNN OCR (CTC)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def ciou_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Compute Complete IoU loss between boxes in [x1, y1, x2, y2] format.
    Returns per-box loss tensor of shape (N,). Exact match gives 0.0.
    """
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(-1)

    pw = (px2 - px1).clamp(min=0.0)
    ph = (py2 - py1).clamp(min=0.0)
    tw = (tx2 - tx1).clamp(min=0.0)
    th = (ty2 - ty1).clamp(min=0.0)

    inter_w = (torch.minimum(px2, tx2) - torch.maximum(px1, tx1)).clamp(min=0.0)
    inter_h = (torch.minimum(py2, ty2) - torch.maximum(py1, ty1)).clamp(min=0.0)
    inter = inter_w * inter_h

    area_p = pw * ph
    area_t = tw * th
    union = (area_p + area_t - inter).clamp(min=eps)
    iou = inter / union

    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    rho2 = (pcx - tcx) ** 2 + (pcy - tcy) ** 2

    cw = (torch.maximum(px2, tx2) - torch.minimum(px1, tx1)).clamp(min=eps)
    ch = (torch.maximum(py2, ty2) - torch.minimum(py1, ty1)).clamp(min=eps)
    c2 = cw ** 2 + ch ** 2 + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / (th + eps)) - torch.atan(pw / (ph + eps))) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    loss = 1.0 - iou + (rho2 / c2) + alpha * v
    return loss.clamp(min=0.0)


def cls_bce_loss(pred_logits: torch.Tensor, target_scores: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with logits normalized by target_scores.sum().clamp(min=1.0)."""
    norm = target_scores.sum().clamp(min=1.0)
    return F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="sum") / norm


def distribution_focal_loss(
    pred_dist: torch.Tensor,
    target_dist: torch.Tensor,
    reg_max: int = 16,
) -> torch.Tensor:
    """Distribution Focal Loss interpolating adjacent integer bins y_l, y_r."""
    target = target_dist.clamp(min=0.0, max=float(reg_max - 1) - 1e-4)
    tl = target.long()
    tr = tl + 1
    wl = tr.float() - target
    wr = 1.0 - wl

    logits = pred_dist.reshape(-1, reg_max)
    loss_l = F.cross_entropy(logits, tl.reshape(-1), reduction="none") * wl.reshape(-1)
    loss_r = F.cross_entropy(logits, tr.reshape(-1), reduction="none") * wr.reshape(-1)
    return (loss_l + loss_r).mean()


class YOLODetectionLossComposite(nn.Module):
    """Composite YOLOv8 detection loss: box*CIoU + cls*BCE + dfl*DFL."""

    def __init__(
        self,
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
        reg_max: int = 16,
    ) -> None:
        super().__init__()
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.dfl_weight = dfl_weight
        self.reg_max = reg_max

    def forward(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
        pred_cls_logits: torch.Tensor,
        target_cls_scores: torch.Tensor,
        pred_dist: torch.Tensor,
        target_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_box = ciou_loss(pred_boxes, target_boxes).mean()
        l_cls = cls_bce_loss(pred_cls_logits, target_cls_scores)
        l_dfl = distribution_focal_loss(pred_dist, target_dist, reg_max=self.reg_max)
        total = self.box_weight * l_box + self.cls_weight * l_cls + self.dfl_weight * l_dfl
        return total, {"box_loss": l_box, "cls_loss": l_cls, "dfl_loss": l_dfl}


class CRNNCTCLoss(nn.Module):
    """CTC Loss wrapper for CRNN with log_softmax and input/target length checks."""

    def __init__(self, blank_idx: int = 0) -> None:
        super().__init__()
        self.blank_idx = blank_idx
        self.ctc = nn.CTCLoss(blank=blank_idx, reduction="mean", zero_infinity=True)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if torch.any(input_lengths < target_lengths):
            raise ValueError("CTC requires input_lengths >= target_lengths for all batch items.")
        log_probs = F.log_softmax(logits, dim=-1)
        loss = self.ctc(log_probs, targets, input_lengths, target_lengths)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite CTC loss encountered: {loss}")
        return loss
