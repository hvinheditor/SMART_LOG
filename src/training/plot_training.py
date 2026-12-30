"""Plotting utilities for training curves and Pred-vs-GT visual comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def plot_yolo_curves(results_csv: str | Path, out_png: str | Path) -> bool:
    csv_p = Path(results_csv)
    if not csv_p.exists():
        return False
    df = pd.read_csv(csv_p)
    df.columns = [c.strip() for c in df.columns]
    if df.empty:
        return False

    epochs = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Losses
    for col, lbl in (
        ("train/box_loss", "train/box_loss"),
        ("train/cls_loss", "train/cls_loss"),
        ("train/dfl_loss", "train/dfl_loss"),
        ("val/box_loss", "val/box_loss"),
        ("val/cls_loss", "val/cls_loss"),
        ("val/dfl_loss", "val/dfl_loss"),
    ):
        if col in df.columns:
            axes[0].plot(epochs, df[col], label=lbl)
    axes[0].set_title("YOLO Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Metrics
    for col, lbl in (
        ("metrics/mAP50(B)", "mAP50"),
        ("metrics/mAP50-95(B)", "mAP50-95"),
        ("metrics/precision(B)", "Precision"),
        ("metrics/recall(B)", "Recall"),
    ):
        if col in df.columns:
            axes[1].plot(epochs, df[col], label=lbl)
    axes[1].set_title("YOLO Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def plot_crnn_curves(results_csv: str | Path, out_png: str | Path) -> bool:
    csv_p = Path(results_csv)
    if not csv_p.exists():
        return False
    df = pd.read_csv(csv_p)
    if df.empty:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(df["epoch"], df["train_loss"], label="Train CTC Loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="Val CTC Loss")
    axes[0].set_title("CRNN CTC Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["epoch"], df["val_cer"], label="Val CER (%)")
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Exact Acc (%)")
    axes[1].set_title("CRNN Validation CER & Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("%")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def plot_det_pred_vs_gt(
    yolo_model: Any,
    data_yaml: str | Path,
    out_jpg: str | Path,
    max_samples: int = 8,
    imgsz: int = 416,
) -> bool:
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    ds_root = Path(cfg["path"])
    test_img_dir = ds_root / cfg.get("test", "images/test")
    test_lbl_dir = ds_root / "labels" / "test"
    imgs = sorted(test_img_dir.glob("*.jpg"))[:max_samples]
    if not imgs:
        return False

    cols = 4
    rows = max(1, (len(imgs) + cols - 1) // cols)
    cw, ch = 360, 270
    canvas = np.full((rows * ch, cols * cw, 3), 240, dtype=np.uint8)

    for idx, img_p in enumerate(imgs):
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        ih, iw = im.shape[:2]

        # Draw Ground Truth in Green
        lbl_p = test_lbl_dir / f"{img_p.stem}.txt"
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                toks = line.strip().split()
                if len(toks) < 5:
                    continue
                _, cx, cy, bw, bh = [float(v) for v in toks[:5]]
                x1, y1 = int((cx - bw / 2) * iw), int((cy - bh / 2) * ih)
                x2, y2 = int((cx + bw / 2) * iw), int((cy + bh / 2) * ih)
                cv2.rectangle(im, (x1, y1), (x2, y2), (30, 190, 50), 2)
                cv2.putText(im, "GT", (max(2, x1), max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 190, 50), 2)

        # Draw Predictions in Red
        preds = yolo_model.predict(str(img_p), imgsz=imgsz, conf=0.25, verbose=False)
        if preds and len(preds) > 0 and preds[0].boxes is not None:
            for box in preds[0].boxes.xyxy.cpu().numpy():
                px1, py1, px2, py2 = [int(v) for v in box[:4]]
                cv2.rectangle(im, (px1, py1), (px2, py2), (30, 40, 230), 2)
                cv2.putText(im, "Pred", (max(2, px1), min(ih - 5, py2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 40, 230), 2)

        r, c = divmod(idx, cols)
        canvas[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = cv2.resize(im, (cw, ch))

    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), canvas)
    return True


def plot_ocr_pred_vs_gt(samples: list[dict[str, str]], out_jpg: str | Path, max_samples: int = 12) -> bool:
    """Render OCR crop samples with GT and Predicted text."""
    sel = samples[:max_samples]
    if not sel:
        return False

    fig, axes = plt.subplots(len(sel), 1, figsize=(9, max(3, 1.1 * len(sel))))
    if len(sel) == 1:
        axes = [axes]
    for ax, s in zip(axes, sel):
        im = cv2.imread(s["path"])
        if im is not None:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(f"GT: {s['gt']}   |   Pred: {s['pred']}", fontsize=9, loc="left")
        ax.axis("off")

    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_jpg, dpi=150)
    plt.close(fig)
    return True
