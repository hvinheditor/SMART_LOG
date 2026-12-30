"""Train YOLOv8n single-class detectors (yolo_box, yolo_label) with real Test evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from src.training.plot_training import plot_det_pred_vs_gt, plot_yolo_curves


def train_detector(
    config_path: str | Path,
    smoke: bool | None = None,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    has_cuda = torch.cuda.is_available()
    use_smoke = (not has_cuda) if smoke is None else smoke

    ep = epochs if epochs is not None else int(cfg["smoke_epochs"] if use_smoke else cfg["epochs"])
    sz = imgsz if imgsz is not None else int(cfg["smoke_imgsz"] if use_smoke else cfg["imgsz"])
    bs = batch if batch is not None else int(cfg["batch"])
    device = 0 if has_cuda else "cpu"

    project_dir = Path(cfg["project_dir"]).resolve()
    run_name = cfg["run_name"]
    run_dir = project_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(cfg["model_name"])
    model.train(
        data=cfg["data_yaml"],
        epochs=ep,
        imgsz=sz,
        batch=bs,
        device=device,
        workers=2 if has_cuda else 0,
        optimizer=cfg.get("optimizer", "AdamW"),
        lr0=float(cfg.get("lr0", 0.001)),
        lrf=float(cfg.get("lrf", 0.01)),
        cos_lr=bool(cfg.get("cos_lr", True)),
        patience=int(cfg.get("patience", 15)),
        seed=int(cfg.get("seed", 42)),
        box=float(cfg.get("box", 7.5)),
        cls=float(cfg.get("cls", 0.5)),
        dfl=float(cfg.get("dfl", 1.5)),
        degrees=float(cfg.get("degrees", 15.0)),
        mosaic=float(cfg.get("mosaic", 0.5)),
        hsv_v=float(cfg.get("hsv_v", 0.3)),
        fliplr=float(cfg.get("fliplr", 0.5)),
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        amp=has_cuda,
        verbose=False,
    )

    actual_run_dir = Path(getattr(model.trainer, "save_dir", run_dir))
    best_pt = actual_run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = actual_run_dir / "weights" / "last.pt"

    export_pt = Path(cfg["export_pt"])
    export_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_pt)

    # Read best val metrics from results.csv
    results_csv = actual_run_dir / "results.csv"
    best_val: dict[str, float] = {}
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        if not df.empty:
            best_row = df.loc[df["metrics/mAP50(B)"].idxmax()] if "metrics/mAP50(B)" in df.columns else df.iloc[-1]
            for col in (
                "train/box_loss", "train/cls_loss", "train/dfl_loss",
                "val/box_loss", "val/cls_loss", "val/dfl_loss",
                "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            ):
                if col in df.columns:
                    best_val[col] = round(float(best_row[col]), 5)

    # Single final evaluation on Test split
    best_model = YOLO(str(export_pt))
    test_res = best_model.val(
        data=cfg["data_yaml"],
        split="test",
        imgsz=sz,
        batch=bs,
        device=device,
        verbose=False,
    )
    box_metrics = test_res.box
    metrics_payload = {
        "run_name": run_name,
        "data_yaml": cfg["data_yaml"],
        "data_source": "public+synthetic (see data/reports/dataset_report.md)",
        "device": "cuda" if has_cuda else "cpu",
        "epochs_run": ep,
        "imgsz": sz,
        "best_val": best_val,
        "test": {
            "mAP50": round(float(box_metrics.map50), 5),
            "mAP50-95": round(float(box_metrics.map), 5),
            "precision": round(float(box_metrics.mp), 5),
            "recall": round(float(box_metrics.mr), 5),
        },
        "weights_path": str(export_pt),
    }

    (run_dir / "test_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    plot_yolo_curves(results_csv, run_dir / "loss_curves.png")
    plot_det_pred_vs_gt(best_model, cfg["data_yaml"], run_dir / "pred_vs_gt.jpg", imgsz=sz)
    return metrics_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8n detector")
    parser.add_argument("--config", required=True, help="Path to train_yolo_*.yaml")
    parser.add_argument("--smoke", action="store_true", help="Force smoke-train settings")
    parser.add_argument("--full", action="store_true", help="Force full epochs")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()

    smoke_flag = True if args.smoke else (False if args.full else None)
    res = train_detector(args.config, smoke=smoke_flag, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
