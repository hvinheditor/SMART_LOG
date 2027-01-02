"""CLI entrypoint for Document Reading + Cascaded Conveyor Tracking + Reconciliation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2
import yaml

from src.inference.conveyor_tracker import ConveyorTracker
from src.inference.document_reader import PackingListReader
from src.inference.reconciler import reconcile, save_reconciliation_report

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Smart Log Inference & Reconciliation")
    parser.add_argument("--config", default="configs/inference.yaml", help="Path to inference.yaml")
    parser.add_argument("--doc", required=True, help="Path to packing list image or JSON/JSONL")
    parser.add_argument("--source", required=True, help="Path to video, image, or image folder")
    parser.add_argument("--output-dir", default="", help="Override reconciliation output directory")
    parser.add_argument("--save-annotated", default="", help="Optional path for annotated video/image")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    models_cfg = cfg["models"]
    trk_cfg = cfg["tracking"]
    ocr_cfg = cfg["ocr"]
    doc_cfg = cfg["document"]
    rec_cfg = cfg["reconciliation"]

    reader = PackingListReader(min_blur_score=float(doc_cfg.get("min_blur_score", 40.0)))
    doc = reader.read(args.doc)

    tracker = ConveyorTracker(
        yolo_box_path=models_cfg["yolo_box"],
        yolo_label_path=models_cfg["yolo_label"],
        crnn_onnx_path=models_cfg["crnn_onnx"],
        charset_path=models_cfg["charset_path"],
        tracker_cfg=trk_cfg.get("tracker_cfg", "bytetrack.yaml"),
        box_conf=float(trk_cfg.get("box_conf", 0.35)),
        label_conf=float(trk_cfg.get("label_conf", 0.35)),
        iou_thresh=float(trk_cfg.get("iou_thresh", 0.45)),
        imgsz=int(trk_cfg.get("imgsz", 640)),
        y_line_ratio=float(trk_cfg.get("y_line_ratio", 0.55)),
        ocr_img_height=int(ocr_cfg.get("img_height", 32)),
        ocr_max_width=int(ocr_cfg.get("max_width", 256)),
    )

    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
        tracking_res = tracker.process_video(src_path, output_video_path=args.save_annotated or None)
    elif src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(src_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {src_path}")
        ann, _ = tracker.process_frame(img, frame_idx=0, use_tracker=False, trigger_all=True)
        if args.save_annotated:
            out_ann = Path(args.save_annotated)
            out_ann.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_ann), ann)
        tracking_res = tracker.summarize()
    elif src_path.is_dir():
        imgs = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for idx, im_p in enumerate(imgs):
            im = cv2.imread(str(im_p))
            if im is not None:
                tracker.process_frame(im, frame_idx=idx, use_tracker=False, trigger_all=True)
        tracking_res = tracker.summarize()
    else:
        raise ValueError(f"Unsupported source path: {src_path}")

    report = reconcile(doc, tracking_res, fuzzy_threshold=float(rec_cfg.get("fuzzy_sku_threshold", 0.80)))
    out_dir = args.output_dir or rec_cfg.get("output_dir", "logs/reconciliation")
    json_p, csv_p = save_reconciliation_report(report, out_dir)

    print(json.dumps({"report": report.to_dict(), "json_path": str(json_p), "csv_path": str(csv_p)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
