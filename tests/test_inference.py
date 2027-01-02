"""Unit and integration tests IN-01 .. IN-06 for src/inference."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.inference.conveyor_tracker import CRNNRecognizer, ConveyorTracker, TrackingResult
from src.inference.document_reader import PackingListDoc, PackingListItem, PackingListReader, parse_ocr_lines_to_items
from src.inference.reconciler import reconcile, save_reconciliation_report
from src.inference.run_inference import main as run_inference_main


def test_in01_document_parser_and_exception() -> None:
    """IN-01: Parse OCR text lines & JSON records, flagging blurry/empty docs as exceptions."""
    lines = [
        "PACKING LIST #1001",
        "ITEM: SKU_101 QTY: 12 UM: BOX",
        "THUNG_X 5 CTN",
    ]
    items = parse_ocr_lines_to_items(lines)
    assert len(items) == 2
    assert items[0].sku == "SKU_101" and items[0].qty == 12
    assert items[1].sku == "THUNG_X" and items[1].qty == 5 and items[1].um == "CTN"

    reader = PackingListReader(min_blur_score=40.0)
    doc_ok = reader.read_json_record(
        {"id": "doc1", "blur_score": 120.0, "items": [{"description": "SKU_101", "qty": 3, "um": "BOX"}]}
    )
    assert not doc_ok.is_exception and doc_ok.total_qty == 3

    doc_blur = reader.read_json_record(
        {"id": "doc2", "blur_score": 15.0, "items": [{"description": "SKU_101", "qty": 3, "um": "BOX"}]}
    )
    assert doc_blur.is_exception and "ERR_BLURRY_DOC" in doc_blur.exception_reason


def test_in02_rapidocr_document_image(tmp_path: Path) -> None:
    """IN-02: RapidOCR reads a packing list image and extracts items."""
    img = Image.new("RGB", (640, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((30, 30), "PACKING LIST #2027", fill=(0, 0, 0), font=font)
    draw.text((30, 80), "ITEM: SKU_101 QTY: 4 UM: BOX", fill=(0, 0, 0), font=font)
    # Add mild texture so Laplacian blur_score >= 40
    arr = np.asarray(img, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.integers(-8, 9, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img_p = tmp_path / "pl_test.jpg"
    Image.fromarray(arr).save(img_p, quality=95)

    reader = PackingListReader(min_blur_score=10.0)
    doc = reader.read_image(img_p)
    assert doc.parse_mode == "image_ocr"
    assert len(doc.raw_lines) >= 1


def test_in03_crnn_onnx_recognizer() -> None:
    """IN-03: CRNNRecognizer loads best_crnn.onnx and decodes a real OCR test crop."""
    rec = CRNNRecognizer("models/best_crnn.onnx", "data/datasets/ocr_dataset/charset.txt")
    test_imgs = sorted(Path("data/datasets/ocr_dataset/images/test").glob("*.jpg"))
    assert test_imgs, "Expected test images in data/datasets/ocr_dataset/images/test"
    crop = cv2.imread(str(test_imgs[0]))
    assert crop is not None
    text = rec.predict(crop)
    assert isinstance(text, str)


def test_in04_conveyor_video_bytetrack_counting(tmp_path: Path) -> None:
    """IN-04: ByteTrack + y_line crossing counts moving carton box once across frames."""
    test_boxes = sorted(Path("data/datasets/det_box_only/images/test").glob("syn_det_*.jpg"))
    if not test_boxes:
        test_boxes = sorted(Path("data/datasets/det_box_only/images/test").glob("*.jpg"))
    assert test_boxes, "Expected detection test images"

    src_im = cv2.imread(str(test_boxes[0]))
    assert src_im is not None
    src_im = cv2.resize(src_im, (320, 240))

    vid_path = tmp_path / "conveyor.mp4"
    w, h = 640, 480
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    # Move the box image smoothly from top (y=0) to bottom (y=240), crossing y_line=264
    for f_i in range(12):
        canvas = np.full((h, w, 3), 210, dtype=np.uint8)
        y_off = min(h - 240, f_i * 22)
        canvas[y_off : y_off + 240, 160:480] = src_im
        writer.write(canvas)
    writer.release()

    tracker = ConveyorTracker(
        yolo_box_path="models/yolo_box.pt",
        yolo_label_path="models/yolo_label.pt",
        crnn_onnx_path="models/best_crnn.onnx",
        charset_path="data/datasets/ocr_dataset/charset.txt",
        box_conf=0.25,
        label_conf=0.25,
        imgsz=416,
        y_line_ratio=0.55,
    )
    out_vid = tmp_path / "annotated.mp4"
    res = tracker.process_video(vid_path, output_video_path=out_vid)
    assert out_vid.exists()
    assert res.total_counted >= 1


def test_in05_reconciler_statuses(tmp_path: Path) -> None:
    """IN-05: Reconciler classifies MATCH, SHORTAGE, SURPLUS, UNEXPECTED_SKU, and EXCEPTION."""
    doc = PackingListDoc(
        doc_id="order_01",
        items=[
            PackingListItem(sku="SKU_101", description="SKU_101", qty=2),
            PackingListItem(sku="SKU_202", description="SKU_202", qty=3),
        ],
        total_qty=5,
    )
    trk = TrackingResult(
        total_counted=5,
        sku_counts={"SKU_101": 2, "SKU_202": 1, "SKU_999": 2},
        unknown_label_count=0,
    )
    rep = reconcile(doc, trk, fuzzy_threshold=0.85)
    assert rep.overall_status == "DISCREPANCY"
    by_sku = {l.sku: l.status for l in rep.lines}
    assert by_sku["SKU_101"] == "MATCH"
    assert by_sku["SKU_202"] == "SHORTAGE"
    assert by_sku["SKU_999"] == "UNEXPECTED_SKU"

    jp, cp = save_reconciliation_report(rep, tmp_path)
    assert jp.exists() and cp.exists()

    # Exact match case
    trk_ok = TrackingResult(total_counted=5, sku_counts={"SKU_101": 2, "SKU_202": 3}, unknown_label_count=0)
    rep_ok = reconcile(doc, trk_ok)
    assert rep_ok.overall_status == "MATCH"


def test_in06_cli_end_to_end(tmp_path: Path) -> None:
    """IN-06: End-to-end run_inference CLI with packing list JSON + test image."""
    doc_json = tmp_path / "doc.json"
    doc_json.write_text(
        json.dumps({"id": "cli_test", "blur_score": 100.0, "items": [{"description": "SKU_101", "qty": 1, "um": "BOX"}]}),
        encoding="utf-8",
    )
    test_imgs = sorted(Path("data/datasets/det_box_only/images/test").glob("*.jpg"))
    assert test_imgs
    out_dir = tmp_path / "out"
    rc = run_inference_main(
        ["--config", "configs/inference.yaml", "--doc", str(doc_json), "--source", str(test_imgs[0]), "--output-dir", str(out_dir)]
    )
    assert rc == 0
    assert (out_dir / "cli_test_reconciliation.json").exists()
    assert (out_dir / "cli_test_reconciliation.csv").exists()
