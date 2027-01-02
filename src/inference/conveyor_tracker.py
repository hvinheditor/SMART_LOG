"""Cascaded Detection (yolo_box + ByteTrack -> y_line -> yolo_label -> CRNN OCR)."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics import YOLO

from src.training.ocr_dataset import CharsetCodec


@dataclass
class TrackedBoxEvent:
    track_id: int
    frame_idx: int
    box_xyxy: list[int]
    box_conf: float
    label_xyxy: list[int] | None
    label_conf: float
    sku_code: str


@dataclass
class TrackingResult:
    total_counted: int
    sku_counts: dict[str, int]
    unknown_label_count: int
    events: list[TrackedBoxEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_counted": self.total_counted,
            "sku_counts": self.sku_counts,
            "unknown_label_count": self.unknown_label_count,
            "events": [asdict(e) for e in self.events],
        }


class CRNNRecognizer:
    """ONNXRuntime CRNN text recognizer for cropped box_label ROIs."""

    def __init__(
        self,
        onnx_path: str | Path,
        charset_path: str | Path,
        img_height: int = 32,
        max_width: int = 256,
    ) -> None:
        self.codec = CharsetCodec.from_file(charset_path)
        self.img_height = img_height
        self.max_width = max_width
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        pil_im = Image.fromarray(gray, mode="L")
        w, h = pil_im.size
        new_w = max(4, min(self.max_width, int(round(w * (self.img_height / max(1, h))))))
        pil_im = pil_im.resize((new_w, self.img_height), Image.BILINEAR)
        canvas = Image.new("L", (self.max_width, self.img_height), color=255)
        canvas.paste(pil_im, (0, 0))
        arr = (np.asarray(canvas, dtype=np.float32) / 127.5) - 1.0
        return arr[np.newaxis, np.newaxis, :, :]  # (1, 1, 32, max_width)

    def predict(self, crop_bgr: np.ndarray) -> str:
        if crop_bgr.size == 0:
            return ""
        inp = self.preprocess(crop_bgr)
        logits = self.session.run(None, {self.input_name: inp})[0]  # (T, 1, C)
        indices = np.argmax(logits[:, 0, :], axis=-1).tolist()
        return self.codec.decode_greedy(indices)


class ConveyorTracker:
    """Cascaded YOLOv8 + ByteTrack + Line-Crossing + CRNN OCR pipeline."""

    def __init__(
        self,
        yolo_box_path: str | Path,
        yolo_label_path: str | Path,
        crnn_onnx_path: str | Path,
        charset_path: str | Path,
        tracker_cfg: str = "bytetrack.yaml",
        box_conf: float = 0.35,
        label_conf: float = 0.35,
        iou_thresh: float = 0.45,
        imgsz: int = 640,
        y_line_ratio: float = 0.55,
        ocr_img_height: int = 32,
        ocr_max_width: int = 256,
    ) -> None:
        self.yolo_box = YOLO(str(yolo_box_path))
        self.yolo_label = YOLO(str(yolo_label_path))
        self.crnn = CRNNRecognizer(crnn_onnx_path, charset_path, ocr_img_height, ocr_max_width)
        self.tracker_cfg = tracker_cfg
        self.box_conf = box_conf
        self.label_conf = label_conf
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.y_line_ratio = y_line_ratio

        self._prev_cy: dict[int, float] = {}
        self._counted_ids: set[int] = set()
        self.events: list[TrackedBoxEvent] = []

    def reset(self) -> None:
        self._prev_cy.clear()
        self._counted_ids.clear()
        self.events.clear()

    def _recognize_box_label(self, box_crop: np.ndarray) -> tuple[list[int] | None, float, str]:
        if box_crop.size == 0:
            return None, 0.0, ""
        res = self.yolo_label.predict(box_crop, imgsz=self.imgsz, conf=self.label_conf, verbose=False)
        if not res or res[0].boxes is None or len(res[0].boxes) == 0:
            return None, 0.0, ""

        boxes = res[0].boxes
        best_i = int(boxes.conf.argmax().item())
        xyxy = [int(v) for v in boxes.xyxy[best_i].cpu().numpy().tolist()]
        conf = float(boxes.conf[best_i].item())

        bh, bw = box_crop.shape[:2]
        lx1, ly1 = max(0, xyxy[0]), max(0, xyxy[1])
        lx2, ly2 = min(bw, xyxy[2]), min(bh, xyxy[3])
        label_crop = box_crop[ly1:ly2, lx1:lx2]
        text = self.crnn.predict(label_crop)
        return [lx1, ly1, lx2, ly2], conf, text

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
        use_tracker: bool = True,
        trigger_all: bool = False,
    ) -> tuple[np.ndarray, list[TrackedBoxEvent]]:
        """Process a single BGR frame, return annotated frame and newly counted events."""
        fh, fw = frame.shape[:2]
        y_line = int(fh * self.y_line_ratio)
        annotated = frame.copy()
        cv2.line(annotated, (0, y_line), (fw, y_line), (0, 215, 255), 2)

        if use_tracker:
            results = self.yolo_box.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                conf=self.box_conf,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                verbose=False,
            )
        else:
            results = self.yolo_box.predict(
                frame,
                conf=self.box_conf,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                verbose=False,
            )

        new_events: list[TrackedBoxEvent] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return annotated, new_events

        boxes = results[0].boxes
        xyxys = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if (boxes.id is not None) else list(range(1, len(xyxys) + 1))

        for idx_b, (xyxy_f, conf_f, tid) in enumerate(zip(xyxys, confs, ids)):
            x1, y1, x2, y2 = [int(v) for v in xyxy_f]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            cy = (y1 + y2) * 0.5

            crossed = False
            if trigger_all:
                crossed = tid not in self._counted_ids
            elif tid in self._prev_cy:
                prev = self._prev_cy[tid]
                crossed = (prev < y_line <= cy) or (prev > y_line >= cy)
            self._prev_cy[tid] = cy

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (40, 200, 60), 2)
            cv2.putText(annotated, f"ID:{tid}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 200, 60), 2)

            if crossed and tid not in self._counted_ids:
                self._counted_ids.add(tid)
                box_crop = frame[y1:y2, x1:x2]
                rel_lbl, lconf, sku = self._recognize_box_label(box_crop)
                ev = TrackedBoxEvent(
                    track_id=tid,
                    frame_idx=frame_idx,
                    box_xyxy=[x1, y1, x2, y2],
                    box_conf=round(float(conf_f), 4),
                    label_xyxy=rel_lbl,
                    label_conf=round(lconf, 4),
                    sku_code=sku,
                )
                self.events.append(ev)
                new_events.append(ev)
                if rel_lbl is not None:
                    lx1, ly1, lx2, ly2 = rel_lbl
                    cv2.rectangle(annotated, (x1 + lx1, y1 + ly1), (x1 + lx2, y1 + ly2), (30, 60, 230), 2)
                    cv2.putText(
                        annotated,
                        sku or "UNKNOWN",
                        (x1 + lx1, max(16, y1 + ly1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (30, 60, 230),
                        2,
                    )

        cv2.putText(
            annotated,
            f"Counted: {len(self._counted_ids)}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 215, 255),
            2,
        )
        return annotated, new_events

    def summarize(self) -> TrackingResult:
        counts: Counter[str] = Counter()
        unknown = 0
        for ev in self.events:
            if ev.sku_code:
                counts[ev.sku_code] += 1
            else:
                unknown += 1
        return TrackingResult(
            total_counted=len(self._counted_ids),
            sku_counts=dict(counts),
            unknown_label_count=unknown,
            events=list(self.events),
        )

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> TrackingResult:
        self.reset()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        writer = None
        if output_video_path is not None:
            out_p = Path(output_video_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(out_p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ann, _ = self.process_frame(frame, frame_idx=idx, use_tracker=True, trigger_all=False)
                if writer is not None:
                    writer.write(ann)
                idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return self.summarize()
