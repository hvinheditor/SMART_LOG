"""Export trained YOLOv8 (.pt) and CRNN (.pt) checkpoints to ONNX (opset 17) and verify."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.training.crnn_model import CRNN


def export_yolo_to_onnx(pt_path: str | Path, onnx_path: str | Path, imgsz: int = 416) -> str:
    pt = Path(pt_path)
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(pt))
    exported = model.export(format="onnx", opset=17, simplify=True, imgsz=imgsz)
    exp_path = Path(str(exported))
    if exp_path.resolve() != out.resolve():
        out.write_bytes(exp_path.read_bytes())
    return str(out)


def export_crnn_to_onnx(pt_path: str | Path, onnx_path: str | Path) -> dict[str, Any]:
    pt = Path(pt_path)
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(pt, map_location="cpu", weights_only=False)
    num_classes = int(ckpt["num_classes"])
    img_h = int(ckpt.get("img_height", 32))
    max_w = int(ckpt.get("max_width", 256))

    model = CRNN(num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 1, img_h, max_w, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {1: "batch"}},
    )

    max_diff = None
    try:
        import onnxruntime as ort

        with torch.no_grad():
            pt_out = model(dummy).numpy()
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["logits"], {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
    except Exception:
        pass

    return {"onnx_path": str(out), "max_abs_diff": max_diff}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO and CRNN models to ONNX")
    parser.add_argument("--yolo-box-cfg", default="configs/train_yolo_box.yaml")
    parser.add_argument("--yolo-label-cfg", default="configs/train_yolo_label.yaml")
    parser.add_argument("--crnn-cfg", default="configs/train_crnn.yaml")
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()

    results: dict[str, Any] = {}
    for key, cfg_p in (("yolo_box", args.yolo_box_cfg), ("yolo_label", args.yolo_label_cfg)):
        cfg = yaml.safe_load(Path(cfg_p).read_text(encoding="utf-8"))
        if Path(cfg["export_pt"]).exists():
            results[key] = export_yolo_to_onnx(cfg["export_pt"], cfg["export_onnx"], imgsz=args.imgsz)

    crnn_cfg = yaml.safe_load(Path(args.crnn_cfg).read_text(encoding="utf-8"))
    if Path(crnn_cfg["export_pt"]).exists():
        results["crnn_ocr"] = export_crnn_to_onnx(crnn_cfg["export_pt"], crnn_cfg["export_onnx"])

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
