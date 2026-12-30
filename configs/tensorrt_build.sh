#!/usr/bin/env bash
# Export ONNX models to TensorRT FP16 engines on Jetson Orin Nano
set -euo pipefail

mkdir -p models/trt

trtexec --onnx=models/yolo_box.onnx \
  --saveEngine=models/trt/yolo_box_fp16.engine \
  --fp16 \
  --workspace=2048

trtexec --onnx=models/yolo_label.onnx \
  --saveEngine=models/trt/yolo_label_fp16.engine \
  --fp16 \
  --workspace=2048

trtexec --onnx=models/best_crnn.onnx \
  --saveEngine=models/trt/crnn_ocr_fp16.engine \
  --fp16 \
  --workspace=1024

echo "TensorRT FP16 engines built in models/trt/"
