# AI Work Log — Smart Log Project

Nhật ký đối chiếu tự động các phiên làm việc (theo giờ địa phương `+07:00`).

---

## Session 01 — Auto-Download Data Pipeline (v2)
- **Bắt đầu:** `2026-12-26 23:38 +07:00`
- **Hoàn tất:** `2026-12-27 09:55 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Triển khai và chạy full pipeline tải dữ liệu 3 tầng (`download → clean → blacklist filter → dedup → group-safe split 70/15/15 → report & sample grids`).
- **File chính:**
  - `configs/data_sources.yaml`, `.env.example`, `requirements.txt`, `.gitignore`
  - `src/data_pipeline/{config,quality_metrics,downloaders,clean_det,clean_ocr,clean_packing_list,split_datasets,generate_report,run_pipeline}.py`
  - `tests/test_data_pipeline.py`
- **Kiểm chứng & Số liệu thật:**
  - `pytest -v tests/test_data_pipeline.py`: **`12/12 PASSED`** (`DT-01` .. `DT-12`)
  - `data/reports/dataset_report.md`:
    - `det_box_only`: `329 train / 69 val / 74 test`
    - `det_label_only`: `87 train / 17 val / 15 test`
    - `det_dataset`: `329 train / 69 val / 74 test`
    - `ocr_dataset`: `1330 train / 287 val / 264 test`
    - `packing_list`: `29678 train / 6440 val / 6386 test` (`clean=1`, `exception_samples=42503`)
    - Lọc `container` / `ISO 6346`: `0` rò rỉ.

---

## Session 02 — Training Pipeline (YOLOv8n & CRNN) + CPU Smoke-Run + Colab GPU Notebook
- **Bắt đầu:** `2026-12-27 09:58 +07:00`
- **Hoàn tất:** `2026-12-27 10:19 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Triển khai `src/training/`, hàm loss (`CIoU`, `BCE`, `DFL`, `CTCLoss`), smoke-train trên CPU, export ONNX và tạo notebook Google Colab GPU.
- **File chính:**
  - `configs/{train_yolo_box.yaml,train_yolo_label.yaml,train_crnn.yaml,tensorrt_build.sh}`
  - `src/training/{losses,ocr_dataset,crnn_model,train_yolo_detector,train_ocr_crnn,export_models,plot_training}.py`
  - `tests/test_training.py`
  - `notebooks/train_colab_gpu.ipynb`
- **Kiểm chứng & Số liệu thật (CPU Smoke-Run):**
  - `yolo_box` (3 ep, `imgsz=416`, `cpu`): Test `mAP50=0.79216`, `mAP50-95=0.48044`
  - `yolo_label` (3 ep, `imgsz=416`, `cpu`): Test `mAP50=0.9505`, `mAP50-95=0.8504`
  - `crnn_ocr` (5 ep, `cpu`): Test `CTC Loss=3.11269`, `CER=92.351%`, `Exact Acc=3.03%`
  - `pytest -v tests/test_training.py`: **`6/6 PASSED`** (`TR-01` .. `TR-06`).

---

## Session 03 — Đồng bộ kết quả Train Full từ Google Colab GPU & Thiết lập AI Work Log
- **Bắt đầu:** `2026-12-27 10:42 +07:00`
- **Hoàn tất:** `2026-12-27 10:46 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Giải nén & kiểm chứng trọng số/log train full từ Colab GPU, đồng bộ `best_crnn.onnx`, và thiết lập rule tự động ghi AI Work Log cho mọi phiên làm việc.
- **File chính:**
  - `models/{yolo_box.pt,yolo_box.onnx,yolo_label.pt,yolo_label.onnx,best_crnn.pt,best_crnn.onnx}`
  - `logs/training/{yolo_box,yolo_label,crnn_ocr}/test_metrics.json`
  - `.agents/rules/ai-session-log.md`
  - `logs/AI_WORK_LOG.md`
- **Kiểm chứng & Số liệu thật (Colab GPU Full-Run):**
  - `yolo_box` (50 ep, `imgsz=640`, `cuda`): Test **`mAP50=0.93685`**, **`mAP50-95=0.64532`**, `P=0.89621`, `R=0.87108`
  - `yolo_label` (50 ep, `imgsz=640`, `cuda`): Test **`mAP50=0.9505`**, **`mAP50-95=0.92654`**, `P=0.9966`, `R=0.95455`
  - `crnn_ocr` (40 ep, `cuda`): Test **`CTC Loss=0.28339`**, **`CER=12.23%`**, **`Exact Acc=62.879%`**
  - `best_crnn.onnx` verified via `onnxruntime`: `max_abs_diff = 7.63e-06`
  - `pytest -v tests/test_training.py`: **`6/6 PASSED`**.

---

## Session 04 — Đẩy toàn bộ code lên Git
- **Bắt đầu:** `2026-12-31 00:02 +07:00`
- **Hoàn tất:** `2026-12-31 00:03 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Kiểm tra trạng thái Git, commit nhật ký cập nhật và push toàn bộ nhánh `main` lên `origin/main` (`https://github.com/hvinheditor/SMART_LOG.git`).
- **File chính:** `logs/AI_WORK_LOG.md` (toàn bộ `src/`, `configs/`, `models/`, `notebooks/`, `tests/` đã được track sẵn trên `main`).

---

## Session 05 — Triển khai Đọc chứng từ, Tracking (ByteTrack), Kiểm đếm & Đối soát
- **Bắt đầu:** `2027-01-02 21:50 +07:00`
- **Hoàn tất:** `2027-01-02 21:54 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Đẩy 2 commit tồn đọng lên `origin/main`, sau đó triển khai `src/inference/` (`document_reader.py`, `conveyor_tracker.py`, `reconciler.py`, `run_inference.py`), viết `tests/test_inference.py` và chạy kiểm thử end-to-end.
- **File chính:**
  - `configs/inference.yaml`, `requirements.txt` (thêm `lap>=0.5.12`)
  - `src/inference/{__init__,document_reader,conveyor_tracker,reconciler,run_inference}.py`
  - `tests/test_inference.py`
- **Kiểm chứng & Số liệu thật:**
  - `git push origin main`: thành công (`8b92490fa..2058c45b9 main -> main`).
  - `pytest -v tests/test_inference.py`: **`6/6 PASSED`** (`IN-01` .. `IN-06`, đã kiểm thử RapidOCR, CRNN ONNX, ByteTrack + `y_line` trên video, Reconciler và CLI end-to-end).

---

## Session 06 — Tổng kết & Đẩy mã nguồn Inference/Tracking/Reconciliation lên Git
- **Bắt đầu:** `2027-01-02 21:55 +07:00`
- **Hoàn tất:** `2027-01-02 21:56 +07:00`
- **Trạng thái:** `DONE`
- **Mục tiêu:** Ghi nhận toàn bộ code Đọc chứng từ, Tracking (ByteTrack), Kiểm đếm & Đối soát (`src/inference/`, `configs/inference.yaml`, `tests/test_inference.py`) và đẩy lên `origin/main`.
- **File chính:**
  - `configs/inference.yaml`, `requirements.txt`
  - `src/inference/{__init__,document_reader,conveyor_tracker,reconciler,run_inference}.py`
  - `tests/test_inference.py`, `logs/AI_WORK_LOG.md`
- **Kiểm chứng:** `pytest -v tests/test_inference.py` (`6/6 PASSED`), đã sẵn sàng chạy CLI end-to-end.
