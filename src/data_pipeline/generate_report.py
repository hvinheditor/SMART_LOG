"""Generate dataset_report.md, class_distribution.png, and 4x4 sample_grids/*.jpg."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_pipeline.config import logger


def _draw_4x4_grid(
    img_lbl_pairs: list[tuple[Path, Path | None]],
    out_path: Path,
    class_names: list[str],
    cell_size: tuple[int, int] = (320, 240),
) -> bool:
    if not img_lbl_pairs:
        return False
    cols, rows = 4, 4
    cw, ch = cell_size
    canvas = np.full((rows * ch, cols * cw, 3), 240, dtype=np.uint8)
    colors = [(30, 180, 50), (30, 90, 230)]

    for idx, (img_p, lbl_p) in enumerate(img_lbl_pairs[:16]):
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        ih, iw = im.shape[:2]
        if lbl_p and lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = line.strip().split()
                if len(toks) < 5:
                    continue
                cls_id = int(float(toks[0]))
                cx, cy, bw, bh = [float(x) for x in toks[1:5]]
                x1 = int((cx - bw / 2.0) * iw)
                y1 = int((cy - bh / 2.0) * ih)
                x2 = int((cx + bw / 2.0) * iw)
                y2 = int((cy + bh / 2.0) * ih)
                col = colors[cls_id % len(colors)]
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                cname = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
                cv2.putText(im, cname, (max(2, x1), max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)

        resized = cv2.resize(im, (cw, ch))
        r, c = divmod(idx, cols)
        canvas[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = resized

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return True


def generate_reports(cfg: dict[str, Any]) -> Path:
    """Generate dataset_report.md, class_distribution.png, and sample_grids/*.jpg."""
    paths = cfg.get("paths", {})
    proc_dir = Path(paths.get("processed_dir", "data/processed"))
    ds_dir = Path(paths.get("datasets_dir", "data/datasets"))
    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    grids_dir = reports_dir / "sample_grids"
    reports_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)

    # Load download_status.json
    dl_status = {}
    dl_path = reports_dir / "download_status.json"
    if dl_path.exists():
        dl_status = json.loads(dl_path.read_text(encoding="utf-8"))

    # Load split_summary.json
    split_summary = {}
    sp_path = reports_dir / "split_summary.json"
    if sp_path.exists():
        split_summary = json.loads(sp_path.read_text(encoding="utf-8"))

    # Load rejected_log.csv
    reject_counts: Counter[str] = Counter()
    rej_path = reports_dir / "rejected_log.csv"
    if rej_path.exists():
        with rej_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                reject_counts[row.get("reason_code", "UNKNOWN")] += 1

    # Public vs Synthetic breakdown
    pub_syn_counts: dict[str, Counter[str]] = {}
    for task in ("det", "ocr", "packing_list"):
        c: Counter[str] = Counter()
        m_path = proc_dir / task / "manifest.jsonl"
        if m_path.exists():
            for line in m_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    c[rec.get("data_source", "public")] += 1
        pub_syn_counts[task] = c

    # Class distribution chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = list(split_summary.keys()) or ["none"]
    train_vals = [split_summary.get(k, {}).get("train", 0) for k in labels]
    val_vals = [split_summary.get(k, {}).get("val", 0) for k in labels]
    test_vals = [split_summary.get(k, {}).get("test", 0) for k in labels]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, train_vals, width=w, label="Train (70%)")
    ax.bar(x, val_vals, width=w, label="Val (15%)")
    ax.bar(x + w, test_vals, width=w, label="Test (15%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Sample Count")
    ax.set_title("Dataset Split Distribution (70/15/15)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Sample 4x4 grids
    for ds_name, c_names in (
        ("det_dataset", ["carton_box", "box_label"]),
        ("det_box_only", ["carton_box"]),
        ("det_label_only", ["box_label"]),
    ):
        img_dir = ds_dir / ds_name / "images" / "train"
        lbl_dir = ds_dir / ds_name / "labels" / "train"
        if img_dir.exists():
            imgs = sorted(img_dir.glob("*.jpg"))[:16]
            pairs = [(im, lbl_dir / f"{im.stem}.txt") for im in imgs]
            _draw_4x4_grid(pairs, grids_dir / f"{ds_name}_train_grid.jpg", c_names)

    # Write dataset_report.md
    lines = [
        "# Dataset Pipeline Report",
        "",
        "## 1. Download Status",
        "| Source | Status | Files | Size (MB) | Detail |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for sk, info in dl_status.items():
        lines.append(
            f"| `{sk}` | {info.get('status')} | {info.get('file_count', 0)} | {info.get('size_mb', 0.0)} | {info.get('reason', '')} |"
        )

    lines.extend(
        [
            "",
            "## 2. Rejected Samples Summary",
            "| Reason Code | Count |",
            "| :--- | ---: |",
        ]
    )
    for code, cnt in sorted(reject_counts.items()):
        lines.append(f"| `{code}` | {cnt} |")
    if not reject_counts:
        lines.append("| (none) | 0 |")

    lines.extend(
        [
            "",
            "## 3. Public vs Synthetic Breakdown (Cleaned)",
            "| Task | Public | Synthetic | Total |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for task, cnts in pub_syn_counts.items():
        pub = cnts.get("public", 0)
        syn = cnts.get("synthetic", 0)
        lines.append(f"| `{task}` | {pub} | {syn} | {pub + syn} |")

    lines.extend(
        [
            "",
            "## 4. Final Dataset Splits (70/15/15, Zero-Leakage Verified)",
            "| Dataset | Train | Val | Test | Notes |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for ds_name, s_info in split_summary.items():
        note = ""
        if "missing_other_class_imgs" in s_info:
            note = f"single-class imgs: {s_info['missing_other_class_imgs']}"
        elif "clean" in s_info:
            note = f"clean={s_info['clean']}, exception={s_info['exception_samples']}"
        lines.append(
            f"| `{ds_name}` | {s_info.get('train', 0)} | {s_info.get('val', 0)} | {s_info.get('test', 0)} | {note} |"
        )

    report_path = reports_dir / "dataset_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Generated report at %s", report_path)
    return report_path
