"""CLI entrypoint for Full-Auto Data Pipeline (v2)."""

from __future__ import annotations

import argparse
from typing import Sequence

from src.data_pipeline.clean_det import clean_detection_datasets
from src.data_pipeline.clean_ocr import clean_ocr_datasets
from src.data_pipeline.clean_packing_list import clean_packing_list_datasets
from src.data_pipeline.config import load_config, logger
from src.data_pipeline.downloaders import run_downloads
from src.data_pipeline.generate_report import generate_reports
from src.data_pipeline.split_datasets import run_splits


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full-Auto Data Pipeline (v2)")
    parser.add_argument("--config", default="configs/data_sources.yaml", help="Path to YAML config")
    parser.add_argument(
        "--steps",
        default="download,clean,split,report",
        help="Comma-separated steps: download,clean,split,report",
    )
    parser.add_argument("--full", action="store_true", help="Disable per-source sample caps")
    parser.add_argument("--force-download", action="store_true", help="Ignore .download_done.json cache")
    parser.add_argument("--only", default="", help="Comma-separated source keys to download")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    steps = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    only_sources = {s.strip() for s in args.only.split(",") if s.strip()} or None

    if "download" in steps:
        logger.info("=== STEP 1: DOWNLOAD ===")
        run_downloads(cfg, full=args.full, force_download=args.force_download, only_sources=only_sources)

    if "clean" in steps:
        logger.info("=== STEP 2: CLEAN & FILTER ===")
        clean_detection_datasets(cfg, full=args.full)
        clean_ocr_datasets(cfg, full=args.full)
        clean_packing_list_datasets(cfg, full=args.full)

    if "split" in steps:
        logger.info("=== STEP 3: DEDUP & GROUP-SAFE SPLIT ===")
        run_splits(cfg)

    if "report" in steps:
        logger.info("=== STEP 4: REPORT & SAMPLE GRIDS ===")
        generate_reports(cfg)

    logger.info("Pipeline finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
