"""Clean and normalize Packing List / Invoice datasets into clean/ and exception_samples/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.data_pipeline.config import RejectLogger, is_blacklisted, logger
from src.data_pipeline.quality_metrics import inspect_and_normalize_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _extract_qty_and_items(row: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
    """Extract normalized items [{description, qty, um}] and total target_qty."""
    items: list[dict[str, Any]] = []
    if isinstance(row.get("items"), list):
        for it in row["items"]:
            if isinstance(it, dict):
                qty = float(it.get("qty", it.get("quantity", 0)) or 0)
                items.append(
                    {
                        "description": str(it.get("description", it.get("Description", ""))),
                        "qty": qty,
                        "um": str(it.get("um", it.get("UM", ""))),
                    }
                )
    if not items and "target_qty" in row:
        try:
            q = float(row["target_qty"] or 0)
            if q > 0:
                items.append({"description": "item", "qty": q, "um": "PCS"})
        except Exception:
            pass

    # Try parsing JSON strings (Voxel51 / invoice-ocr-json / cord-v2)
    if not items:
        for key in ("ground_truth", "json", "parsed_data", "entities", "ocr_data"):
            val = row.get(key)
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except Exception:
                    val = None
            if isinstance(val, dict):
                desc = val.get("Description") or val.get("description") or ""
                qty_raw = val.get("Qty") or val.get("qty") or val.get("quantity") or 0
                um = val.get("UM") or val.get("um") or ""
                try:
                    q_num = float(re.sub(r"[^\d.]", "", str(qty_raw)) or 0)
                except Exception:
                    q_num = 0.0
                if desc or q_num > 0:
                    items.append({"description": str(desc), "qty": q_num, "um": str(um)})

    total_qty = sum(float(it.get("qty", 0) or 0) for it in items)
    return items, total_qty


def clean_packing_list_datasets(cfg: dict[str, Any], full: bool = False) -> list[dict[str, Any]]:
    """Normalize all invoice/receipt sources and route into clean/ vs exception_samples/."""
    settings = cfg.get("settings", {})
    paths = cfg.get("paths", {})
    raw_dir = Path(paths.get("raw_dir", "data/raw"))
    proc_dir = Path(paths.get("processed_dir", "data/processed")) / "packing_list"
    proc_img_dir = proc_dir / "images"
    proc_img_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    reject_logger = RejectLogger(reports_dir / "rejected_log.csv")
    blacklist = cfg.get("blacklist_keywords", [])

    clean_min_blur = float(settings.get("packing_clean_min_blur", 40.0))
    exc_min_blur = float(settings.get("packing_exception_min_blur", 10.0))

    pl_sources: list[tuple[str, dict[str, Any], str]] = []
    for sk, sc in cfg.get("sources", {}).items():
        if sc.get("group") == "packing_list":
            pl_sources.append((sk, sc, "public"))

    syn_pl_jsonl = raw_dir / "synthetic_sku" / "packing_list" / "samples.jsonl"
    if syn_pl_jsonl.exists():
        pl_sources.append(
            (
                "synthetic_sku",
                {"domain": "synthetic_sku", "label_quality": "verified", "max_samples": None},
                "synthetic",
            )
        )

    records_out: list[dict[str, Any]] = []
    raw_seen = 0
    rejected = 0

    for source_key, src_cfg, data_source in pl_sources:
        max_samples = None if full else src_cfg.get("max_samples")
        rows: list[dict[str, Any]] = []

        if source_key == "synthetic_sku":
            for line in syn_pl_jsonl.read_text(encoding="utf-8").splitlines():
                rows.append(json.loads(line))
        else:
            src_dir = raw_dir / source_key
            samples_jsonl = src_dir / "samples.jsonl"
            ref_file = src_dir / "source_ref.json"
            if samples_jsonl.exists():
                for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
                    rows.append(json.loads(line))
            elif ref_file.exists():
                ref = json.loads(ref_file.read_text(encoding="utf-8"))
                cache_root = Path(ref["local_path"])
                if cache_root.exists():
                    for img_p in cache_root.rglob("*"):
                        if img_p.is_file() and img_p.suffix.lower() in IMAGE_EXTS:
                            txt_p = img_p.with_suffix(".txt")
                            raw_txt = txt_p.read_text(encoding="utf-8", errors="ignore") if txt_p.exists() else ""
                            rows.append(
                                {
                                    "image_path": str(img_p),
                                    "raw_text": raw_txt,
                                    "label_quality": src_cfg.get("label_quality", "verified"),
                                    "domain": src_cfg.get("domain", "public"),
                                }
                            )

        kept_src = 0
        for idx, row in enumerate(rows):
            if max_samples is not None and kept_src >= int(max_samples):
                break
            raw_seen += 1
            item_id = f"{source_key}_{idx:06d}"
            img_path = Path(row["image_path"])

            raw_text = str(row.get("raw_text", ""))
            if is_blacklisted(raw_text, blacklist) or is_blacklisted(str(img_path), blacklist):
                reject_logger.log(source_key, item_id, "BLACKLIST_CONTAINER", str(img_path.name))
                rejected += 1
                continue

            out_img = proc_img_dir / f"{item_id}.jpg"
            metrics, err = inspect_and_normalize_image(img_path, out_img)
            if err or metrics is None:
                if out_img.exists():
                    out_img.unlink(missing_ok=True)
                reject_logger.log(source_key, item_id, err or "ERR_CORRUPT_IMAGE", str(img_path))
                rejected += 1
                continue

            if metrics.blur_score < exc_min_blur:
                out_img.unlink(missing_ok=True)
                reject_logger.log(source_key, item_id, "ERR_TOO_BLURRY", f"blur={metrics.blur_score:.2f}")
                rejected += 1
                continue

            items, target_qty = _extract_qty_and_items(row)
            bucket = "clean" if (metrics.blur_score >= clean_min_blur and target_qty > 0) else "exception_samples"

            records_out.append(
                {
                    "id": item_id,
                    "source": source_key,
                    "domain": row.get("domain", src_cfg.get("domain", "public")),
                    "data_source": data_source,
                    "label_quality": row.get("label_quality", src_cfg.get("label_quality", "verified")),
                    "bucket": bucket,
                    "image_path": str(out_img),
                    "md5": metrics.md5,
                    "phash": metrics.phash,
                    "blur_score": metrics.blur_score,
                    "brightness": metrics.brightness,
                    "items": items,
                    "target_qty": target_qty,
                    "group_hint": f"{source_key}:{img_path.stem}",
                }
            )
            kept_src += 1

    with (proc_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info("Packing List clean complete: raw=%d, kept=%d, rejected=%d", raw_seen, len(records_out), rejected)
    return records_out
