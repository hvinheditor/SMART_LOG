"""Clean and normalize OCR text recognition datasets."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.data_pipeline.config import RejectLogger, is_blacklisted, logger
from src.data_pipeline.quality_metrics import inspect_and_normalize_image

CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def normalize_ocr_text(text: str, mode: str, charset: str, max_len: int = 32) -> str:
    """Clean control chars and normalize text according to mode ('ascii_upper' or 'keep_vi_diacritics')."""
    cleaned = CONTROL_CHAR_RE.sub(" ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if mode == "ascii_upper":
        cleaned = cleaned.upper()
        allowed = set(charset)
        cleaned = "".join(ch for ch in cleaned if ch in allowed)
    return cleaned[:max_len].strip()


def clean_ocr_datasets(cfg: dict[str, Any], full: bool = False) -> list[dict[str, Any]]:
    """Clean OCR sources, deduplicate by (pHash, text), and save intermediate manifest + charset.txt."""
    settings = cfg.get("settings", {})
    paths = cfg.get("paths", {})
    raw_dir = Path(paths.get("raw_dir", "data/raw"))
    proc_dir = Path(paths.get("processed_dir", "data/processed")) / "ocr"
    proc_img_dir = proc_dir / "images"
    proc_img_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    reject_logger = RejectLogger(reports_dir / "rejected_log.csv")
    blacklist = cfg.get("blacklist_keywords", [])
    charset = cfg.get("ocr_charset", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_-./")
    max_len = int(cfg.get("ocr_max_length", 32))

    records_out: list[dict[str, Any]] = []
    seen_phash_text: set[tuple[str, str]] = set()
    raw_seen = 0
    rejected = 0

    ocr_sources: list[tuple[str, dict[str, Any], str]] = []
    for sk, sc in cfg.get("sources", {}).items():
        if sc.get("group") == "ocr":
            ocr_sources.append((sk, sc, "public"))

    syn_ocr_tsv = raw_dir / "synthetic_sku" / "ocr" / "labels.tsv"
    if syn_ocr_tsv.exists():
        ocr_sources.append(
            (
                "synthetic_sku",
                {"text_mode": "ascii_upper", "domain": "synthetic_sku", "max_samples": None},
                "synthetic",
            )
        )

    for source_key, src_cfg, data_source in ocr_sources:
        max_samples = None if full else src_cfg.get("max_samples")
        mode = src_cfg.get("text_mode", "ascii_upper")
        items: list[tuple[Path, str]] = []

        if source_key == "synthetic_sku":
            for line in syn_ocr_tsv.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    items.append((Path(parts[0]), parts[1]))
        else:
            src_dir = raw_dir / source_key
            samples_jsonl = src_dir / "samples.jsonl"
            if samples_jsonl.exists():
                for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    text = str(row.get("text") or row.get("label") or row.get("transcription") or "")
                    items.append((Path(row["image_path"]), text))
            else:
                # Snapshot fallback (labels.txt / labels.json)
                snap_dir = src_dir / "snapshot"
                if snap_dir.exists():
                    for txt_file in snap_dir.rglob("labels.txt"):
                        for line in txt_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                            parts = line.strip().split("\t", 1)
                            if len(parts) == 2:
                                img_p = txt_file.parent / parts[0]
                                if img_p.exists():
                                    items.append((img_p, parts[1]))

        kept_src = 0
        for idx, (img_path, raw_text) in enumerate(items):
            if max_samples is not None and kept_src >= int(max_samples):
                break
            raw_seen += 1
            item_id = f"{source_key}_{idx:06d}"

            if is_blacklisted(raw_text, blacklist) or is_blacklisted(str(img_path), blacklist):
                reject_logger.log(source_key, item_id, "BLACKLIST_CONTAINER", raw_text[:80])
                rejected += 1
                continue

            norm_text = normalize_ocr_text(raw_text, mode=mode, charset=charset, max_len=max_len)
            if not norm_text:
                reject_logger.log(source_key, item_id, "ERR_EMPTY_LABEL", "Empty text after normalization")
                rejected += 1
                continue

            out_img = proc_img_dir / f"{item_id}.jpg"
            metrics, err = inspect_and_normalize_image(img_path, out_img, min_side=8, max_aspect_ratio=30.0)
            if err or metrics is None:
                if out_img.exists():
                    out_img.unlink(missing_ok=True)
                reject_logger.log(source_key, item_id, err or "ERR_CORRUPT_IMAGE", str(img_path))
                rejected += 1
                continue

            dedup_key = (metrics.phash, norm_text)
            if dedup_key in seen_phash_text:
                out_img.unlink(missing_ok=True)
                reject_logger.log(source_key, item_id, "ERR_DUPLICATE_OCR", norm_text)
                rejected += 1
                continue
            seen_phash_text.add(dedup_key)

            records_out.append(
                {
                    "id": item_id,
                    "source": source_key,
                    "domain": src_cfg.get("domain", "public"),
                    "data_source": data_source,
                    "image_path": str(out_img),
                    "text": norm_text,
                    "md5": metrics.md5,
                    "phash": metrics.phash,
                    "blur_score": metrics.blur_score,
                    "group_hint": f"{source_key}:{item_id}",
                }
            )
            kept_src += 1

    (proc_dir / "charset.txt").write_text("\n".join(list(charset)) + "\n", encoding="utf-8")
    with (proc_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info("OCR clean complete: raw=%d, kept=%d, rejected=%d", raw_seen, len(records_out), rejected)
    return records_out
