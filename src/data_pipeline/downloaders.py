"""3-Tier Full-Auto Data Downloaders (HF Zero-Auth, Kaggle Anonymous, Roboflow SDK, Synthetic)."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.data_pipeline.config import (
    check_disk_space,
    get_env_key,
    logger,
    retry_with_backoff,
)


def _dir_stats(path: Path) -> tuple[int, float]:
    """Return (file_count, total_size_mb) under path."""
    if not path.exists():
        return 0, 0.0
    count = 0
    total_bytes = 0
    for p in path.rglob("*"):
        if p.is_file() and p.name != ".download_done.json":
            count += 1
            total_bytes += p.stat().st_size
    return count, round(total_bytes / (1024 * 1024), 3)


def _write_done_marker(
    source_dir: Path,
    source_key: str,
    status: str,
    file_count: int,
    size_mb: float,
    extra: dict[str, Any] | None = None,
) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "source_key": source_key,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "file_count": file_count,
        "size_mb": size_mb,
    }
    if extra:
        payload.update(extra)
    (source_dir / ".download_done.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _read_done_marker(source_dir: Path) -> dict[str, Any] | None:
    marker = source_dir / ".download_done.json"
    if marker.exists():
        try:
            return json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _save_pil_image(img_obj: Any, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if isinstance(img_obj, Image.Image):
            img_obj.convert("RGB").save(dst, format="JPEG", quality=95)
            return True
        if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"]:
            from io import BytesIO

            with Image.open(BytesIO(img_obj["bytes"])) as im:
                im.convert("RGB").save(dst, format="JPEG", quality=95)
            return True
        if isinstance(img_obj, (str, Path)) and Path(img_obj).exists():
            with Image.open(img_obj) as im:
                im.convert("RGB").save(dst, format="JPEG", quality=95)
            return True
    except Exception:
        return False
    return False


def _download_hf_source(
    source_key: str,
    src_cfg: dict[str, Any],
    source_dir: Path,
    max_samples: int | None,
    max_retries: int,
    retry_base: float,
) -> dict[str, Any]:
    """Download Hugging Face dataset via streaming, with snapshot_download fallback."""
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    repo_id = src_cfg["repo_id"]
    hf_token = get_env_key("HF_TOKEN")
    images_dir = source_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    samples_path = source_dir / "samples.jsonl"

    @retry_with_backoff(max_retries=max_retries, base_delay=retry_base)
    def _try_streaming() -> int:
        ds = None
        for split_name in ("train", "validation", "test"):
            try:
                ds = load_dataset(
                    repo_id,
                    split=split_name,
                    streaming=True,
                    token=hf_token,
                )
                break
            except Exception:
                continue
        if ds is None:
            ds = load_dataset(repo_id, streaming=True, token=hf_token)
            if isinstance(ds, dict):
                ds = next(iter(ds.values()))

        saved = 0
        with samples_path.open("w", encoding="utf-8") as fout:
            for idx, row in enumerate(ds):
                if max_samples is not None and saved >= max_samples:
                    break
                # Special filter for Voxel51 batch_1 if batch metadata exists
                if src_cfg.get("batch_filter") == "batch_1":
                    batch_val = str(row.get("batch", row.get("split", ""))).lower()
                    if batch_val and "batch_1" not in batch_val and "1" not in batch_val:
                        continue

                img_obj = None
                for img_col in ("image", "img", "document_image", "page_image"):
                    if img_col in row and row[img_col] is not None:
                        img_obj = row[img_col]
                        break
                if img_obj is None:
                    continue

                img_path = images_dir / f"{source_key}_{idx:06d}.jpg"
                if not _save_pil_image(img_obj, img_path):
                    continue

                record: dict[str, Any] = {
                    "id": f"{source_key}_{idx:06d}",
                    "source": source_key,
                    "domain": src_cfg.get("domain", "public"),
                    "data_source": "public",
                    "license": src_cfg.get("license", "unknown"),
                    "label_quality": src_cfg.get("label_quality", "verified"),
                    "image_path": str(img_path),
                }
                for k, v in row.items():
                    if k in ("image", "img", "document_image", "page_image"):
                        continue
                    try:
                        json.dumps(v)
                        record[k] = v
                    except TypeError:
                        record[k] = str(v)

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                saved += 1
        return saved

    try:
        count = _try_streaming()
        if count > 0:
            fc, smb = _dir_stats(source_dir)
            _write_done_marker(source_dir, source_key, "SUCCESS", fc, smb)
            return {
                "source_key": source_key,
                "status": "SUCCESS",
                "file_count": fc,
                "size_mb": smb,
                "reason": f"Streamed {count} samples from {repo_id}",
            }
    except Exception as stream_err:
        logger.warning("Streaming failed for %s (%s), trying snapshot_download fallback...", repo_id, stream_err)

    # Fallback: snapshot_download
    try:
        snap_dir = source_dir / "snapshot"

        @retry_with_backoff(max_retries=max_retries, base_delay=retry_base)
        def _try_snapshot() -> str:
            return snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(snap_dir),
                token=hf_token,
            )

        _try_snapshot()
        fc, smb = _dir_stats(source_dir)
        _write_done_marker(source_dir, source_key, "SUCCESS", fc, smb, {"fallback": "snapshot_download"})
        return {
            "source_key": source_key,
            "status": "SUCCESS",
            "file_count": fc,
            "size_mb": smb,
            "reason": f"Downloaded snapshot fallback for {repo_id}",
        }
    except Exception as snap_err:
        return {
            "source_key": source_key,
            "status": "FAILED",
            "file_count": 0,
            "size_mb": 0.0,
            "reason": f"HF download failed: {snap_err}",
        }


def _download_kaggle_source(
    source_key: str,
    src_cfg: dict[str, Any],
    source_dir: Path,
    kaggle_cache_dir: Path,
    max_retries: int,
    retry_base: float,
) -> dict[str, Any]:
    """Download Kaggle dataset anonymously via kagglehub, with KAGGLE_API_TOKEN fallback."""
    import kagglehub

    slug = src_cfg["slug"]
    kaggle_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(kaggle_cache_dir.resolve())

    @retry_with_backoff(max_retries=max_retries, base_delay=retry_base)
    def _fetch() -> str:
        return kagglehub.dataset_download(slug)

    local_path: str | None = None
    try:
        local_path = _fetch()
    except Exception as anon_err:
        err_str = str(anon_err).lower()
        needs_auth = any(tok in err_str for tok in ("401", "403", "unauthorized", "consent", "forbidden", "credential"))
        kaggle_token = get_env_key("KAGGLE_API_TOKEN")
        if needs_auth and kaggle_token:
            logger.info("Anonymous Kaggle failed for %s; retrying with KAGGLE_API_TOKEN...", slug)
            os.environ["KAGGLE_API_TOKEN"] = kaggle_token
            if ":" in kaggle_token:
                user, key = kaggle_token.split(":", 1)
                os.environ["KAGGLE_USERNAME"] = user
                os.environ["KAGGLE_KEY"] = key
            try:
                local_path = _fetch()
            except Exception as auth_err:
                return {
                    "source_key": source_key,
                    "status": "SKIPPED_NEEDS_TOKEN_OR_CONSENT",
                    "file_count": 0,
                    "size_mb": 0.0,
                    "reason": f"Kaggle auth/consent required: {auth_err}",
                }
        elif needs_auth:
            return {
                "source_key": source_key,
                "status": "SKIPPED_NEEDS_TOKEN_OR_CONSENT",
                "file_count": 0,
                "size_mb": 0.0,
                "reason": f"Anonymous Kaggle requires token or consent: {anon_err}",
            }
        else:
            return {
                "source_key": source_key,
                "status": "FAILED",
                "file_count": 0,
                "size_mb": 0.0,
                "reason": f"Kaggle download failed: {anon_err}",
            }

    assert local_path is not None
    cache_path = Path(local_path)
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "source_ref.json").write_text(
        json.dumps({"slug": slug, "local_path": str(cache_path)}, indent=2),
        encoding="utf-8",
    )
    fc, smb = _dir_stats(cache_path)
    _write_done_marker(source_dir, source_key, "SUCCESS", fc, smb, {"cache_path": str(cache_path)})
    return {
        "source_key": source_key,
        "status": "SUCCESS",
        "file_count": fc,
        "size_mb": smb,
        "reason": f"Downloaded via kagglehub to {cache_path}",
    }


def _select_best_roboflow_version(versions: list[Any]) -> Any:
    """Pick latest available Roboflow version, preferring unaugmented/minimal augmentation."""
    if not versions:
        raise ValueError("No versions available for Roboflow project.")

    def _sort_key(v: Any) -> tuple[int, int]:
        aug = getattr(v, "augmentation", None)
        is_unaug = 1 if (aug is None or aug == {} or str(aug).lower() in ("none", "{}")) else 0
        ver_num = int(getattr(v, "version", 0) or 0)
        return (is_unaug, ver_num)

    return sorted(versions, key=_sort_key, reverse=True)[0]


def _download_roboflow_source(
    source_key: str,
    src_cfg: dict[str, Any],
    source_dir: Path,
    max_retries: int,
    retry_base: float,
) -> dict[str, Any]:
    """Download Roboflow dataset dynamically selecting the latest available version."""
    api_key = get_env_key("ROBOFLOW_API_KEY")
    if not api_key:
        return {
            "source_key": source_key,
            "status": "SKIPPED_NEEDS_KEY",
            "file_count": 0,
            "size_mb": 0.0,
            "reason": "Missing ROBOFLOW_API_KEY in .env (get it from Roboflow Settings -> API Key).",
        }

    from roboflow import Roboflow

    workspace = src_cfg["workspace"]
    project_slug = src_cfg["project"]

    @retry_with_backoff(max_retries=max_retries, base_delay=retry_base)
    def _fetch() -> Any:
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(workspace).project(project_slug)
        versions = project.versions()
        best_ver = _select_best_roboflow_version(versions)
        return best_ver.download("yolov8", location=str(source_dir), overwrite=True)

    try:
        _fetch()
        fc, smb = _dir_stats(source_dir)
        _write_done_marker(source_dir, source_key, "SUCCESS", fc, smb)
        return {
            "source_key": source_key,
            "status": "SUCCESS",
            "file_count": fc,
            "size_mb": smb,
            "reason": f"Downloaded Roboflow {workspace}/{project_slug} (yolov8)",
        }
    except Exception as exc:
        return {
            "source_key": source_key,
            "status": "FAILED",
            "file_count": 0,
            "size_mb": 0.0,
            "reason": f"Roboflow download failed: {exc}",
        }


def _generate_synthetic_gap_filler(
    raw_dir: Path,
    det_count: int = 120,
    ocr_count: int = 200,
    packing_count: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate Tier 3 synthetic warehouse SKU & dual-class carton+label data in an isolated branch."""
    rng = random.Random(seed)
    syn_dir = raw_dir / "synthetic_sku"
    det_img_dir = syn_dir / "det" / "images"
    det_lbl_dir = syn_dir / "det" / "labels"
    ocr_img_dir = syn_dir / "ocr" / "images"
    pl_img_dir = syn_dir / "packing_list" / "images"

    for d in (det_img_dir, det_lbl_dir, ocr_img_dir, pl_img_dir):
        d.mkdir(parents=True, exist_ok=True)

    sku_codes = [
        "THUNG_X", "THUNG_Y", "THUNG_Z", "SKU_101", "SKU_204", "SKU_309",
        "MA_LO_A1", "MA_LO_B2", "KHO_HN_01", "KHO_HCM_02", "PKG_8821", "BOX_4409",
    ]
    font = ImageFont.load_default()

    # 1. Dual-class Detection (0: carton_box, 1: box_label)
    for i in range(det_count):
        w, h = 640, 480
        bg_tone = rng.randint(180, 230)
        img = Image.new("RGB", (w, h), (bg_tone, bg_tone - 5, bg_tone - 10))
        draw = ImageDraw.Draw(img)

        # Draw 1-2 cartons
        yolo_lines: list[str] = []
        n_boxes = rng.randint(1, 2)
        for b in range(n_boxes):
            bw = rng.randint(160, 260)
            bh = rng.randint(140, 220)
            bx1 = rng.randint(20, w - bw - 20)
            by1 = rng.randint(20, h - bh - 20)
            bx2, by2 = bx1 + bw, by1 + bh
            carton_color = (rng.randint(170, 210), rng.randint(130, 165), rng.randint(85, 115))
            draw.rectangle([bx1, by1, bx2, by2], fill=carton_color, outline=(90, 65, 40), width=3)

            # Label inside carton
            lw = rng.randint(70, min(120, bw - 20))
            lh = rng.randint(36, min(60, bh - 20))
            lx1 = bx1 + rng.randint(10, max(11, bw - lw - 10))
            ly1 = by1 + rng.randint(10, max(11, bh - lh - 10))
            lx2, ly2 = lx1 + lw, ly1 + lh
            draw.rectangle([lx1, ly1, lx2, ly2], fill=(250, 250, 245), outline=(40, 40, 40), width=2)
            code = rng.choice(sku_codes)
            draw.text((lx1 + 6, ly1 + 10), code, fill=(15, 15, 15), font=font)

            cx = ((bx1 + bx2) / 2.0) / w
            cy = ((by1 + by2) / 2.0) / h
            nw = (bx2 - bx1) / w
            nh = (by2 - by1) / h
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            lcx = ((lx1 + lx2) / 2.0) / w
            lcy = ((ly1 + ly2) / 2.0) / h
            lnw = (lx2 - lx1) / w
            lnh = (ly2 - ly1) / h
            yolo_lines.append(f"1 {lcx:.6f} {lcy:.6f} {lnw:.6f} {lnh:.6f}")

        img_path = det_img_dir / f"syn_det_{i:04d}.jpg"
        lbl_path = det_lbl_dir / f"syn_det_{i:04d}.txt"
        img.save(img_path, format="JPEG", quality=92)
        lbl_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    # 2. OCR crops
    ocr_records: list[str] = []
    for i in range(ocr_count):
        code = f"{rng.choice(sku_codes)}-{rng.randint(10, 99)}"
        img = Image.new("RGB", (220, 64), (rng.randint(235, 252), rng.randint(235, 252), rng.randint(235, 252)))
        draw = ImageDraw.Draw(img)
        draw.text((14, 22), code, fill=(10, 10, 10), font=font)
        img_path = ocr_img_dir / f"syn_ocr_{i:04d}.jpg"
        img.save(img_path, format="JPEG", quality=92)
        ocr_records.append(f"{img_path}\t{code}")
    (syn_dir / "ocr" / "labels.tsv").write_text("\n".join(ocr_records) + "\n", encoding="utf-8")

    # 3. Packing List samples
    pl_path = syn_dir / "packing_list" / "samples.jsonl"
    with pl_path.open("w", encoding="utf-8") as f:
        for i in range(packing_count):
            qty = rng.randint(2, 50)
            sku = rng.choice(sku_codes)
            img = Image.new("RGB", (600, 400), (248, 248, 248))
            draw = ImageDraw.Draw(img)
            draw.text((30, 30), f"PACKING LIST #{1000 + i}", fill=(0, 0, 0), font=font)
            draw.text((30, 80), f"ITEM: {sku}   QTY: {qty}   UM: BOX", fill=(20, 20, 20), font=font)
            img_file = pl_img_dir / f"syn_pl_{i:04d}.jpg"
            img.save(img_file, format="JPEG", quality=92)
            rec = {
                "id": f"syn_pl_{i:04d}",
                "source": "synthetic_sku",
                "domain": "synthetic_sku",
                "data_source": "synthetic",
                "license": "Synthetic-Internal",
                "label_quality": "verified",
                "image_path": str(img_file),
                "items": [{"description": sku, "qty": qty, "um": "BOX"}],
                "target_qty": qty,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    fc, smb = _dir_stats(syn_dir)
    _write_done_marker(syn_dir, "synthetic_sku", "SUCCESS", fc, smb)
    return {
        "source_key": "synthetic_sku",
        "status": "SUCCESS",
        "file_count": fc,
        "size_mb": smb,
        "reason": f"Generated synthetic gap-filler ({det_count} det, {ocr_count} ocr, {packing_count} packing_list)",
    }


def run_downloads(
    cfg: dict[str, Any],
    full: bool = False,
    force_download: bool = False,
    only_sources: set[str] | None = None,
) -> dict[str, Any]:
    """Execute 3-tier auto-download pipeline and write download_status.json & licenses_manifest.json."""
    settings = cfg.get("settings", {})
    paths = cfg.get("paths", {})
    raw_dir = Path(paths.get("raw_dir", "data/raw"))
    kaggle_cache_dir = Path(paths.get("kaggle_cache_dir", "data/raw/_kaggle_cache"))
    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    min_free_gb = float(settings.get("min_free_gb", 5.0))
    free_gb = check_disk_space(raw_dir, min_free_gb=min_free_gb)
    logger.info("Disk space check OK: %.2f GB free (min %.2f GB).", free_gb, min_free_gb)

    max_retries = int(settings.get("max_retries", 3))
    retry_base = float(settings.get("retry_backoff_base", 2.0))
    enable_optional_barcode = bool(settings.get("enable_optional_barcode", False))

    results: dict[str, dict[str, Any]] = {}
    licenses: dict[str, dict[str, Any]] = {}
    rf_key_warned = False

    for source_key, src_cfg in cfg.get("sources", {}).items():
        if only_sources and source_key not in only_sources:
            continue
        if src_cfg.get("group") == "det_optional" and not enable_optional_barcode:
            results[source_key] = {
                "source_key": source_key,
                "status": "SKIPPED_OPTIONAL_DISABLED",
                "file_count": 0,
                "size_mb": 0.0,
                "reason": "enable_optional_barcode is false in YAML",
            }
            continue

        source_dir = raw_dir / source_key
        licenses[source_key] = {
            "tier": src_cfg.get("tier"),
            "group": src_cfg.get("group"),
            "license": src_cfg.get("license", "unknown"),
            "repo_or_slug": src_cfg.get("repo_id") or src_cfg.get("slug") or f"{src_cfg.get('workspace')}/{src_cfg.get('project')}",
        }

        if not force_download:
            done = _read_done_marker(source_dir)
            if done and done.get("status") == "SUCCESS":
                logger.info("[CACHE] Skipping %s (already downloaded).", source_key)
                results[source_key] = {
                    "source_key": source_key,
                    "status": "SUCCESS",
                    "file_count": done.get("file_count", 0),
                    "size_mb": done.get("size_mb", 0.0),
                    "reason": "Cached (.download_done.json present)",
                }
                continue

        max_samples = None if full else src_cfg.get("max_samples")
        tier = src_cfg.get("tier")
        logger.info("Downloading %s (tier=%s, max_samples=%s)...", source_key, tier, max_samples)

        if tier == "hf":
            res = _download_hf_source(source_key, src_cfg, source_dir, max_samples, max_retries, retry_base)
        elif tier == "kaggle":
            res = _download_kaggle_source(source_key, src_cfg, source_dir, kaggle_cache_dir, max_retries, retry_base)
        elif tier == "roboflow":
            res = _download_roboflow_source(source_key, src_cfg, source_dir, max_retries, retry_base)
            if res["status"] == "SKIPPED_NEEDS_KEY" and not rf_key_warned:
                logger.warning(
                    "ROBOFLOW_API_KEY not found in .env. Get your key at Roboflow Settings -> API Key and add it to .env. Continuing with Kaggle + HF sources."
                )
                rf_key_warned = True
        else:
            res = {
                "source_key": source_key,
                "status": "FAILED",
                "file_count": 0,
                "size_mb": 0.0,
                "reason": f"Unknown tier: {tier}",
            }

        results[source_key] = res
        logger.info(" -> %s: %s (%s)", source_key, res["status"], res["reason"])

    if settings.get("auto_fill_synthetic", True) and (not only_sources or "synthetic_sku" in only_sources):
        syn_dir = raw_dir / "synthetic_sku"
        if not force_download and _read_done_marker(syn_dir):
            done = _read_done_marker(syn_dir) or {}
            results["synthetic_sku"] = {
                "source_key": "synthetic_sku",
                "status": "SUCCESS",
                "file_count": done.get("file_count", 0),
                "size_mb": done.get("size_mb", 0.0),
                "reason": "Cached (.download_done.json present)",
            }
        else:
            results["synthetic_sku"] = _generate_synthetic_gap_filler(
                raw_dir,
                det_count=int(settings.get("synthetic_det_samples", 120)),
                ocr_count=int(settings.get("synthetic_ocr_samples", 200)),
                packing_count=int(settings.get("synthetic_packing_samples", 40)),
                seed=int(settings.get("random_seed", 42)),
            )
        licenses["synthetic_sku"] = {
            "tier": "synthetic",
            "group": "det,ocr,packing_list",
            "license": "Synthetic-Internal",
            "repo_or_slug": "local_generator",
        }

    (reports_dir / "download_status.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "licenses_manifest.json").write_text(
        json.dumps(licenses, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results
