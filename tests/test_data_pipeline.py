"""Unit tests DT-01 .. DT-12 for src/data_pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.data_pipeline.clean_det import _clean_bboxes, clean_detection_datasets
from src.data_pipeline.clean_ocr import normalize_ocr_text
from src.data_pipeline.clean_packing_list import clean_packing_list_datasets
from src.data_pipeline.config import check_disk_space, is_blacklisted
from src.data_pipeline.downloaders import run_downloads
from src.data_pipeline.quality_metrics import inspect_and_normalize_image
from src.data_pipeline.split_datasets import deduplicate_and_group, group_safe_split, run_splits


def _make_textured_image(path: Path, size: tuple[int, int] = (200, 200), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


def test_dt01_image_quality_filters(tmp_path: Path) -> None:
    """DT-01: Reject corrupt, blank, and bad-dimension images."""
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not_an_image")
    _, err_c = inspect_and_normalize_image(corrupt)
    assert err_c == "ERR_CORRUPT_IMAGE"

    blank = tmp_path / "blank.jpg"
    Image.new("RGB", (100, 100), (128, 128, 128)).save(blank)
    _, err_b = inspect_and_normalize_image(blank)
    assert err_b == "ERR_BLANK_IMAGE"

    tiny = tmp_path / "tiny.jpg"
    Image.new("RGB", (8, 8), (100, 100, 100)).save(tiny)
    _, err_t = inspect_and_normalize_image(tiny)
    assert err_t == "ERR_BAD_DIMENSIONS"


def test_dt02_blacklist_container() -> None:
    """DT-02: Blacklist keywords match container/vessel/iso6346."""
    kws = ["container", "shipping-container", "iso6346", "vessel", "chassis"]
    assert is_blacklisted("ISO6346_shipping-container_01.jpg", kws) is True
    assert is_blacklisted("cardboard_carton_box_01.jpg", kws) is False


def test_dt03_bbox_cleaning() -> None:
    """DT-03: Clip to [0,1], drop NaN/tiny, dedup IoU > 0.95."""
    boxes = [
        (0, 0.5, 0.5, 0.4, 0.4),
        (0, 0.5, 0.5, 0.401, 0.401),  # duplicate IoU > 0.95
        (0, float("nan"), 0.5, 0.2, 0.2),  # NaN
        (0, 0.1, 0.1, 0.001, 0.001),  # tiny
        (1, 0.95, 0.95, 0.3, 0.3),  # clipped to [0,1]
    ]
    cleaned = _clean_bboxes(boxes, img_w=640, img_h=480, min_px=6, min_area_ratio=0.0005, iou_thresh=0.95)
    assert len(cleaned) == 2
    assert cleaned[0][0] == 0
    assert cleaned[1][0] == 1
    assert 0.0 <= cleaned[1][1] <= 1.0 and 0.0 <= cleaned[1][2] <= 1.0


def test_dt04_empty_background_cap(tmp_path: Path) -> None:
    """DT-04: Cap empty background detection images to <= 5%."""
    raw_dir = tmp_path / "raw"
    det_img = raw_dir / "synthetic_sku" / "det" / "images"
    det_lbl = raw_dir / "synthetic_sku" / "det" / "labels"
    det_img.mkdir(parents=True)
    det_lbl.mkdir(parents=True)

    for i in range(20):
        _make_textured_image(det_img / f"pos_{i}.jpg", seed=i)
        (det_lbl / f"pos_{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    for i in range(10):
        _make_textured_image(det_img / f"empty_{i}.jpg", seed=100 + i)
        (det_lbl / f"empty_{i}.txt").write_text("", encoding="utf-8")

    cfg = {
        "settings": {"det_max_empty_bg_ratio": 0.05},
        "paths": {"raw_dir": str(raw_dir), "processed_dir": str(tmp_path / "proc"), "reports_dir": str(tmp_path / "rep")},
        "blacklist_keywords": ["container"],
        "sources": {},
    }
    kept = clean_detection_datasets(cfg)
    empty_kept = [r for r in kept if r["box_count"] == 0]
    assert len(empty_kept) <= 1


def test_dt05_ocr_normalization() -> None:
    """DT-05: OCR normalization strips control chars and respects mode & max_len."""
    charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_-./"
    assert normalize_ocr_text("  sku_101\x00\n ", "ascii_upper", charset, 32) == "SKU_101"
    assert normalize_ocr_text("Hóa đơn\t số 1", "keep_vi_diacritics", charset, 32) == "Hóa đơn số 1"


def test_dt06_packing_list_routing(tmp_path: Path) -> None:
    """DT-06: Route sharp+qty>0 to clean/, blurry/missing-qty to exception_samples/."""
    raw_dir = tmp_path / "raw"
    pl_dir = raw_dir / "synthetic_sku" / "packing_list"
    img_dir = pl_dir / "images"
    img_dir.mkdir(parents=True)

    sharp_p = img_dir / "sharp.jpg"
    _make_textured_image(sharp_p, seed=1)

    # Low-blur but non-blank image
    blur_arr = np.linspace(50, 200, 200 * 200, dtype=np.uint8).reshape(200, 200)
    blur_rgb = np.stack([blur_arr] * 3, axis=-1)
    blur_p = img_dir / "blur.jpg"
    Image.fromarray(blur_rgb, mode="RGB").save(blur_p)

    rows = [
        {"image_path": str(sharp_p), "items": [{"description": "A", "qty": 5, "um": "BOX"}], "target_qty": 5},
        {"image_path": str(sharp_p), "items": [], "target_qty": 0},  # missing qty -> exception_samples
        {"image_path": str(blur_p), "items": [{"description": "B", "qty": 2, "um": "BOX"}], "target_qty": 2},
    ]
    (pl_dir / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "settings": {"packing_clean_min_blur": 40.0, "packing_exception_min_blur": 0.0},
        "paths": {"raw_dir": str(raw_dir), "processed_dir": str(tmp_path / "proc"), "reports_dir": str(tmp_path / "rep")},
        "blacklist_keywords": ["container"],
        "sources": {},
    }
    recs = clean_packing_list_datasets(cfg)
    assert recs[0]["bucket"] == "clean"
    assert recs[1]["bucket"] == "exception_samples"
    assert recs[2]["bucket"] == "exception_samples"


def test_dt07_dedup_md5_and_phash() -> None:
    """DT-07: Exact MD5 and pHash <= 4 duplicates are removed."""
    recs = [
        {"id": "1", "source": "s", "md5": "aaa", "phash": "0000000000000000", "group_hint": "g1"},
        {"id": "2", "source": "s", "md5": "aaa", "phash": "ffffffffffffffff", "group_hint": "g2"},  # dup MD5
        {"id": "3", "source": "s", "md5": "bbb", "phash": "0000000000000001", "group_hint": "g3"},  # hamming 1
        {"id": "4", "source": "s", "md5": "ccc", "phash": "ffff0000ffff0000", "group_hint": "g4"},  # distinct
    ]
    out = deduplicate_and_group(recs, exact_phash_max=4, group_phash_max=8)
    assert [r["id"] for r in out] == ["1", "4"]


def test_dt08_group_safe_split_zero_leakage() -> None:
    """DT-08: GroupShuffleSplit keeps shared group_hint in same split with zero leakage."""
    recs = []
    for i in range(20):
        # Pairs share group_hint (like Roboflow .rf. augmentations)
        recs.append(
            {
                "id": f"id_{i}",
                "source": "rf",
                "md5": f"md5_{i}",
                "phash": f"{i:016x}",
                "group_hint": f"base_{i // 2}",
            }
        )
    grouped = deduplicate_and_group(recs, exact_phash_max=0, group_phash_max=0)
    splits = group_safe_split(grouped, seed=42)
    g_tr = {r["group_id"] for r in splits["train"]}
    g_va = {r["group_id"] for r in splits["val"]}
    g_te = {r["group_id"] for r in splits["test"]}
    assert not (g_tr & g_va)
    assert not (g_tr & g_te)
    assert not (g_va & g_te)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 20


def test_dt09_det_three_dataset_exports(tmp_path: Path) -> None:
    """DT-09: Split step exports det_box_only, det_label_only, and det_dataset."""
    proc_det = tmp_path / "proc" / "det"
    proc_det.mkdir(parents=True)
    img_dir = proc_det / "images"
    img_dir.mkdir()
    recs = []
    for i in range(10):
        p = img_dir / f"im_{i}.jpg"
        _make_textured_image(p, seed=200 + i)
        recs.append(
            {
                "id": f"im_{i}",
                "source": "syn",
                "data_source": "synthetic",
                "image_path": str(p),
                "md5": f"m_{i}",
                "phash": f"{(i * 1234567):016x}",
                "group_hint": f"g_{i}",
                "boxes": [[0, 0.5, 0.5, 0.4, 0.4], [1, 0.5, 0.5, 0.1, 0.1]],
            }
        )
    (proc_det / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    cfg = {
        "settings": {"random_seed": 42, "dedup_phash_exact_max": 0, "dedup_phash_group_max": 0},
        "paths": {"processed_dir": str(tmp_path / "proc"), "datasets_dir": str(tmp_path / "ds"), "reports_dir": str(tmp_path / "rep")},
    }
    summary = run_splits(cfg)
    assert (tmp_path / "ds" / "det_box_only" / "data.yaml").exists()
    assert (tmp_path / "ds" / "det_label_only" / "data.yaml").exists()
    assert (tmp_path / "ds" / "det_dataset" / "data.yaml").exists()
    assert summary["det_dataset"]["train"] > 0


def test_dt10_disk_space_guard(tmp_path: Path) -> None:
    """DT-10: Disk space check raises RuntimeError when free GB < min_free_gb."""
    with patch("src.data_pipeline.config.shutil.disk_usage") as mock_du:
        mock_du.return_value = MagicMock(free=2 * (1024 ** 3))
        with pytest.raises(RuntimeError, match="Insufficient disk space"):
            check_disk_space(tmp_path, min_free_gb=5.0)


def test_dt11_kagglehub_auth_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DT-11: Anonymous kagglehub 401/403 falls back to KAGGLE_API_TOKEN or skips gracefully."""
    cfg = {
        "settings": {"min_free_gb": 0.01, "max_retries": 0, "retry_backoff_base": 0.01, "auto_fill_synthetic": False},
        "paths": {"raw_dir": str(tmp_path / "raw"), "kaggle_cache_dir": str(tmp_path / "kcache"), "reports_dir": str(tmp_path / "rep")},
        "sources": {
            "kg_test": {"tier": "kaggle", "slug": "owner/ds", "group": "det", "license": "MIT"}
        },
    }

    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    with patch("kagglehub.dataset_download", side_effect=RuntimeError("401 Unauthorized")):
        res = run_downloads(cfg)
        assert res["kg_test"]["status"] == "SKIPPED_NEEDS_TOKEN_OR_CONSENT"

    # Now provide KAGGLE_API_TOKEN and verify retry succeeds
    monkeypatch.setenv("KAGGLE_API_TOKEN", "user:secret")
    fake_cache = tmp_path / "kcache" / "ds"
    fake_cache.mkdir(parents=True)
    (fake_cache / "sample.txt").write_text("ok", encoding="utf-8")

    calls = {"n": 0}

    def _side_effect(slug: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("403 Forbidden")
        return str(fake_cache)

    with patch("kagglehub.dataset_download", side_effect=_side_effect):
        res2 = run_downloads(cfg, force_download=True)
        assert res2["kg_test"]["status"] == "SUCCESS"
        assert calls["n"] == 2


def test_dt12_idempotent_download_cache(tmp_path: Path) -> None:
    """DT-12: .download_done.json skips re-download unless force_download=True."""
    raw_dir = tmp_path / "raw"
    src_dir = raw_dir / "kg_cached"
    src_dir.mkdir(parents=True)
    (src_dir / ".download_done.json").write_text(
        json.dumps({"source_key": "kg_cached", "status": "SUCCESS", "file_count": 5, "size_mb": 1.2}),
        encoding="utf-8",
    )

    cfg = {
        "settings": {"min_free_gb": 0.01, "max_retries": 0, "auto_fill_synthetic": False},
        "paths": {"raw_dir": str(raw_dir), "kaggle_cache_dir": str(tmp_path / "kcache"), "reports_dir": str(tmp_path / "rep")},
        "sources": {
            "kg_cached": {"tier": "kaggle", "slug": "owner/ds", "group": "det", "license": "MIT"}
        },
    }

    with patch("kagglehub.dataset_download") as mock_dl:
        res = run_downloads(cfg, force_download=False)
        mock_dl.assert_not_called()
        assert res["kg_cached"]["status"] == "SUCCESS"
        assert "Cached" in res["kg_cached"]["reason"]

        fake_cache = tmp_path / "kcache" / "ds"
        fake_cache.mkdir(parents=True)
        mock_dl.return_value = str(fake_cache)
        res_forced = run_downloads(cfg, force_download=True)
        mock_dl.assert_called_once()
        assert res_forced["kg_cached"]["status"] == "SUCCESS"
