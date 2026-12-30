"""Clean and normalize object detection datasets (YOLO .txt and COCO .json) to unified 2-class schema."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from src.data_pipeline.config import RejectLogger, is_blacklisted, logger
from src.data_pipeline.quality_metrics import inspect_and_normalize_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two [cx, cy, w, h] normalized boxes."""
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _clean_bboxes(
    raw_boxes: list[tuple[int, float, float, float, float]],
    img_w: int,
    img_h: int,
    min_px: int = 6,
    min_area_ratio: float = 0.0005,
    iou_thresh: float = 0.95,
) -> list[tuple[int, float, float, float, float]]:
    """Clip boxes to [0,1], drop NaN/empty/tiny boxes, and deduplicate overlapping boxes (IoU > 0.95)."""
    valid: list[tuple[int, float, float, float, float]] = []
    for cls_id, cx, cy, bw, bh in raw_boxes:
        if any(math.isnan(v) or math.isinf(v) for v in (cx, cy, bw, bh)):
            continue
        x1 = max(0.0, min(1.0, cx - bw / 2.0))
        y1 = max(0.0, min(1.0, cy - bh / 2.0))
        x2 = max(0.0, min(1.0, cx + bw / 2.0))
        y2 = max(0.0, min(1.0, cy + bh / 2.0))
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 0.0 or nh <= 0.0:
            continue
        if (nw * img_w) < min_px or (nh * img_h) < min_px:
            continue
        if (nw * nh) < min_area_ratio:
            continue
        ncx = (x1 + x2) / 2.0
        ncy = (y1 + y2) / 2.0

        is_dup = False
        for v_cls, vcx, vcy, vbw, vbh in valid:
            if v_cls == cls_id and _box_iou([ncx, ncy, nw, nh], [vcx, vcy, vbw, vbh]) > iou_thresh:
                is_dup = True
                break
        if not is_dup:
            valid.append((cls_id, ncx, ncy, nw, nh))
    return valid


def _extract_group_hint(filename: str) -> str:
    """Extract Roboflow base name before '.rf.' or stem for group-safe splitting."""
    if ".rf." in filename:
        return filename.split(".rf.", 1)[0]
    return Path(filename).stem


def _resolve_source_root(raw_dir: Path, source_key: str) -> Path | None:
    src_dir = raw_dir / source_key
    ref_file = src_dir / "source_ref.json"
    if ref_file.exists():
        try:
            ref = json.loads(ref_file.read_text(encoding="utf-8"))
            lp = Path(ref["local_path"])
            if lp.exists():
                return lp
        except Exception:
            pass
    if src_dir.exists():
        return src_dir
    return None


def _load_data_yaml_names(root: Path) -> dict[int, str]:
    for yml_path in root.rglob("data.yaml"):
        try:
            data = yaml.safe_load(yml_path.read_text(encoding="utf-8"))
            names = data.get("names")
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
        except Exception:
            continue
    return {}


def _map_class_id(
    orig_id: int,
    orig_names: dict[int, str],
    src_cfg: dict[str, Any],
    blacklist: list[str],
) -> tuple[int | None, bool]:
    """Map source class ID to target class (0=carton_box, 1=box_label) or detect blacklist."""
    name = orig_names.get(orig_id, "").strip()
    if name and is_blacklisted(name, blacklist):
        return None, True

    target_cls = int(src_cfg.get("target_class", 0))
    aliases = [a.lower() for a in src_cfg.get("class_aliases", [])]
    if not orig_names:
        return target_cls, False

    low = name.lower()
    if aliases and any(a in low for a in aliases):
        return target_cls, False
    # If dataset only has 1-3 classes and none are blacklisted, map to target_class
    if len(orig_names) <= 3:
        return target_cls, False
    return None, False


def _collect_coco_records(root: Path, src_cfg: dict[str, Any], blacklist: list[str]) -> list[tuple[Path, list[tuple[int, float, float, float, float]], bool]]:
    records: list[tuple[Path, list[tuple[int, float, float, float, float]], bool]] = []
    for json_path in root.rglob("*.json"):
        if json_path.name in ("source_ref.json", ".download_done.json"):
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            continue

        cat_map = {c["id"]: c.get("name", "") for c in data.get("categories", [])}
        img_map = {im["id"]: im for im in data.get("images", [])}
        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in data.get("annotations", []):
            anns_by_img.setdefault(ann["image_id"], []).append(ann)

        for img_id, im_info in img_map.items():
            file_name = im_info.get("file_name", "")
            img_path = json_path.parent / file_name
            if not img_path.exists():
                candidates = list(root.rglob(Path(file_name).name))
                if not candidates:
                    continue
                img_path = candidates[0]

            w = float(im_info.get("width", 0) or 0)
            h = float(im_info.get("height", 0) or 0)
            if w <= 0 or h <= 0:
                continue

            boxes: list[tuple[int, float, float, float, float]] = []
            hit_blacklist = False
            for ann in anns_by_img.get(img_id, []):
                cat_id = ann.get("category_id")
                mapped, is_bl = _map_class_id(int(cat_id), cat_map, src_cfg, blacklist)
                if is_bl:
                    hit_blacklist = True
                    break
                if mapped is None:
                    continue
                bbox = ann.get("bbox", [])
                if len(bbox) == 4:
                    bx, by, bw, bh = [float(v) for v in bbox]
                    boxes.append((mapped, (bx + bw / 2.0) / w, (by + bh / 2.0) / h, bw / w, bh / h))
            records.append((img_path, boxes, hit_blacklist))
    return records


def clean_detection_datasets(cfg: dict[str, Any], full: bool = False) -> list[dict[str, Any]]:
    """Clean all detection sources and write normalized intermediate records to data/processed/det/."""
    settings = cfg.get("settings", {})
    paths = cfg.get("paths", {})
    raw_dir = Path(paths.get("raw_dir", "data/raw"))
    proc_dir = Path(paths.get("processed_dir", "data/processed")) / "det"
    proc_img_dir = proc_dir / "images"
    proc_lbl_dir = proc_dir / "labels"
    proc_img_dir.mkdir(parents=True, exist_ok=True)
    proc_lbl_dir.mkdir(parents=True, exist_ok=True)

    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    reject_logger = RejectLogger(reports_dir / "rejected_log.csv")
    blacklist = cfg.get("blacklist_keywords", [])

    min_px = int(settings.get("det_min_box_px", 6))
    min_area = float(settings.get("det_min_box_area_ratio", 0.0005))
    iou_thresh = float(settings.get("det_iou_dedup_threshold", 0.95))
    max_empty_ratio = float(settings.get("det_max_empty_bg_ratio", 0.05))
    enable_optional_barcode = bool(settings.get("enable_optional_barcode", False))

    det_sources: list[tuple[str, dict[str, Any], str]] = []
    for sk, sc in cfg.get("sources", {}).items():
        grp = sc.get("group")
        if grp == "det" or (grp == "det_optional" and enable_optional_barcode):
            det_sources.append((sk, sc, "public"))

    syn_det_dir = raw_dir / "synthetic_sku" / "det"
    if syn_det_dir.exists():
        det_sources.append(
            (
                "synthetic_sku",
                {"target_class": 0, "max_samples": None, "domain": "synthetic_sku"},
                "synthetic",
            )
        )

    cleaned_records: list[dict[str, Any]] = []
    empty_bg_records: list[dict[str, Any]] = []
    stats_summary: dict[str, int] = {"raw_seen": 0, "kept": 0, "rejected": 0}

    for source_key, src_cfg, data_source in det_sources:
        root = syn_det_dir if source_key == "synthetic_sku" else _resolve_source_root(raw_dir, source_key)
        if root is None or not root.exists():
            continue

        max_samples = None if full else src_cfg.get("max_samples")
        orig_names = _load_data_yaml_names(root)

        # Collect image->label pairs (YOLO first, then COCO fallback)
        yolo_pairs: list[tuple[Path, list[tuple[int, float, float, float, float]], bool]] = []
        img_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]

        for img_path in img_files:
            # Find matching .txt label
            lbl_path = None
            candidate1 = img_path.with_suffix(".txt")
            if candidate1.exists():
                lbl_path = candidate1
            else:
                parts = list(img_path.parts)
                for idx_p in range(len(parts) - 1, -1, -1):
                    if parts[idx_p].lower() == "images":
                        alt = Path(*parts[:idx_p], "labels", *parts[idx_p + 1 :]).with_suffix(".txt")
                        if alt.exists():
                            lbl_path = alt
                            break

            if lbl_path is None:
                continue

            boxes: list[tuple[int, float, float, float, float]] = []
            hit_bl = is_blacklisted(str(img_path), blacklist)
            if not hit_bl:
                for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    toks = line.strip().split()
                    if len(toks) < 5:
                        continue
                    try:
                        orig_cls = int(float(toks[0]))
                        cx, cy, bw, bh = float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])
                    except ValueError:
                        continue
                    if source_key == "synthetic_sku":
                        mapped_cls, is_bl = orig_cls, False
                    else:
                        mapped_cls, is_bl = _map_class_id(orig_cls, orig_names, src_cfg, blacklist)
                    if is_bl:
                        hit_bl = True
                        break
                    if mapped_cls is not None:
                        boxes.append((mapped_cls, cx, cy, bw, bh))
            yolo_pairs.append((img_path, boxes, hit_bl))

        if not yolo_pairs:
            yolo_pairs = _collect_coco_records(root, src_cfg, blacklist)

        kept_from_source = 0
        for idx, (img_path, raw_boxes, hit_bl) in enumerate(yolo_pairs):
            if max_samples is not None and kept_from_source >= int(max_samples):
                break
            stats_summary["raw_seen"] += 1
            item_id = f"{source_key}_{idx:06d}"

            if hit_bl or is_blacklisted(img_path.name, blacklist):
                reject_logger.log(source_key, item_id, "BLACKLIST_CONTAINER", img_path.name)
                stats_summary["rejected"] += 1
                continue

            out_img = proc_img_dir / f"{item_id}.jpg"
            metrics, err = inspect_and_normalize_image(img_path, out_img)
            if err or metrics is None:
                if out_img.exists():
                    out_img.unlink(missing_ok=True)
                reject_logger.log(source_key, item_id, err or "ERR_CORRUPT_IMAGE", str(img_path))
                stats_summary["rejected"] += 1
                continue

            clean_boxes = _clean_bboxes(
                raw_boxes,
                metrics.width,
                metrics.height,
                min_px=min_px,
                min_area_ratio=min_area,
                iou_thresh=iou_thresh,
            )

            rec = {
                "id": item_id,
                "source": source_key,
                "domain": src_cfg.get("domain", "public"),
                "data_source": data_source,
                "image_path": str(out_img),
                "label_path": str(proc_lbl_dir / f"{item_id}.txt"),
                "width": metrics.width,
                "height": metrics.height,
                "md5": metrics.md5,
                "phash": metrics.phash,
                "blur_score": metrics.blur_score,
                "brightness": metrics.brightness,
                "group_hint": f"{source_key}:{_extract_group_hint(img_path.name)}",
                "classes": sorted({b[0] for b in clean_boxes}),
                "box_count": len(clean_boxes),
                "boxes": clean_boxes,
            }

            lbl_out = proc_lbl_dir / f"{item_id}.txt"
            lbl_out.write_text(
                "\n".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in clean_boxes)
                + ("\n" if clean_boxes else ""),
                encoding="utf-8",
            )

            if len(clean_boxes) == 0:
                empty_bg_records.append(rec)
            else:
                cleaned_records.append(rec)
                kept_from_source += 1

    # Cap empty background images to <= 5%
    max_empty = int(len(cleaned_records) * max_empty_ratio / max(1e-6, 1.0 - max_empty_ratio))
    kept_empty = empty_bg_records[:max_empty]
    for dropped in empty_bg_records[max_empty:]:
        reject_logger.log(dropped["source"], dropped["id"], "ERR_EXCESS_EMPTY_BG", "Exceeded 5% empty bg cap")
        Path(dropped["image_path"]).unlink(missing_ok=True)
        Path(dropped["label_path"]).unlink(missing_ok=True)
        stats_summary["rejected"] += 1

    all_kept = cleaned_records + kept_empty
    stats_summary["kept"] = len(all_kept)
    manifest_path = proc_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in all_kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(
        "Detection clean complete: raw=%d, kept=%d, rejected=%d",
        stats_summary["raw_seen"],
        stats_summary["kept"],
        stats_summary["rejected"],
    )
    return all_kept
