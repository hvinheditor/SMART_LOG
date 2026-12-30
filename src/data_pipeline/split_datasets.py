"""Deduplication (MD5 + pHash) and leak-free GroupShuffleSplit (70/15/15) for all datasets."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import GroupShuffleSplit

from src.data_pipeline.config import RejectLogger, logger
from src.data_pipeline.quality_metrics import phash_distance


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _phash_chunks(val: int) -> tuple[int, int, int, int, int]:
    """Split 64-bit pHash into 5 chunks so Hamming <= 4 guarantees >= 1 matching chunk."""
    return (
        val & 0x1FFF,
        (val >> 13) & 0x1FFF,
        (val >> 26) & 0x1FFF,
        (val >> 39) & 0x1FFF,
        (val >> 52) & 0xFFF,
    )


def deduplicate_and_group(
    records: list[dict[str, Any]],
    exact_phash_max: int = 4,
    group_phash_max: int = 8,
    reject_logger: RejectLogger | None = None,
) -> list[dict[str, Any]]:
    """
    Remove exact MD5 duplicates and near-exact pHash duplicates (Hamming <= 4),
    then assign Union-Find group_id for near-duplicates (Hamming 5..8) and shared group_hint/trip_id.
    """
    seen_md5: set[str] = set()
    kept_phash_ints: list[int] = []
    chunk_index: tuple[dict[int, list[int]], ...] = tuple(defaultdict(list) for _ in range(5))
    deduped: list[dict[str, Any]] = []

    for rec in records:
        md5 = rec.get("md5", "")
        ph = rec.get("phash", "")
        if md5 and md5 in seen_md5:
            if reject_logger:
                reject_logger.log(rec.get("source", "unknown"), rec.get("id", ""), "ERR_DUP_MD5", md5)
            continue

        is_phash_dup = False
        ph_int: int | None = None
        if ph:
            ph_int = int(ph, 16)
            if exact_phash_max <= 4:
                candidates: set[int] = set()
                for c_idx, c_val in enumerate(_phash_chunks(ph_int)):
                    candidates.update(chunk_index[c_idx].get(c_val, ()))
                for idx_k in candidates:
                    if (ph_int ^ kept_phash_ints[idx_k]).bit_count() <= exact_phash_max:
                        is_phash_dup = True
                        break
            else:
                for prev_int in kept_phash_ints:
                    if (ph_int ^ prev_int).bit_count() <= exact_phash_max:
                        is_phash_dup = True
                        break

        if is_phash_dup:
            if reject_logger:
                reject_logger.log(rec.get("source", "unknown"), rec.get("id", ""), "ERR_DUP_PHASH", ph)
            continue

        if md5:
            seen_md5.add(md5)
        if ph_int is not None:
            new_idx = len(kept_phash_ints)
            kept_phash_ints.append(ph_int)
            for c_idx, c_val in enumerate(_phash_chunks(ph_int)):
                chunk_index[c_idx][c_val].append(new_idx)
        deduped.append(dict(rec))

    n = len(deduped)
    if n == 0:
        return []

    uf = _UnionFind(n)
    hint_map: dict[str, int] = {}
    for i, rec in enumerate(deduped):
        hint = str(rec.get("trip_id") or rec.get("group_hint") or rec.get("id") or i)
        if hint in hint_map:
            uf.union(i, hint_map[hint])
        else:
            hint_map[hint] = i

    # Near-duplicate pHash grouping (Hamming <= group_phash_max)
    # Use prefix bucketing (first 4 hex chars = 16 bits) + linear scan for moderate sizes
    if n <= 5000:
        for i in range(n):
            phi = deduped[i].get("phash", "")
            if not phi:
                continue
            for j in range(i + 1, n):
                phj = deduped[j].get("phash", "")
                if phj and phash_distance(phi, phj) <= group_phash_max:
                    uf.union(i, j)
    else:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(deduped):
            ph = rec.get("phash", "")
            if len(ph) >= 4:
                buckets[ph[:4]].append(i)
        for idxs in buckets.values():
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    ia, ib = idxs[a_i], idxs[b_i]
                    if phash_distance(deduped[ia]["phash"], deduped[ib]["phash"]) <= group_phash_max:
                        uf.union(ia, ib)

    for i, rec in enumerate(deduped):
        rec["group_id"] = f"grp_{uf.find(i)}"
    return deduped


def group_safe_split(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, list[dict[str, Any]]]:
    """Split records into train/val/test using GroupShuffleSplit and assert zero leakage."""
    if not records:
        return {"train": [], "val": [], "test": []}

    groups = [r["group_id"] for r in records]
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 3:
        # Too few groups for 3-way GroupShuffleSplit; assign deterministically
        splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for i, g in enumerate(unique_groups):
            target = "train" if i == 0 else ("val" if i == 1 else "test")
            for r in records:
                if r["group_id"] == g:
                    r["split"] = target
                    splits[target].append(r)
        return splits

    indices = list(range(len(records)))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    train_idx, temp_idx = next(gss1.split(indices, groups=groups))

    temp_records = [records[i] for i in temp_idx]
    temp_groups = [temp_records[i]["group_id"] for i in range(len(temp_records))]
    unique_temp_groups = set(temp_groups)

    if len(unique_temp_groups) >= 2:
        rel_test = test_ratio / max(1e-6, val_ratio + test_ratio)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_sub_idx, test_sub_idx = next(gss2.split(list(range(len(temp_records))), groups=temp_groups))
        val_idx = [temp_idx[i] for i in val_sub_idx]
        test_idx = [temp_idx[i] for i in test_sub_idx]
    else:
        val_idx = list(temp_idx)
        test_idx = []

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for i in train_idx:
        records[i]["split"] = "train"
        out["train"].append(records[i])
    for i in val_idx:
        records[i]["split"] = "val"
        out["val"].append(records[i])
    for i in test_idx:
        records[i]["split"] = "test"
        out["test"].append(records[i])

    # Mandatory zero-leakage assertions
    g_train = {r["group_id"] for r in out["train"]}
    g_val = {r["group_id"] for r in out["val"]}
    g_test = {r["group_id"] for r in out["test"]}
    assert not (g_train & g_val), "Group leakage detected between train and val!"
    assert not (g_train & g_test), "Group leakage detected between train and test!"
    assert not (g_val & g_test), "Group leakage detected between val and test!"

    m_train = {r["md5"] for r in out["train"] if r.get("md5")}
    m_val = {r["md5"] for r in out["val"] if r.get("md5")}
    m_test = {r["md5"] for r in out["test"] if r.get("md5")}
    assert not (m_train & m_val), "MD5 leakage detected between train and val!"
    assert not (m_train & m_test), "MD5 leakage detected between train and test!"
    assert not (m_val & m_test), "MD5 leakage detected between val and test!"

    return out


def _export_yolo_dataset(
    splits: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    names: list[str],
    class_filter: set[int] | None = None,
    remap_to_zero: bool = False,
) -> dict[str, int]:
    """Write YOLO directory structure (images/train|val|test, labels/train|val|test, data.yaml)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    counts = {"train": 0, "val": 0, "test": 0, "missing_other_class_imgs": 0}

    for split_name, recs in splits.items():
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for rec in recs:
            boxes = rec.get("boxes", [])
            if class_filter is not None:
                filtered = [b for b in boxes if int(b[0]) in class_filter]
                if not filtered:
                    continue
            else:
                filtered = boxes

            if len(names) == 2:
                present_cls = {int(b[0]) for b in filtered}
                if len(present_cls) == 1:
                    counts["missing_other_class_imgs"] += 1

            src_img = Path(rec["image_path"])
            if not src_img.exists():
                continue
            dst_img = img_dir / src_img.name
            dst_lbl = lbl_dir / f"{src_img.stem}.txt"
            shutil.copy2(src_img, dst_img)

            lines = []
            for cls_id, cx, cy, bw, bh in filtered:
                c_out = 0 if remap_to_zero else int(cls_id)
                lines.append(f"{c_out} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[split_name] += 1

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return counts


def run_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run deduplication and 70/15/15 group-safe splits for det, ocr, and packing_list."""
    settings = cfg.get("settings", {})
    paths = cfg.get("paths", {})
    proc_dir = Path(paths.get("processed_dir", "data/processed"))
    ds_dir = Path(paths.get("datasets_dir", "data/datasets"))
    reports_dir = Path(paths.get("reports_dir", "data/reports"))
    reject_logger = RejectLogger(reports_dir / "rejected_log.csv")

    seed = int(settings.get("random_seed", 42))
    ratios = settings.get("split_ratios", {})
    tr_r = float(ratios.get("train", 0.70))
    va_r = float(ratios.get("val", 0.15))
    te_r = float(ratios.get("test", 0.15))
    exact_ph = int(settings.get("dedup_phash_exact_max", 4))
    group_ph = int(settings.get("dedup_phash_group_max", 8))

    split_summary: dict[str, Any] = {}

    # 1. Detection
    det_manifest = proc_dir / "det" / "manifest.jsonl"
    if det_manifest.exists():
        det_recs = [json.loads(l) for l in det_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        det_dedup = deduplicate_and_group(det_recs, exact_ph, group_ph, reject_logger)
        det_splits = group_safe_split(det_dedup, seed=seed, train_ratio=tr_r, val_ratio=va_r, test_ratio=te_r)

        c_box = _export_yolo_dataset(
            det_splits, ds_dir / "det_box_only", names=["carton_box"], class_filter={0}, remap_to_zero=True
        )
        c_lbl = _export_yolo_dataset(
            det_splits, ds_dir / "det_label_only", names=["box_label"], class_filter={1}, remap_to_zero=True
        )
        c_both = _export_yolo_dataset(
            det_splits, ds_dir / "det_dataset", names=["carton_box", "box_label"], class_filter=None, remap_to_zero=False
        )
        if c_both["missing_other_class_imgs"] > 0:
            logger.warning(
                "det_dataset has %d single-class images (missing-label warning; use det_box_only/det_label_only if needed).",
                c_both["missing_other_class_imgs"],
            )
        split_summary["det_box_only"] = c_box
        split_summary["det_label_only"] = c_lbl
        split_summary["det_dataset"] = c_both
        (ds_dir / "det_dataset" / "split_manifest.json").write_text(
            json.dumps(
                {k: [{"id": r["id"], "source": r["source"], "data_source": r["data_source"], "group_id": r["group_id"], "md5": r["md5"]} for r in v] for k, v in det_splits.items()},
                indent=2,
            ),
            encoding="utf-8",
        )

    # 2. OCR
    ocr_manifest = proc_dir / "ocr" / "manifest.jsonl"
    if ocr_manifest.exists():
        ocr_recs = [json.loads(l) for l in ocr_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        ocr_dedup = deduplicate_and_group(ocr_recs, exact_ph, group_ph, reject_logger)
        ocr_splits = group_safe_split(ocr_dedup, seed=seed, train_ratio=tr_r, val_ratio=va_r, test_ratio=te_r)
        ocr_out = ds_dir / "ocr_dataset"
        if ocr_out.exists():
            shutil.rmtree(ocr_out)
        ocr_out.mkdir(parents=True, exist_ok=True)
        charset_src = proc_dir / "ocr" / "charset.txt"
        if charset_src.exists():
            shutil.copy2(charset_src, ocr_out / "charset.txt")

        all_tsv: list[str] = []
        ocr_counts: dict[str, int] = {}
        for s_name, recs in ocr_splits.items():
            s_img_dir = ocr_out / "images" / s_name
            s_img_dir.mkdir(parents=True, exist_ok=True)
            s_lines: list[str] = []
            for r in recs:
                src_p = Path(r["image_path"])
                if not src_p.exists():
                    continue
                dst_p = s_img_dir / src_p.name
                shutil.copy2(src_p, dst_p)
                rel = f"images/{s_name}/{src_p.name}\t{r['text']}"
                s_lines.append(rel)
                all_tsv.append(rel)
            (ocr_out / f"labels_{s_name}.tsv").write_text("\n".join(s_lines) + ("\n" if s_lines else ""), encoding="utf-8")
            ocr_counts[s_name] = len(s_lines)
        (ocr_out / "labels.tsv").write_text("\n".join(all_tsv) + ("\n" if all_tsv else ""), encoding="utf-8")
        split_summary["ocr_dataset"] = ocr_counts

    # 3. Packing List
    pl_manifest = proc_dir / "packing_list" / "manifest.jsonl"
    if pl_manifest.exists():
        pl_recs = [json.loads(l) for l in pl_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        pl_dedup = deduplicate_and_group(pl_recs, exact_ph, group_ph, reject_logger)
        pl_splits = group_safe_split(pl_dedup, seed=seed, train_ratio=tr_r, val_ratio=va_r, test_ratio=te_r)
        pl_out = ds_dir / "packing_list"
        if pl_out.exists():
            shutil.rmtree(pl_out)
        (pl_out / "clean" / "images").mkdir(parents=True, exist_ok=True)
        (pl_out / "exception_samples" / "images").mkdir(parents=True, exist_ok=True)

        clean_lines: list[str] = []
        exc_lines: list[str] = []
        pl_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0, "clean": 0, "exception_samples": 0}
        for s_name, recs in pl_splits.items():
            for r in recs:
                bucket = r.get("bucket", "clean")
                src_p = Path(r["image_path"])
                if not src_p.exists():
                    continue
                dst_p = pl_out / bucket / "images" / src_p.name
                shutil.copy2(src_p, dst_p)
                r_out = dict(r)
                r_out["image_path"] = str(dst_p)
                line = json.dumps(r_out, ensure_ascii=False)
                if bucket == "clean":
                    clean_lines.append(line)
                    pl_counts["clean"] += 1
                else:
                    exc_lines.append(line)
                    pl_counts["exception_samples"] += 1
                pl_counts[s_name] += 1

        (pl_out / "clean" / "ground_truth.jsonl").write_text(
            "\n".join(clean_lines) + ("\n" if clean_lines else ""), encoding="utf-8"
        )
        (pl_out / "exception_samples" / "ground_truth.jsonl").write_text(
            "\n".join(exc_lines) + ("\n" if exc_lines else ""), encoding="utf-8"
        )
        split_summary["packing_list"] = pl_counts

    (reports_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    logger.info("Group-safe 70/15/15 splits complete: %s", split_summary)
    return split_summary
