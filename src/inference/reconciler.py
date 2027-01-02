"""Reconcile Packing List expected quantities/SKUs with Conveyor Tracking actual counts."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.inference.conveyor_tracker import TrackingResult
from src.inference.document_reader import PackingListDoc


@dataclass
class ReconciliationLine:
    sku: str
    description: str
    expected_qty: int
    actual_qty: int
    delta: int
    status: str  # MATCH | SHORTAGE | SURPLUS | UNEXPECTED_SKU


@dataclass
class ReconciliationReport:
    doc_id: str
    timestamp: str
    overall_status: str  # MATCH | DISCREPANCY | EXCEPTION
    total_expected_qty: int
    total_actual_qty: int
    unknown_label_count: int
    exception_reason: str = ""
    lines: list[ReconciliationLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "timestamp": self.timestamp,
            "overall_status": self.overall_status,
            "total_expected_qty": self.total_expected_qty,
            "total_actual_qty": self.total_actual_qty,
            "unknown_label_count": self.unknown_label_count,
            "exception_reason": self.exception_reason,
            "lines": [asdict(l) for l in self.lines],
        }


def _match_sku(target_sku: str, candidate_skus: list[str], threshold: float = 0.80) -> str | None:
    if target_sku in candidate_skus:
        return target_sku
    best_sku = None
    best_score = 0.0
    for cand in candidate_skus:
        score = SequenceMatcher(None, target_sku, cand).ratio()
        if score >= threshold and score > best_score:
            best_score = score
            best_sku = cand
    return best_sku


def reconcile(
    doc: PackingListDoc,
    tracking: TrackingResult,
    fuzzy_threshold: float = 0.80,
) -> ReconciliationReport:
    """Compare PackingListDoc against TrackingResult and produce ReconciliationReport."""
    ts = datetime.now(timezone.utc).isoformat()
    if doc.is_exception:
        return ReconciliationReport(
            doc_id=doc.doc_id,
            timestamp=ts,
            overall_status="EXCEPTION",
            total_expected_qty=doc.total_qty,
            total_actual_qty=tracking.total_counted,
            unknown_label_count=tracking.unknown_label_count,
            exception_reason=doc.exception_reason or "Document flagged as exception",
            lines=[],
        )

    remaining_actual = dict(tracking.sku_counts)
    lines: list[ReconciliationLine] = []

    for item in doc.items:
        matched_key = _match_sku(item.sku, list(remaining_actual.keys()), threshold=fuzzy_threshold)
        actual = remaining_actual.pop(matched_key, 0) if matched_key else 0
        delta = actual - item.qty
        if delta == 0:
            st = "MATCH"
        elif delta < 0:
            st = "SHORTAGE"
        else:
            st = "SURPLUS"
        lines.append(
            ReconciliationLine(
                sku=item.sku,
                description=item.description,
                expected_qty=item.qty,
                actual_qty=actual,
                delta=delta,
                status=st,
            )
        )

    for extra_sku, extra_qty in remaining_actual.items():
        if extra_qty <= 0:
            continue
        lines.append(
            ReconciliationLine(
                sku=extra_sku,
                description="Unexpected SKU on conveyor",
                expected_qty=0,
                actual_qty=extra_qty,
                delta=extra_qty,
                status="UNEXPECTED_SKU",
            )
        )

    all_match = (
        doc.total_qty == tracking.total_counted
        and tracking.unknown_label_count == 0
        and all(l.status == "MATCH" for l in lines)
    )
    overall = "MATCH" if all_match else "DISCREPANCY"

    return ReconciliationReport(
        doc_id=doc.doc_id,
        timestamp=ts,
        overall_status=overall,
        total_expected_qty=doc.total_qty,
        total_actual_qty=tracking.total_counted,
        unknown_label_count=tracking.unknown_label_count,
        lines=lines,
    )


def save_reconciliation_report(report: ReconciliationReport, output_dir: str | Path) -> tuple[Path, Path]:
    """Save reconciliation_report.json and reconciliation_items.csv."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{report.doc_id}_reconciliation.json"
    csv_path = out / f"{report.doc_id}_reconciliation.csv"

    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sku", "description", "expected_qty", "actual_qty", "delta", "status"],
        )
        writer.writeheader()
        for line in report.lines:
            writer.writerow(asdict(line))
    return json_path, csv_path
