"""Packing List Document Reader using RapidOCR (for images) and JSON/JSONL schema parser."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SKU_TOKEN_RE = re.compile(r"\b([A-Z]{2,}[_-][A-Z0-9_-]+|[A-Z0-9]{2,}[_-]\d{2,})\b")
ITEM_QTY_UM_RE = re.compile(
    r"ITEM\s*[:#-]?\s*([A-Z0-9_-]+)\s+QTY\s*[:#-]?\s*(\d+(?:\.\d+)?)\s*(?:UM\s*[:#-]?\s*([A-Z]+))?",
    re.IGNORECASE,
)
TRAILING_QTY_RE = re.compile(
    r"^(.*?)\s+(\d+(?:\.\d+)?)\s*(BOX|PCS|CTN|PKG|UNIT|EA|KG|SET)?\s*$",
    re.IGNORECASE,
)


@dataclass
class PackingListItem:
    sku: str
    description: str
    qty: int
    um: str = "BOX"


@dataclass
class PackingListDoc:
    doc_id: str
    items: list[PackingListItem] = field(default_factory=list)
    total_qty: int = 0
    source_path: str = ""
    parse_mode: str = "image_ocr"
    blur_score: float = 0.0
    is_exception: bool = False
    exception_reason: str = ""
    raw_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "items": [asdict(it) for it in self.items],
            "total_qty": self.total_qty,
            "source_path": self.source_path,
            "parse_mode": self.parse_mode,
            "blur_score": round(self.blur_score, 2),
            "is_exception": self.is_exception,
            "exception_reason": self.exception_reason,
            "raw_lines": self.raw_lines,
        }


def _normalize_sku(text: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9_-]", "", text.upper())
    return cleaned[:32]


def parse_ocr_lines_to_items(lines: list[str]) -> list[PackingListItem]:
    """Extract PackingListItem entries from OCR text lines."""
    items: list[PackingListItem] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue

        m1 = ITEM_QTY_UM_RE.search(s)
        if m1:
            sku = _normalize_sku(m1.group(1))
            qty = int(round(float(m1.group(2))))
            um = (m1.group(3) or "BOX").upper()
            if sku and qty > 0:
                items.append(PackingListItem(sku=sku, description=sku, qty=qty, um=um))
            continue

        # Skip header-like lines
        low = s.lower()
        if any(h in low for h in ("packing list", "invoice", "total", "date", "page")):
            continue

        m2 = TRAILING_QTY_RE.match(s)
        if m2:
            desc = m2.group(1).strip()
            qty = int(round(float(m2.group(2))))
            um = (m2.group(3) or "BOX").upper()
            sku_match = SKU_TOKEN_RE.search(desc.upper())
            sku = _normalize_sku(sku_match.group(1)) if sku_match else _normalize_sku(desc)
            if sku and qty > 0:
                items.append(PackingListItem(sku=sku, description=desc, qty=qty, um=um))
    return items


class PackingListReader:
    """Reads packing list from JSON/JSONL records or document images via RapidOCR."""

    def __init__(self, min_blur_score: float = 40.0) -> None:
        self.min_blur_score = min_blur_score
        self._ocr: Any = None

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    def read_json_record(self, record: dict[str, Any]) -> PackingListDoc:
        """Parse a normalized packing_list JSON/JSONL record."""
        doc_id = str(record.get("id", "doc_0"))
        raw_items = record.get("items", [])
        items: list[PackingListItem] = []
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            desc = str(it.get("description") or it.get("Description") or "").strip()
            qty_val = int(round(float(it.get("qty") or it.get("Qty") or 0)))
            um = str(it.get("um") or it.get("UM") or "BOX").upper()
            sku_m = SKU_TOKEN_RE.search(desc.upper())
            sku = _normalize_sku(sku_m.group(1)) if sku_m else _normalize_sku(desc)
            if sku and qty_val > 0:
                items.append(PackingListItem(sku=sku, description=desc, qty=qty_val, um=um))

        total_qty = sum(it.qty for it in items)
        blur = float(record.get("blur_score", 100.0))
        is_exc = total_qty <= 0 or blur < self.min_blur_score
        reason = ""
        if total_qty <= 0:
            reason = "ERR_NO_ITEMS_PARSED"
        elif blur < self.min_blur_score:
            reason = f"ERR_BLURRY_DOC (blur={blur:.1f})"

        return PackingListDoc(
            doc_id=doc_id,
            items=items,
            total_qty=total_qty,
            source_path=str(record.get("image_path", "")),
            parse_mode="json_record",
            blur_score=blur,
            is_exception=is_exc,
            exception_reason=reason,
        )

    def read_image(self, image_path: str | Path, doc_id: str | None = None) -> PackingListDoc:
        """Run RapidOCR on a packing list image and parse items."""
        p = Path(image_path)
        img = cv2.imread(str(p))
        if img is None:
            return PackingListDoc(
                doc_id=doc_id or p.stem,
                source_path=str(p),
                is_exception=True,
                exception_reason="ERR_UNREADABLE_IMAGE",
            )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        ocr = self._get_ocr()
        result, _ = ocr(img)
        raw_lines: list[str] = []
        if result:
            # Sort top-to-bottom by box top y
            sorted_res = sorted(result, key=lambda r: (r[0][0][1], r[0][0][0]))
            raw_lines = [str(r[1]) for r in sorted_res if len(r) >= 2 and r[1]]

        items = parse_ocr_lines_to_items(raw_lines)
        total_qty = sum(it.qty for it in items)
        is_exc = (total_qty <= 0) or (blur_score < self.min_blur_score)
        reason = ""
        if blur_score < self.min_blur_score:
            reason = f"ERR_BLURRY_DOC (blur={blur_score:.1f})"
        elif total_qty <= 0:
            reason = "ERR_NO_ITEMS_PARSED"

        return PackingListDoc(
            doc_id=doc_id or p.stem,
            items=items,
            total_qty=total_qty,
            source_path=str(p),
            parse_mode="image_ocr",
            blur_score=blur_score,
            is_exception=is_exc,
            exception_reason=reason,
            raw_lines=raw_lines,
        )

    def read(self, path: str | Path) -> PackingListDoc:
        """Auto-detect JSON/JSONL vs image path and parse."""
        p = Path(path)
        if p.suffix.lower() in {".json", ".jsonl"}:
            text = p.read_text(encoding="utf-8").strip().splitlines()[0]
            return self.read_json_record(json.loads(text))
        return self.read_image(p)
