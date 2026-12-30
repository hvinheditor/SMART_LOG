"""Dynamic CharsetCodec, OCRLineDataset, and CTC collate function."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset


def ctc_required_length(text: str) -> int:
    """Minimum CTC time-steps T required: len(text) + count of adjacent identical chars."""
    if not text:
        return 0
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return len(text) + repeats


class CharsetCodec:
    """Encode/decode strings using charset.txt with <BLANK> guaranteed at index 0."""

    BLANK_TOKEN = "<BLANK>"

    def __init__(self, chars: list[str]) -> None:
        cleaned = [c for c in chars if c != self.BLANK_TOKEN]
        self.idx_to_char: list[str] = [self.BLANK_TOKEN] + cleaned
        self.char_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.idx_to_char)}

    @classmethod
    def from_file(cls, charset_path: str | Path) -> "CharsetCodec":
        lines = [
            l.rstrip("\r\n")
            for l in Path(charset_path).read_text(encoding="utf-8").splitlines()
            if l.rstrip("\r\n") != ""
        ]
        return cls(lines)

    @property
    def num_classes(self) -> int:
        return len(self.idx_to_char)

    def encode(self, text: str) -> list[int]:
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    def decode_greedy(self, indices: list[int] | torch.Tensor) -> str:
        """Collapse repeated indices and drop blank (index 0)."""
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().tolist()
        out: list[str] = []
        prev = -1
        for idx in indices:
            if idx != 0 and idx != prev and 0 <= idx < len(self.idx_to_char):
                out.append(self.idx_to_char[idx])
            prev = idx
        return "".join(out)


def _infer_source_from_filename(rel_path: str) -> str:
    stem = Path(rel_path).stem
    if stem.startswith("synthetic_sku"):
        return "synthetic_sku"
    if stem.startswith("hf_sroie_text_rec"):
        return "hf_sroie_text_rec"
    if stem.startswith("hf_vi_legal_ocr"):
        return "hf_vi_legal_ocr"
    return stem.split("_")[0]


class OCRLineDataset(Dataset):
    """Dataset for CRNN OCR reading labels_*.tsv and resizing to (1, H, max_width)."""

    def __init__(
        self,
        tsv_path: str | Path,
        root_dir: str | Path,
        codec: CharsetCodec,
        img_height: int = 32,
        max_width: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.codec = codec
        self.img_height = img_height
        self.max_width = max_width
        self.augment = augment
        self.rng = random.Random(seed)

        self.max_time_steps = (max_width // 4) - 1
        self.samples: list[tuple[Path, str, list[int], str]] = []
        self.filtered_too_long = 0
        self.filtered_empty = 0

        lines = Path(tsv_path).read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip() or "\t" not in line:
                continue
            rel_path, text = line.split("\t", 1)
            encoded = codec.encode(text)
            if not encoded:
                self.filtered_empty += 1
                continue
            # Ensure CTC time steps T >= len + adjacent repeats
            if ctc_required_length(text) > self.max_time_steps or len(encoded) > self.max_time_steps:
                self.filtered_too_long += 1
                continue
            img_path = self.root_dir / rel_path
            if img_path.exists():
                self.samples.append((img_path, text, encoded, _infer_source_from_filename(rel_path)))

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augment(self, img: Image.Image) -> Image.Image:
        # Mild rotation +/- 3 deg (no horizontal flip)
        if self.rng.random() < 0.3:
            angle = self.rng.uniform(-3.0, 3.0)
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
        # Mild blur
        if self.rng.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.3, 0.8)))

        arr = np.asarray(img, dtype=np.float32)
        # Brightness / contrast jitter
        if self.rng.random() < 0.5:
            alpha = self.rng.uniform(0.85, 1.15)
            beta = self.rng.uniform(-15.0, 15.0)
            arr = np.clip(arr * alpha + beta, 0, 255)
        # Mild Gaussian noise
        if self.rng.random() < 0.3:
            noise = np.random.normal(0.0, 4.0, size=arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), mode="L")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        img_path, text, encoded, source = self.samples[idx]
        with Image.open(img_path) as im:
            im = im.convert("L")
            w, h = im.size
            new_w = max(4, min(self.max_width, int(round(w * (self.img_height / max(1, h))))))
            im = im.resize((new_w, self.img_height), Image.BILINEAR)
            if self.augment:
                im = self._apply_augment(im)

            canvas = Image.new("L", (self.max_width, self.img_height), color=255)
            canvas.paste(im, (0, 0))
            arr = (np.asarray(canvas, dtype=np.float32) / 127.5) - 1.0  # [-1, 1]
            tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, 32, max_width)

        return {
            "image": tensor,
            "target": torch.tensor(encoded, dtype=torch.long),
            "target_length": len(encoded),
            "text": text,
            "source": source,
            "path": str(img_path),
        }


def ctc_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate batch for CTC training."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = torch.cat([b["target"] for b in batch], dim=0)
    target_lengths = torch.tensor([b["target_length"] for b in batch], dtype=torch.long)
    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "texts": [b["text"] for b in batch],
        "sources": [b["source"] for b in batch],
        "paths": [b["path"] for b in batch],
    }
