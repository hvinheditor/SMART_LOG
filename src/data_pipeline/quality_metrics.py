"""Image verification, EXIF normalization, hashing, and quality metrics."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps


@dataclass
class ImageMetrics:
    width: int
    height: int
    md5: str
    phash: str
    blur_score: float
    brightness: float


def compute_md5(file_path: str | Path) -> str:
    """Compute MD5 hex digest of a file."""
    h = hashlib.md5()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_md5_bytes(data: bytes) -> str:
    """Compute MD5 hex digest from bytes."""
    return hashlib.md5(data).hexdigest()


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Compute Hamming distance between two hex pHash strings."""
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)


def inspect_and_normalize_image(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    min_side: int = 16,
    max_aspect_ratio: float = 20.0,
) -> Tuple[ImageMetrics | None, str | None]:
    """
    Verify image readability, fix EXIF orientation, convert to RGB,
    check dimensions and blankness, and compute MD5, pHash, blur_score, brightness.

    Returns:
        (ImageMetrics, None) on success, or (None, error_code) on failure.
    """
    src = Path(src_path)
    try:
        with Image.open(src) as img:
            img.verify()
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            width, height = img.size
            if width < min_side or height < min_side:
                return None, "ERR_BAD_DIMENSIONS"
            ratio = max(width / height, height / width)
            if ratio > max_aspect_ratio:
                return None, "ERR_BAD_DIMENSIONS"

            arr = np.asarray(img, dtype=np.uint8)
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            if float(np.std(gray)) < 2.0:
                return None, "ERR_BLANK_IMAGE"

            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(np.mean(gray))
            phash_str = str(imagehash.phash(img))

            if dst_path is not None:
                dst = Path(dst_path)
                dst.parent.mkdir(parents=True, exist_ok=True)
                img.save(dst, format="JPEG" if dst.suffix.lower() in {".jpg", ".jpeg"} else "PNG", quality=95)
                md5_str = compute_md5(dst)
            else:
                md5_str = compute_md5(src)

            return (
                ImageMetrics(
                    width=width,
                    height=height,
                    md5=md5_str,
                    phash=phash_str,
                    blur_score=blur_score,
                    brightness=brightness,
                ),
                None,
            )
    except Exception:
        return None, "ERR_CORRUPT_IMAGE"
