"""Configuration, environment loading, disk checks, retry helpers, and blacklist filtering."""

from __future__ import annotations

import csv
import functools
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

import yaml
from dotenv import load_dotenv

logger = logging.getLogger("data_pipeline")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

T = TypeVar("T")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config and environment variables from .env."""
    load_dotenv(override=False)
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def check_disk_space(target_path: str | Path, min_free_gb: float = 5.0) -> float:
    """Return free disk space in GB and raise RuntimeError if below min_free_gb."""
    p = Path(target_path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space at {p}: {free_gb:.2f} GB free < {min_free_gb:.2f} GB required."
        )
    return free_gb


def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator for exponential backoff retries (2s -> 4s -> 8s)."""

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: BaseException | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt >= max_retries:
                        break
                    delay = base_delay * (2 ** attempt)
                    logger.warning(
                        "Attempt %d/%d failed for %s: %s. Retrying in %.1fs...",
                        attempt + 1,
                        max_retries,
                        func.__name__,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
            assert last_exc is not None
            raise last_exc

        return wrapper

    return decorator


def is_blacklisted(text: str, blacklist_keywords: Iterable[str]) -> bool:
    """Check if text matches any out-of-scope blacklist keyword (case-insensitive)."""
    if not text:
        return False
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in blacklist_keywords)


class RejectLogger:
    """Append-only CSV logger for rejected samples."""

    FIELDNAMES = ["source", "item_id", "reason_code", "detail"]

    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def log(self, source: str, item_id: str, reason_code: str, detail: str = "") -> None:
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(
                {
                    "source": source,
                    "item_id": item_id,
                    "reason_code": reason_code,
                    "detail": detail,
                }
            )


def get_env_key(name: str) -> str | None:
    """Return non-empty environment variable or None."""
    val = os.environ.get(name, "").strip()
    return val if val else None
