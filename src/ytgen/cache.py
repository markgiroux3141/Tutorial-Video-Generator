"""Content-addressed cache: a build step's output is keyed on everything that decides it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # the repo
BUILD_ROOT = ROOT / "build"
CACHE_ROOT = BUILD_ROOT / "cache"


def key_of(obj: object) -> str:
    """A stable short hash of a JSON-able object (dict keys sorted)."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def path_for(kind: str, key: str, suffix: str, root: Path | None = None) -> Path:
    p = (root or CACHE_ROOT) / kind / f"{key}{suffix}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
