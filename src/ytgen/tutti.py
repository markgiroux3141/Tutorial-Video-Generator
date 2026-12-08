"""The bridge to Tutti: probes run in Tutti's own environment, as a subprocess.

Tutti and ytgen pin different stacks (Tutti: numpy 2.5.4 bit for bit, its Rust engines;
ytgen: torch), so ytgen never imports tutti. A probe is a script in `probes/` that Tutti's
python runs; it writes an npz. We call `.venv/Scripts/python` directly, never `uv run`, which
would sync and could rebuild Tutti's Rust engines under another session's feet.

Results are cached on (probe source, args, Tutti's commit and uncommitted diff of its code).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .cache import ROOT, key_of, path_for

TUTTI_ROOT = Path(
    os.environ.get("YTGEN_TUTTI", r"D:\Claude Code Projects\Tutti Physics Based Instruments")
)
PROBES = ROOT / "probes"
CODE_DIRS = ("tutti", "crates", "config")


def python() -> Path:
    exe = TUTTI_ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not exe.exists():
        raise FileNotFoundError(f"Tutti's environment not found at {exe} (set YTGEN_TUTTI)")
    return exe


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(TUTTI_ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def code_state() -> dict:
    """Tutti's commit plus a hash of any uncommitted change to its code."""
    diff = _git("diff", "HEAD", "--", *CODE_DIRS)
    return {
        "commit": _git("rev-parse", "HEAD").strip(),
        "dirty": hashlib.sha256(diff.encode("utf-8")).hexdigest()[:12] if diff else "",
    }


def run_probe(name: str, args: dict | None = None, force: bool = False) -> Path:
    """Run probes/<name>.py in Tutti's environment; return its npz (cached)."""
    args = args or {}
    script = PROBES / f"{name}.py"
    key = key_of(
        {
            "probe": name,
            "src": script.read_text(encoding="utf-8"),
            "args": args,
            "tutti": code_state(),
        }
    )
    out = path_for("probe", f"{name}_{key}", ".npz")
    if out.exists() and not force:
        return out
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("VIRTUAL_ENV", None)
    proc = subprocess.run(
        [str(python()), str(script), "--out", str(out), "--args", json.dumps(args)],
        cwd=TUTTI_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"probe {name} failed:\n{proc.stdout}\n{proc.stderr}")
    return out
