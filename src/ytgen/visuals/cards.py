"""Still cards drawn with matplotlib: title, text, blank, image."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import theme  # noqa: E402

DPI = 100


def _canvas(size: tuple[int, int]):
    w, h = size
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI, facecolor=theme.BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    return fig, ax


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=theme.BG)
    plt.close(fig)
    return out


def title_card(spec: dict, size: tuple[int, int], out: Path) -> Path:
    fig, ax = _canvas(size)
    scale = size[1] / 1080
    family = theme.font_family()
    ax.text(
        0.5,
        0.54,
        spec.get("title", ""),
        ha="center",
        va="bottom",
        color=theme.FG,
        fontsize=88 * scale,
        family=family,
        weight="bold",
    )
    ax.plot([0.42, 0.58], [0.505, 0.505], color=theme.ACCENT, lw=4 * scale)
    if spec.get("subtitle"):
        ax.text(
            0.5,
            0.46,
            spec["subtitle"],
            ha="center",
            va="top",
            color=theme.MUTED,
            fontsize=40 * scale,
            family=family,
        )
    return _save(fig, out)


def text_card(spec: dict, size: tuple[int, int], out: Path) -> Path:
    """A heading and bullet points (`lines`), left-aligned."""
    fig, ax = _canvas(size)
    scale = size[1] / 1080
    family = theme.font_family()
    y = 0.80
    if spec.get("heading"):
        ax.text(
            0.10,
            y,
            spec["heading"],
            ha="left",
            va="top",
            color=theme.ACCENT,
            fontsize=60 * scale,
            family=family,
            weight="bold",
        )
        y -= 0.14
    for line in spec.get("lines", []):
        wrapped = textwrap.fill(str(line), 52)
        ax.text(
            0.12,
            y,
            "•  " + wrapped.replace("\n", "\n    "),
            ha="left",
            va="top",
            color=theme.FG,
            fontsize=38 * scale,
            family=family,
            linespacing=1.35,
        )
        y -= 0.085 * (wrapped.count("\n") + 1) + 0.03
    return _save(fig, out)


def blank_card(spec: dict, size: tuple[int, int], out: Path) -> Path:
    fig, _ = _canvas(size)
    return _save(fig, out)
