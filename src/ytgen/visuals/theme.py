"""One look for every scene: colors and type."""

from __future__ import annotations

from functools import cache

BG = "#0e1116"
FG = "#e8e6e1"
MUTED = "#8a8f98"
ACCENT = "#e0a458"  # brass
ACCENT_2 = "#5fa8d3"  # air / pressure
ACCENT_3 = "#c96b6b"  # reed / lips
LAY = "#b39ddb"  # the mouthpiece's lay


@cache
def font_family() -> str:
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"):
        if name in names:
            return name
    return "sans-serif"
