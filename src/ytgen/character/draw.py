"""Draw the rig's shapes with Cairo (the same rasterizer Manim uses).

`paint(ctx, shapes, x, y, scale)` puts the character on any Cairo context: `(x, y)` is where its
feet stand, in pixels (y down), and `scale` is its standing height in pixels. `rgba(...)` makes a
transparent frame for the overlay.
"""

from __future__ import annotations

import cairo
import numpy as np

from .rig import Path, Shape


def rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4))


def trace(ctx: cairo.Context, path: Path) -> None:
    ctx.new_path()
    for c in path.cmds:
        if c[0] == "M":
            ctx.move_to(c[1], c[2])
        elif c[0] == "L":
            ctx.line_to(c[1], c[2])
        elif c[0] == "C":
            ctx.curve_to(*c[1:])
        else:
            ctx.close_path()


def paint(
    ctx: cairo.Context, shapes: list[Shape], x: float, y: float, scale: float, alpha: float = 1.0
) -> None:
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(scale, -scale)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for s in shapes:
        ctx.save()
        if s.clip is not None:
            trace(ctx, s.clip)
            ctx.clip()
        trace(ctx, s.path)
        a = s.alpha * alpha
        if s.fill is not None:
            ctx.set_source_rgba(*rgb(s.fill), a)
            if s.stroke is not None:
                ctx.fill_preserve()
            else:
                ctx.fill()
        if s.stroke is not None:
            ctx.set_source_rgba(*rgb(s.stroke), a)
            ctx.set_line_width(s.width)
            ctx.stroke()
        ctx.restore()
    ctx.restore()


def surface(size: tuple[int, int], background: str | None = None) -> tuple[cairo.ImageSurface, cairo.Context]:  # fmt: skip
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, size[0], size[1])
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    if background is not None:
        ctx.set_source_rgb(*rgb(background))
        ctx.paint()
    return surf, ctx


def pixels(surf: cairo.ImageSurface) -> np.ndarray:
    """The surface's bytes as (H, W, 4) uint8 in Cairo's order: B, G, R, A, premultiplied."""
    surf.flush()
    h, w = surf.get_height(), surf.get_width()
    buf = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride() // 4, 4)
    return buf[:, :w]


def rgb_frame(surf: cairo.ImageSurface) -> np.ndarray:
    """An opaque surface as an (H, W, 3) RGB frame for `video.FramePipe`."""
    return np.ascontiguousarray(pixels(surf)[:, :, 2::-1])
