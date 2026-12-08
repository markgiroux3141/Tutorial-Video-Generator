"""A performance's frames as pictures: laid over a scene's clip, or alone on the background.

The overlay is drawn only inside the box the character ever touches in the clip, and ffmpeg
lays that strip over the scene's picture, so a corner character costs a corner's pixels.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from ..video import VIDEO_ARGS, FramePipe, ffmpeg
from ..visuals import theme
from . import draw, rig
from .motion import Still

CODE = ("rig.py", "draw.py", "render.py")  # what a drawn frame depends on, besides its pose


def stills_key(stills: list[Still]) -> str:
    """A hash of the poses and of the drawing code: the overlay's cache key."""
    h = hashlib.sha256()
    for name in CODE:
        h.update((Path(__file__).parent / name).read_bytes())
    h.update(repr([s.key() for s in stills]).encode("utf-8"))
    return h.hexdigest()[:16]


def bounds(still: Still) -> tuple[float, float, float, float]:
    """The box (x0, y0, x1, y1, pixels) that holds the character in this frame."""
    pts = np.vstack([s.path.points() for s in rig.build(still.pose)])
    pad = 0.04 * still.scale
    x0, x1 = still.x + pts[:, 0].min() * still.scale - pad, still.x + pts[:, 0].max() * still.scale + pad  # fmt: skip
    y0, y1 = still.y - pts[:, 1].max() * still.scale - pad, still.y - pts[:, 1].min() * still.scale + pad  # fmt: skip
    return x0, y0, x1, y1


def crop_box(stills: list[Still], size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """One box (x, y, w, h; even numbers, inside the frame) for every visible frame."""
    boxes = np.array([bounds(s) for s in stills if s.visible])
    if len(boxes) == 0:
        return None
    x0 = max(0, int(np.floor(boxes[:, 0].min())) // 2 * 2)
    y0 = max(0, int(np.floor(boxes[:, 1].min())) // 2 * 2)
    x1 = min(size[0], -(-int(np.ceil(boxes[:, 2].max())) // 2) * 2)
    y1 = min(size[1], -(-int(np.ceil(boxes[:, 3].max())) // 2) * 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1 - x0, y1 - y0


def over_clip(base: Path, stills: list[Still], size: tuple[int, int], fps: int, out: Path) -> Path:
    """`base` with the character laid over it, frame for frame."""
    out.parent.mkdir(parents=True, exist_ok=True)
    box = crop_box(stills, size)
    if box is None:
        out.write_bytes(base.read_bytes())
        return out
    bx, by, bw, bh = box
    proc = subprocess.Popen(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(base),
         "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{bw}x{bh}", "-r", str(fps), "-i", "-",
         "-filter_complex", f"[0:v][1:v]overlay={bx}:{by}:alpha=premultiplied:format=yuv420[v]",
         "-map", "[v]", "-frames:v", str(len(stills)), "-an", *VIDEO_ARGS, "-r", str(fps),
         str(out)],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )  # fmt: skip
    try:
        for s in stills:
            surf, ctx = draw.surface((bw, bh))
            if s.visible:
                draw.paint(ctx, rig.build(s.pose), s.x - bx, s.y - by, s.scale)
            proc.stdin.write(draw.pixels(surf).tobytes())
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg overlay failed for {out}:\n{err}")
    return out


def alone_clip(stills: list[Still], size: tuple[int, int], fps: int, out: Path, under=None) -> Path:
    """The character on the plain background; `under(ctx, i)` may draw beneath it."""
    with FramePipe(out, size, fps) as pipe:
        for i, s in enumerate(stills):
            surf, ctx = draw.surface(size, theme.BG)
            if under is not None:
                under(ctx, i)
            if s.visible:
                draw.paint(ctx, rig.build(s.pose), s.x, s.y, s.scale)
            pipe.write(draw.rgb_frame(surf))
    return out
