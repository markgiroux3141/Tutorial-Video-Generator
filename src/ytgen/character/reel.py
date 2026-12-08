"""A silent test reel: the character runs through its repertoire, each move captioned.

    ytgen note reel [--preview]      -> build/note/reel.mp4

For judging the motion by eye: the idle loop, the eyes following a moving dot, each pose, the
hop, pointing, a walk, and the mouth on a made-up line of phonemes.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..visuals import theme
from . import draw, sheet
from .motion import Performance
from .render import alone_clip

# "So where does the wobble come from?" as timed phonemes, written by hand for the reel (the
# episodes take theirs from the voice).
_LINE = [
    ("s", 0.00, 0.09), ("Q", 0.09, 0.26), ("w", 0.34, 0.40), ("ɛ", 0.40, 0.50), ("ɹ", 0.50, 0.56),
    ("d", 0.60, 0.65), ("ʌ", 0.65, 0.72), ("z", 0.72, 0.79), ("ð", 0.82, 0.86), ("ə", 0.86, 0.92),
    ("w", 0.95, 1.02), ("ɒ", 1.02, 1.16), ("b", 1.16, 1.23), ("ᵊ", 1.23, 1.28), ("l", 1.28, 1.36),
    ("k", 1.42, 1.48), ("ʌ", 1.48, 1.58), ("m", 1.58, 1.67), ("f", 1.72, 1.80), ("ɹ", 1.80, 1.85),
    ("ɒ", 1.85, 1.97), ("m", 1.97, 2.10),
]  # fmt: skip


def reel(out: Path, size: tuple[int, int] = (1920, 1080), fps: int = 30, seed: int = 0) -> Path:
    captions: list[tuple[float, str]] = []
    dot_from, dot_to = 6.0, 11.5

    def dot(t: float) -> tuple[float, float]:
        u = (t - dot_from) / (dot_to - dot_from)
        return 0.40 + 0.26 * math.cos(2 * math.pi * u * 1.5), 0.40 + 0.22 * math.sin(2 * math.pi * u * 2)  # fmt: skip

    total = 43.0
    act = Performance(round(total * fps), fps, size, seed=seed, home=(0.72, 0.80), height=0.42)
    t = 0.0

    def say(text: str, at: float) -> None:
        captions.append((at, text))

    say("enters; idle: breathing, blinks", 0.0)
    act.enter(0.3)
    say("the eyes follow a moving point", dot_from)
    for k in range(int((dot_to - dot_from) * 10)):
        tk = dot_from + k / 10
        act.look(tk, dot(tk), dur=0.12)
    act.look(dot_to, "viewer")
    t = 12.5
    for name in ("curious", "peer", "confused", "thinking", "shrug", "surprised", "happy", "listening"):  # fmt: skip
        say(f"pose: {name}", t)
        act.pose(t, name)
        t += 2.0
    say('"aha": eyes wide, a hop, the flag flicks', t)
    act.pose(t, "aha")
    act.hop(t + 0.05)
    act.pose(t + 1.6, "happy")
    t += 2.8
    say("points at a place, eyes first", t)
    act.pose(t, "neutral")
    act.look(t, (0.22, 0.30))
    act.point(t + 0.12, (0.22, 0.30), until=t + 2.0)
    act.look(t + 2.0, (0.97, 0.55))
    act.point(t + 2.1, (0.97, 0.55), until=t + 3.6)
    act.look(t + 3.6, "viewer")
    t += 4.4
    say("walks over, and back", t)
    act.look(t, (0.2, 0.6))
    act.move(t + 0.1, 0.36, dur=1.3)
    act.look(t + 1.8, (0.9, 0.6))
    act.move(t + 1.9, 0.72, dur=1.3)
    act.look(t + 3.3, "viewer")
    t += 4.0
    say('talks: "So where does the wobble come from?"', t)
    act.pose(t, "talking")
    act.say(t + 0.4, _LINE)
    act.pose(t + 2.7, "curious")
    act.say(t + 3.6, _LINE)
    act.pose(t + 6.0, "neutral")
    act.leave(total - 0.7)
    stills = act.stills()

    w, h = size
    k = h / 1080

    def under(ctx, i: int) -> None:
        now = i / fps
        text = [c for at, c in captions if at <= now][-1]
        sheet.text(ctx, text, 0.06 * w, 0.12 * h, 44 * k, theme.FG, bold=True)
        sheet.text(ctx, "the note: motion test reel (silent)", 0.06 * w, 0.17 * h, 26 * k, theme.MUTED)  # fmt: skip
        sheet.line(ctx, 0, 0.85 * h, w, 0.85 * h, "#262b34", 2 * k, [8 * k, 8 * k])
        sheet.text(ctx, "captions' band", 0.06 * w, 0.89 * h, 20 * k, "#3a404a")
        if dot_from <= now <= dot_to:
            x, y = dot(now)
            ctx.arc(x * w, y * h, 9 * k, 0, 2 * math.pi)
            ctx.set_source_rgb(*draw.rgb(theme.ACCENT))
            ctx.fill()

    return alone_clip(stills, size, fps, out, under)
