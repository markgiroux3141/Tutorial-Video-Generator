"""Scene visuals. Each kind renders a clip of an exact number of frames.

A renderer gets (spec, ctx, out) where ctx carries the size, fps, frame count, the scene's words,
its beats (seconds from the scene's start), the episode's assets and the scene's timeline row.

Kinds:
  blank, title, text      still cards (matplotlib)
  manim                   a Manim scene class: {scene: "module:Class", ...its own params}
  reed_phase, reed_scope  data scenes driven by a Tutti probe (matplotlib -> FramePipe)
  oboe_keys               the oboe playing a passage: keys, holes, the wave in the bore (Cairo)
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..tts.base import Word
from ..video import still_clip
from . import cards


@dataclass
class Ctx:
    size: tuple[int, int]
    fps: int
    n_frames: int
    words: list[Word]  # scene-relative times
    beats: dict[str, float]  # beat name -> seconds from the scene's start
    work_dir: Path
    assets: dict[str, Path] = field(default_factory=dict)
    row: dict = field(default_factory=dict)  # the scene's timeline row

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps


def _still(draw: Callable) -> Callable:
    def render(spec: dict, ctx: Ctx, out: Path) -> Path:
        png = draw(spec, ctx.size, out.with_suffix(".png"))
        return still_clip(png, ctx.n_frames, ctx.fps, out)

    return render


def _lazy(module: str, func: str) -> Callable:
    """Import heavy renderers (Manim, the data scenes) only when a scene uses them."""

    def render(spec: dict, ctx: Ctx, out: Path) -> Path:
        return getattr(importlib.import_module(module, __name__), func)(spec, ctx, out)

    return render


RENDERERS: dict[str, Callable[[dict, Ctx, Path], Path]] = {
    "blank": _still(cards.blank_card),
    "title": _still(cards.title_card),
    "text": _still(cards.text_card),
    "manim": _lazy(".manim_scene", "render"),
    "reed_phase": _lazy(".reed_data", "render_phase"),
    "reed_scope": _lazy(".reed_data", "render_scope"),
    "oboe_keys": _lazy(".oboe_keys", "render"),
}


def render(spec: dict, ctx: Ctx, out: Path) -> Path:
    kind = spec.get("kind", "blank")
    if kind not in RENDERERS:
        raise ValueError(f"unknown visual kind {kind!r}; known: {sorted(RENDERERS)}")
    return RENDERERS[kind](spec, ctx, out)
