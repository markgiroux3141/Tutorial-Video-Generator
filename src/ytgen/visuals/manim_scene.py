"""Manim scenes timed to the narration.

A scene subclasses `BeatScene` and moves on the narration's clock:

    class Valve(BeatScene):
        def construct(self):
            self.at("blows")            # wait until the narrator says the beat's phrase
            self.play(...)              # animations land on the words
            self.finish()               # hold the last frame to the scene's end

`render` runs the class in-process at the episode's size and rate, then fits the movie to the
scene's exact frame count (ffmpeg), so Manim's own rounding never shifts the timeline.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from manim import Scene, tempconfig

from ..video import fit_clip
from . import theme


class BeatScene(Scene):
    def __init__(self, ctx=None, spec: dict | None = None, **kwargs):
        self.ctx = ctx
        self.spec = spec or {}
        super().__init__(**kwargs)

    # -- the narration's clock -------------------------------------------------------------
    @property
    def now(self) -> float:
        return float(self.renderer.time)

    def beat(self, name: str) -> float:
        return float(self.ctx.beats[name])

    def until(self, t_s: float) -> None:
        """Wait (holding the frame) until scene time `t_s`; no-op if already past it."""
        dt = t_s - self.now
        if dt > 0.5 / self.ctx.fps:
            self.wait(dt)

    def at(self, name: str, lead_s: float = 0.0) -> None:
        """Wait for a beat; `lead_s` > 0 starts that much before the word."""
        self.until(self.beat(name) - lead_s)

    def left_until(self, name: str, minimum: float = 0.3) -> float:
        """Seconds from now to a beat (at least `minimum`): a run_time that ends on the word."""
        return max(minimum, self.beat(name) - self.now)

    def finish(self) -> None:
        self.until(self.ctx.duration_s)


def render(spec: dict, ctx, out: Path) -> Path:
    module, cls_name = spec["scene"].split(":")
    scene_cls = getattr(importlib.import_module(module), cls_name)
    w, h = ctx.size
    media = ctx.work_dir / "manim"
    with tempconfig(
        {
            "pixel_width": w,
            "pixel_height": h,
            "frame_rate": ctx.fps,
            "media_dir": str(media),
            "output_file": out.stem,
            "disable_caching": True,
            "background_color": theme.BG,
            "verbosity": "WARNING",
            "progress_bar": "none",
            "write_to_movie": True,
        }
    ):
        scene = scene_cls(ctx=ctx, spec=spec)
        scene.render()
        movie = Path(scene.renderer.file_writer.movie_file_path)
    return fit_clip(movie, ctx.n_frames, ctx.fps, out)
