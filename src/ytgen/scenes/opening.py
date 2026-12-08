"""The opening puzzle, for the character's demo: a mouthpiece and the tube it feeds (a sketch).

"Your breath is steady, so where does the wobble come from?" The picture keeps to the frame's
upper half; the note stands under the mouthpiece and looks at the places named in `ANCHORS`.
"""

from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    RIGHT,
    UP,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Indicate,
    Line,
    Polygon,
    ValueTracker,
    VGroup,
    VMobject,
    always_redraw,
    there_and_back,
)

from ..visuals import theme
from ..visuals.manim_scene import BeatScene
from .reed import BODY, CANE, GAP, X_END, X_TIP, Y0, P, _mouthpiece, _reed, label, polyline_point

K = 0.42  # the reed scene's mouthpiece, drawn smaller
TIP = P(-5.6, 1.5)  # where the slit sits
_TIP0 = P(X_TIP, Y0 + GAP / 2)


def _put(x: float, y: float) -> np.ndarray:
    """A point of the reed scene's drawing, where it lands in this one."""
    return TIP + K * (P(x, y) - _TIP0)


JOINT_X = _put(X_END, 0)[0]  # where the mouthpiece meets the tube
TUBE_TOP, TUBE_BOTTOM = _put(0, Y0 + 2.4)[1], _put(0, Y0 - 0.37)[1]
BORE_Y = (TUBE_TOP + TUBE_BOTTOM) / 2
REED_AT = _put(-0.6, Y0 - 0.1)
TRACE_Y = -1.15


class Opening(BeatScene):
    ANCHORS = {  # Manim units; the character's cues name these
        "tip": (TIP[0], TIP[1]),
        "reed": (REED_AT[0], REED_AT[1]),
        "reed_label": (-2.1, 0.55),
        "breath": (-1.6, TRACE_Y),
        "wave": (3.3, TRACE_Y),
        "tube": (1.5, BORE_Y),
        "tube_far": (6.6, BORE_Y),
    }

    def construct(self):
        mouthpiece = VGroup(_mouthpiece(), _reed(0.0))
        mouthpiece.scale(K, about_point=_TIP0).shift(TIP - _TIP0)
        tube = Polygon(
            P(JOINT_X, TUBE_TOP), P(7.6, TUBE_TOP), P(7.6, TUBE_BOTTOM), P(JOINT_X, TUBE_BOTTOM),
            fill_color=BODY, fill_opacity=1, stroke_color=theme.MUTED, stroke_width=2,
        ).set_z_index(1)  # fmt: skip
        holes = VGroup(*[
            Circle(radius=0.12, fill_color=theme.BG, fill_opacity=1, stroke_color=theme.MUTED,
                   stroke_width=2).move_to(P(x, BORE_Y + 0.22))
            for x in (0.6, 1.8, 3.0, 4.2, 5.4, 6.6)
        ]).set_z_index(2)  # fmt: skip
        sketch = label("a sketch, not to scale", 22, theme.MUTED).to_corner(UP + P(1, 0), buff=0.35)
        self.play(FadeIn(mouthpiece), FadeIn(tube), FadeIn(holes), FadeIn(sketch), run_time=0.8)

        # The breath: dots that drift in through the slit and down the bore, at a steady pace.
        flow, phase = ValueTracker(0.0), [0.0]
        n_dots = 30
        dots = VGroup(*[Dot(radius=0.045, color=theme.ACCENT_2) for _ in range(n_dots)])
        dots.set_z_index(5)
        route = [P(-7.3, 1.42), TIP, _put(-0.5, Y0 + 0.75), P(JOINT_X, BORE_Y), P(7.6, BORE_Y)]

        def drift(group, dt):
            phase[0] += dt * flow.get_value()
            on = min(1.0, flow.get_value() * 12)
            for k, dot in enumerate(group):
                u = (k / n_dots + phase[0]) % 1.0
                dot.move_to(polyline_point(route, u))
                dot.set_opacity(on * min(1.0, 10 * u, 10 * (1 - u)))

        dots.add_updater(drift)
        self.add(dots)
        self.at("blow", lead_s=0.2)
        self.play(flow.animate.set_value(0.09), run_time=0.8)

        # Two traces of pressure against time: the breath (flat) and the note (a wobble).
        def trace(x0: float, wobble: float, color: str) -> VMobject:
            xs = np.linspace(0, 3.0, 160)
            ys = wobble * np.sin(2 * np.pi * xs / 0.5)
            line = VMobject(stroke_color=color, stroke_width=5)
            line.set_points_smoothly([P(x0 + x, TRACE_Y + y) for x, y in zip(xs, ys, strict=True)])
            return line

        self.at("note", lead_s=0.2)
        wave = trace(1.8, 0.42, theme.ACCENT_2)
        wave_label = label("the note: 175 wobbles a second", 28, theme.ACCENT_2)
        wave_label.next_to(wave, DOWN, buff=0.3)
        self.play(Create(wave), FadeIn(wave_label), run_time=1.0)

        self.at("steady", lead_s=0.3)
        breath = trace(-3.1, 0.0, theme.ACCENT_3)
        breath_label = label("your breath: steady", 28, theme.ACCENT_3)
        breath_label.next_to(breath, DOWN, buff=0.3).align_to(wave_label, DOWN)
        self.play(Create(breath), FadeIn(breath_label), run_time=0.8)

        self.at("where", lead_s=0.1)
        ask = label("?", 96, theme.ACCENT).move_to(P(0.85, TRACE_Y))
        self.play(FadeIn(ask, scale=1.6), run_time=0.5)

        self.at("reed", lead_s=0.15)
        reed_label = label("reed", 28, CANE).move_to(P(-3.9, 0.55))
        self.play(Indicate(mouthpiece[1], color=theme.ACCENT, scale_factor=1.06),
                  FadeIn(reed_label), run_time=0.9)  # fmt: skip

        self.at("higher", lead_s=0.2)
        own = label("on its own it rings near 1600 Hz", 28, CANE)
        own.next_to(reed_label, RIGHT, buff=0.25).align_to(reed_label, DOWN)
        self.play(FadeIn(own), run_time=0.6)

        self.at("else", lead_s=0.1)
        self.play(ask.animate.scale(1.25), rate_func=there_and_back, run_time=0.8)

        self.at("tube", lead_s=0.15)
        tube_label = label("the tube", 30, theme.FG).next_to(tube, UP, buff=0.25).set_x(1.5)
        self.play(tube.animate.set_stroke(theme.ACCENT, 5), FadeIn(tube_label), run_time=0.7)

        # A pulse from the reed down the tube and back, until the scene ends.
        self.at("argue", lead_s=0.5)
        self.play(FadeOut(ask), run_time=0.3)
        p = ValueTracker(0.0)
        pulse = always_redraw(
            lambda: Dot(P(TIP[0] + 0.5 + p.get_value() * (7.3 - TIP[0]), BORE_Y), radius=0.14,
                        color=theme.ACCENT).set_z_index(6)
        )  # fmt: skip
        hint = Line(P(TIP[0] + 0.5, BORE_Y), P(7.6, BORE_Y), color=theme.ACCENT, stroke_width=2)
        hint.set_opacity(0.35).set_z_index(4)
        self.add(pulse)
        self.play(FadeIn(hint), run_time=0.3)
        while self.now < self.ctx.duration_s - 0.3:
            trip = min(1.6, self.ctx.duration_s - self.now - 0.05)
            self.play(p.animate.set_value(1.0), rate_func=there_and_back, run_time=trip)
        self.finish()
