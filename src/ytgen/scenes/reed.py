"""The reed episode's Manim scenes: the valve, its equations, the bore (a sketch).

Drawn values that are not to scale say so on screen. Physical values shown are Tutti's clarinet's
(tutti/woodwind/clarinet.py: EMBOUCHURE, REED) with their sources.
"""

from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    DashedLine,
    Dot,
    DoubleArrow,
    Ellipse,
    FadeIn,
    FadeOut,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    Rectangle,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    Write,
    always_redraw,
)

from ..visuals import theme
from ..visuals.manim_scene import BeatScene

CANE = "#d9b56b"
CANE_EDGE = "#b08a45"
BODY = "#262b34"


def label(text: str, size: float = 30, color: str = theme.FG, **kw) -> Text:
    return Text(text, font=theme.font_family(), font_size=size, color=color, **kw)


def P(x: float, y: float) -> np.ndarray:
    return np.array([x, y, 0.0])


def polyline_point(pts: list[np.ndarray], u: float) -> np.ndarray:
    """The point a fraction u along a polyline (by length)."""
    seg = [np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    total = sum(seg)
    s = u * total
    for (a, b), length in zip(zip(pts[:-1], pts[1:], strict=True), seg, strict=True):
        if s <= length:
            return a + (b - a) * (s / length)
        s -= length
    return pts[-1]


# -- the valve ---------------------------------------------------------------------------------
X_TIP, X_CLAMP, X_END = -2.9, 2.4, 6.3
GAP = 0.9  # the drawn tip opening, h0 (not to scale)
Y0 = -0.6  # the reed's top surface at rest


def _s(x: np.ndarray) -> np.ndarray:
    """0 at the clamp, 1 at the tip: where the free reed bends."""
    return np.clip((X_CLAMP - x) / (X_CLAMP - X_TIP), 0, None)


def _lay_y(x: np.ndarray) -> np.ndarray:
    return Y0 + GAP * _s(x) ** 2


def _reed_top(x: np.ndarray, d: float) -> np.ndarray:
    return Y0 + d * _s(x) ** 2


def _reed(d: float) -> Polygon:
    xs = np.linspace(X_TIP, X_END, 90)
    top = _reed_top(xs, d)
    bottom = top - (0.07 + 0.30 * (xs - X_TIP) / (X_END - X_TIP))
    pts = [P(x, y) for x, y in zip(xs, top, strict=True)]
    pts += [P(x, y) for x, y in zip(xs[::-1], bottom[::-1], strict=True)]
    return Polygon(
        *pts, fill_color=CANE, fill_opacity=1, stroke_color=CANE_EDGE, stroke_width=2
    ).set_z_index(2)


def _mouthpiece() -> Polygon:
    xs = np.linspace(X_TIP, X_END, 60)
    pts = [P(x, y) for x, y in zip(xs, _lay_y(xs), strict=True)]
    pts += [P(X_END, Y0 + 2.4), P(-1.0, Y0 + 2.05), P(X_TIP - 0.45, Y0 + GAP + 0.3)]
    return Polygon(
        *pts, fill_color=BODY, fill_opacity=1, stroke_color=theme.MUTED, stroke_width=2
    ).set_z_index(1)


class ReedValve(BeatScene):
    def construct(self):
        d = ValueTracker(0.0)  # the tip's deflection toward the lay (drawn units)
        push = ValueTracker(0.0)  # the mouth pressure's arrows, 0..1
        flow = ValueTracker(0.0)  # the particles' speed (loops per second)

        mouthpiece = _mouthpiece()
        reed = always_redraw(lambda: _reed(d.get_value()))
        mp_label = label("mouthpiece", 30, theme.MUTED).move_to(P(2.6, Y0 + 1.45)).set_z_index(6)
        reed_label = label("reed", 30, CANE).move_to(P(1.3, Y0 - 0.65))
        self.play(FadeIn(mouthpiece), FadeIn(reed), run_time=1.0)
        self.play(FadeIn(mp_label), FadeIn(reed_label), run_time=0.6)

        self.at("ligature", lead_s=0.2)
        lig = Rectangle(width=1.6, height=3.4, stroke_color=theme.FG, stroke_width=3)
        lig.move_to(P(4.7, Y0 + 0.75)).set_z_index(3)
        lig_label = label("ligature", 28).next_to(lig, UP, buff=0.15)
        self.play(Create(lig), FadeIn(lig_label), run_time=0.8)

        self.at("lay", lead_s=0.2)
        xs = np.linspace(X_TIP, X_CLAMP, 40)
        lay = VMobject(stroke_color=theme.LAY, stroke_width=7).set_z_index(3)
        lay.set_points_as_corners([P(x, y) for x, y in zip(xs, _lay_y(xs), strict=True)])
        lay_label = label("the lay", 30, theme.LAY).move_to(P(-0.3, Y0 + 1.15))
        self.play(Create(lay), FadeIn(lay_label), run_time=0.9)

        self.at("slit", lead_s=0.3)

        def gap_arrow():
            y_reed = _reed_top(np.array([X_TIP]), d.get_value())[0]
            return DoubleArrow(
                P(X_TIP - 0.3, y_reed), P(X_TIP - 0.3, Y0 + GAP), buff=0, stroke_width=3,
                color=theme.FG, tip_length=0.15, max_tip_length_to_length_ratio=0.45,
            ).set_z_index(4)  # fmt: skip

        arrow = always_redraw(gap_arrow)
        h0_label = MathTex(r"h_0 = 0.6\ \mathrm{mm}", color=theme.FG, font_size=40)
        h0_label.next_to(P(X_TIP - 0.3, Y0 + GAP / 2), LEFT, buff=0.2)
        note = label("(drawn 15x larger)", 22, theme.MUTED).next_to(h0_label, DOWN, 0.1)
        self.play(FadeIn(arrow), Write(h0_label), FadeIn(note), run_time=0.9)

        self.at("blows", lead_s=0.2)
        lip = Ellipse(width=1.7, height=0.55, fill_color=theme.ACCENT_3, fill_opacity=0.85,
                      stroke_width=0).move_to(P(-1.35, Y0 - 0.55)).set_z_index(3)  # fmt: skip
        lip_label = label("lip", 26).next_to(lip, DOWN, buff=0.12)
        mouth_label = (
            VGroup(label("mouth", 30), MathTex("p_m", color=theme.ACCENT_3, font_size=44))
            .arrange(RIGHT, buff=0.2)
            .move_to(P(-4.6, Y0 - 1.5))
        )

        def pressure_arrows():
            out = VGroup()
            for x in (X_TIP + 0.15, X_TIP + 0.45):
                y_under = _reed_top(np.array([x]), d.get_value())[0] - 0.08
                length = 0.25 + 0.75 * push.get_value()
                out.add(Arrow(P(x, y_under - length), P(x, y_under), buff=0, stroke_width=6,
                              color=theme.ACCENT_3, max_tip_length_to_length_ratio=0.4))  # fmt: skip
            return out.set_opacity(min(1.0, push.get_value() * 3)).set_z_index(4)

        arrows = always_redraw(pressure_arrows)
        self.add(arrows)
        self.play(FadeIn(lip), FadeIn(lip_label), FadeIn(mouth_label),
                  push.animate.set_value(0.4), run_time=0.9)  # fmt: skip

        self.at("push", lead_s=0.1)
        self.play(d.animate.set_value(0.3 * GAP), push.animate.set_value(0.7), run_time=1.0)

        # The air: particles from the mouth through the slit, into the mouthpiece.
        n_dots, phase = 26, [0.0]
        dots = VGroup(*[Dot(radius=0.055, color=theme.ACCENT_2) for _ in range(n_dots)])
        dots.set_z_index(5)

        def path() -> list[np.ndarray]:
            y_slit = Y0 + (d.get_value() + GAP) / 2
            return [P(-7.3, Y0 + 0.2), P(X_TIP - 0.5, y_slit), P(X_TIP + 0.5, y_slit + 0.05),
                    P(-0.5, Y0 + 0.75), P(2.1, Y0 + 1.0), P(6.0, Y0 + 1.0)]  # fmt: skip

        def move(group, dt):
            phase[0] += dt * flow.get_value()
            pts = path()
            on = min(1.0, flow.get_value() * 5)
            for k, dot in enumerate(group):
                u = (k / n_dots + phase[0]) % 1.0
                dot.move_to(polyline_point(pts, u))
                dot.set_opacity(on * min(1.0, 8 * u, 8 * (1 - u)))

        dots.add_updater(move)
        self.add(dots)
        self.at("rush", lead_s=0.1)
        to_bore = label("to the bore", 26, theme.ACCENT_2).move_to(P(2.6, Y0 + 2.75)).set_z_index(6)
        self.play(flow.animate.set_value(0.22), FadeIn(to_bore), run_time=0.8)

        self.at("narrower", lead_s=0.3)
        self.play(d.animate.set_value(0.68 * GAP), push.animate.set_value(1.0),
                  flow.animate.set_value(0.15), FadeOut(h0_label), FadeOut(note),
                  run_time=1.2)  # fmt: skip
        h_label = MathTex("h", color=theme.FG, font_size=44)
        h_label.next_to(P(X_TIP - 0.3, Y0 + GAP * 0.84), LEFT, buff=0.2)
        self.play(FadeIn(h_label), run_time=0.4)

        self.at("valve", lead_s=0.2)
        title = label("a valve that the breath closes", 44, theme.ACCENT).to_edge(UP, buff=0.5)
        self.play(Write(title), run_time=1.0)
        self.finish()


# -- the equations -----------------------------------------------------------------------------
class ReedEquations(BeatScene):
    def construct(self):
        col = {"g": theme.ACCENT_3, "p": theme.ACCENT_2, "h": theme.ACCENT}
        eq1 = MathTex(r"\ddot{x}", "+", r"g\,\dot{x}", "+", r"\omega_r^2\,x", "=",
                      r"-\,\frac{p_m - p}{\mu}", font_size=64, color=theme.FG)  # fmt: skip
        eq1.move_to(UP * 2.75)
        aux = (
            VGroup(
                MathTex(r"h = h_0 + x", font_size=40, color=theme.MUTED),
                MathTex(r"\mu = \frac{p_M}{h_0\,\omega_r^2}", font_size=40, color=theme.MUTED),
            )
            .arrange(DOWN, buff=0.35, aligned_edge=LEFT)
            .move_to(RIGHT * 4.6 + DOWN * 0.05)
        )

        self.at("spring", lead_s=0.4)
        lhs = VGroup(*eq1[:5])
        spring = label("a mass on a spring", 28, theme.MUTED).next_to(lhs, UP, buff=0.25)
        self.play(Write(lhs), FadeIn(spring), run_time=1.3)
        self.play(FadeIn(aux), run_time=0.6)

        self.at("difference", lead_s=0.2)
        self.play(Write(VGroup(*eq1[5:])), run_time=1.0)
        self.play(eq1[6].animate.set_color(col["p"]), run_time=0.4)
        diff = label("mouth minus mouthpiece", 28, col["p"]).next_to(eq1[6], UP, buff=0.2)
        self.play(FadeIn(diff), run_time=0.5)

        self.at("lip", lead_s=0.1)
        lip = label("the lip's damping", 28, col["g"]).next_to(eq1[2], DOWN, buff=0.25)
        self.play(eq1[2].animate.set_color(col["g"]), FadeIn(lip), run_time=0.6)
        self.play(Indicate(eq1[2], color=col["g"]), run_time=0.8)

        self.at("bernoulli", lead_s=0.3)
        eq2 = MathTex("U", "=", "w", r"\,", "h", r"\,", r"\sqrt{\frac{2\,|p_m - p|}{\rho}}",
                      font_size=64, color=theme.FG).move_to(LEFT * 1.6 + DOWN * 0.05)  # fmt: skip
        bern = label("Bernoulli: the flow through the slit", 28, theme.MUTED)
        bern.next_to(eq2, UP, buff=0.3)
        self.play(Write(eq2), FadeIn(bern), run_time=1.3)

        self.at("height", lead_s=0.1)
        self.play(eq2[4].animate.set_color(col["h"]), Indicate(eq2[4], color=col["h"]),
                  run_time=0.8)  # fmt: skip
        self.at("sqrt", lead_s=0.1)
        self.play(eq2[6].animate.set_color(col["p"]), Indicate(eq2[6], color=col["p"]),
                  run_time=0.9)  # fmt: skip

        self.at("numbers", lead_s=0.3)
        rows = [
            (r"h_0", "0.6 mm", "Dalmont, Gilbert & Ollivier 2003"),
            (r"p_M", "6 kPa", "Dalmont et al. 2003 (closing pressure)"),
            (r"w", "13.3 mm", "Dalmont et al. 2003 (slit width)"),
            (r"f_r,\ g", "1600 Hz, 9550 /s", "design: tuned on Tutti's phrase bench"),
        ]
        table = VGroup()
        sources = VGroup()
        for sym, val, src in rows:
            s = MathTex(sym, font_size=40, color=theme.FG)
            v = label(val, 28)
            r = label(src, 24, theme.MUTED)
            line = VGroup(s, v, r)
            s.move_to(LEFT * 5.0)
            v.next_to(LEFT * 3.9, RIGHT, buff=0)
            r.next_to(LEFT * 0.9, RIGHT, buff=0)
            table.add(line)
            sources.add(r)
        table.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to(DOWN * 2.7)
        for line in table:  # keep the columns aligned after arranging
            line[1].set_x(line[0].get_x() + 1.9, direction=LEFT)
            line[2].set_x(line[0].get_x() + 5.0, direction=LEFT)
        self.play(LaggedStart(*[FadeIn(r, shift=0.1 * UP) for r in table], lag_ratio=0.25),
                  run_time=1.6)  # fmt: skip

        self.at("dalmont", lead_s=0.1)
        self.play(*[sources[k].animate.set_color(theme.ACCENT) for k in range(3)], run_time=0.6)
        self.finish()


# -- the bore (a sketch) -------------------------------------------------------------------------
class BoreSketch(BeatScene):
    def construct(self):
        x0, x1, yc, r = -5.6, 5.0, -0.6, 0.55  # the tube from the reed to the open end
        n_cells = 28
        xs = np.linspace(x0, x1, n_cells + 1)

        tube = VGroup(
            Line(P(x0, yc + r), P(x1, yc + r), color=theme.FG, stroke_width=4),
            Line(P(x0, yc - r), P(x1, yc - r), color=theme.FG, stroke_width=4),
        )
        reed = Rectangle(width=0.5, height=2 * r + 0.3, fill_color=CANE, fill_opacity=1,
                         stroke_width=0).move_to(P(x0 - 0.25, yc))  # fmt: skip
        reed_label = label("reed", 26, CANE).next_to(reed, DOWN, buff=0.2)
        end_label = label("open end", 26, theme.MUTED).next_to(P(x1, yc - r), DOWN, buff=0.2)
        self.play(Create(tube), FadeIn(reed), FadeIn(reed_label), FadeIn(end_label),
                  run_time=1.2)  # fmt: skip

        self.at("slices", lead_s=0.3)
        ticks = VGroup(*[Line(P(x, yc - r), P(x, yc + r), color=theme.MUTED, stroke_width=1.5)
                         for x in xs])  # fmt: skip
        slices = label("slices about 4 mm long, 96 000 steps a second", 28, theme.MUTED)
        slices.next_to(tube, DOWN, buff=0.9)
        self.play(LaggedStart(*[Create(t) for t in ticks], lag_ratio=0.04), FadeIn(slices),
                  run_time=1.4)  # fmt: skip

        p = ValueTracker(-10.0)  # the pulse's unfolded position (off the tube: no pulse)
        width, length = 0.45, x1 - x0

        def pressure(x: np.ndarray) -> np.ndarray:
            c = x0 + p.get_value()
            # the image method: an open end reflects the pulse upside down
            return np.exp(-(((x - c) / width) ** 2)) - np.exp(-(((x - (2 * x1 - c)) / width) ** 2))

        def node_dots():
            vals = pressure(xs)
            out = VGroup()
            for x, v in zip(xs, vals, strict=True):
                color = theme.ACCENT_2 if v >= 0 else theme.ACCENT_3
                out.add(Dot(P(x, yc), radius=0.06 + 0.07 * abs(v), color=color))
            return out.set_z_index(3)

        self.at("nodes", lead_s=0.2)
        dots = always_redraw(node_dots)
        nodes_label = label("pressure at the joints", 28, theme.ACCENT_2)
        nodes_label.next_to(tube, UP, buff=0.25).set_x(-3.0)
        self.play(FadeIn(dots), FadeIn(nodes_label), run_time=0.7)

        self.at("flow", lead_s=0.2)
        flows = VGroup(*[Arrow(P(a + 0.06, yc + 0.28), P(b - 0.06, yc + 0.28), buff=0,
                               stroke_width=3, color=theme.ACCENT, tip_length=0.1)
                         for a, b in zip(xs[:-1], xs[1:], strict=True)])  # fmt: skip
        flow_label = label("air flow between them", 28, theme.ACCENT)
        flow_label.next_to(tube, UP, buff=0.25).set_x(2.6)
        self.play(LaggedStart(*[FadeIn(f) for f in flows], lag_ratio=0.03), FadeIn(flow_label),
                  run_time=1.0)  # fmt: skip

        self.at("hole", lead_s=0.2)
        hx = xs[19] + (xs[20] - xs[19]) / 2
        chimney = VGroup(
            Line(P(hx - 0.18, yc + r), P(hx - 0.18, yc + r + 0.5), color=theme.FG, stroke_width=4),
            Line(P(hx + 0.18, yc + r), P(hx + 0.18, yc + r + 0.5), color=theme.FG, stroke_width=4),
        )
        hole_label = label("a tone hole: a side branch", 26).next_to(chimney, UP, buff=0.15)
        self.play(Create(chimney), FadeIn(hole_label), FadeOut(nodes_label),
                  FadeOut(flow_label), run_time=0.8)  # fmt: skip

        # The pressure along the bore, drawn above it.
        base = yc + 2.4

        def graph():
            gx = np.linspace(x0, x1, 300)
            g = VMobject(stroke_color=theme.ACCENT_2, stroke_width=4)
            g.set_points_smoothly([P(x, base + 0.8 * v) for x, v in zip(gx, pressure(gx),
                                                                         strict=True)])  # fmt: skip
            return g

        self.at("pulse", lead_s=0.1)
        axis = DashedLine(P(x0, base), P(x1, base), color=theme.MUTED, stroke_width=1.5)
        p_label = label("pressure along the bore", 24, theme.MUTED).next_to(axis, UP, buff=0.9)
        p_label.set_x(x0 + 2.0)
        p.set_value(0.0)
        curve = always_redraw(graph)
        self.play(FadeIn(axis), FadeIn(p_label), FadeIn(curve), FadeOut(hole_label),
                  run_time=0.4)  # fmt: skip
        self.play(p.animate.set_value(length), run_time=self.left_until("reflect", 0.8),
                  rate_func=lambda t: t)  # fmt: skip
        flipped = label("upside down", 26, theme.ACCENT_3).next_to(P(x1 - 1.2, base - 0.9), DOWN)
        self.add(flipped)
        self.play(p.animate.set_value(2 * length - 0.3), FadeOut(flipped),
                  run_time=self.left_until("back", 1.0) + 0.3, rate_func=lambda t: t)  # fmt: skip
        self.play(Indicate(reed, color=theme.ACCENT_3, scale_factor=1.15), run_time=0.7)
        p.set_value(-10.0)

        self.at("sketch", lead_s=0.2)
        sketch = label("a sketch: the real clarinet has 24 holes and a bell", 28, theme.ACCENT)
        sketch.to_edge(DOWN, buff=0.5)
        self.play(FadeIn(sketch), FadeOut(slices), run_time=0.7)
        self.finish()
