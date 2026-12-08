"""oboe_keys: Tutti's oboe playing a passage, with its keys, its holes and the wave inside it.

A data scene driven by probes/oboe_passage.py, which plays the passage exactly as Tutti's own
script renders it and keeps the simulation's state. Everything that moves is that state:

- the buttons: the simulation's 16 controls (fingers, the half-hole, pinky keys, octave keys),
  each as far down as the player model has it at that instant;
- the pads and fingertips over the 21 holes, at the heights the keys' links give them;
- the colour in the bore: the pressure along the tube, slowed down so that one cycle of the note
  takes 1 / STROBE_HZ seconds. It is the first three harmonics of the simulated mouthpiece
  pressure carried along the engine's own tube (solved as a linear system in the probe), with
  the holes as open as they are at that instant; the reed's opening is the simulated one at the
  same point of the cycle;
- the lanes: the played notes with the pitch measured in the mouthpiece drawn over them, the
  breath, and the reed's opening (its least and most over each 1/60 s).

What is a diagram and says so on screen: the tube is the simulation's (lengths to scale), but
its widths are drawn WIDE x, every hole is drawn on top, and the buttons stand for controls:
the simulation has links from controls to holes, not an oboe's levers and rods.

Spec: {kind: oboe_keys, asset: <a probe npz>, title, subtitle}. The passage starts at the
scene's "sound" beat (the sound insert), or at `at_s`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cairo
import numpy as np

from ..character.draw import pixels, rgb, surface
from ..video import FramePipe
from . import theme

W, H = 1920, 1080  # the canvas the layout is written in
X0, X1 = 150.0, 1830.0  # the reed's tip, the bell's end
CY = 450.0  # the bore's axis
WIDE = 2.0  # widths are drawn this many times their scale
STROBE_HZ = 1.5  # cycles of the slowed wave per second of video
ROW_KEYS, ROW_FINGERS = 168.0, 250.0
FINGERS = ("L1", "HH", "L2", "L3", "R1", "R2", "R3")
LABEL = {"HH": "half"}
NOW_X, PPS = 640.0, 250.0  # the lanes: where "now" is, pixels per second
ROLL = (650.0, 850.0)
BREATH = (892.0, 940.0)
REED = (962.0, 1010.0)
LANE_X = (110.0, 1870.0)
GAMMA = 0.45  # the colour's compression: the cone's pressure falls fast away from the reed
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

WOOD, WOOD_EDGE = "#2e2620", "#5d4f40"
STAPLE, CANE = "#8a7447", "#dcc48d"
AIR = "#0b0f16"
HOT, COLD = "#ffb45e", "#4fb0f0"  # above and below the room's pressure
PAD, FINGER = "#c9a25a", "#e6c9ad"


def note_name(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def mix(a: str, b: str, u: float) -> tuple[float, float, float]:
    ca, cb = rgb(a), rgb(b)
    return tuple(x + (y - x) * u for x, y in zip(ca, cb, strict=True))


class Take:
    """The probe's data, with what the drawing needs worked out once."""

    def __init__(self, path: Path):
        d = np.load(path)
        self.meta = json.loads(str(d["meta"]))
        self.fs, self.fs_ctl, self.fs_wave = int(d["fs"]), int(d["fs_ctl"]), int(d["fs_wave"])
        self.seconds = float(d["seconds"])
        self.pressed, self.hole_h, self.hole_open = d["pressed"], d["hole_h_m"], d["hole_open"]
        self.mouth, self.tongue = d["mouth_pa"], d["tongue"]
        self.reed = d["reed"]
        self.reed_max = float(np.percentile(self.reed, 99.9))
        self.f0 = d["f0_hz"].astype(float)
        self.node_x = d["node_x_m"]
        # The wave, with each frame's clock set where the mouthpiece's fundamental peaks, so
        # that the slowed picture runs on smoothly from one analysis frame to the next.
        wave = d["wave"].astype(np.complex128)
        self.theta = np.angle(wave[0, :, 0])
        for h in range(wave.shape[0]):
            wave[h] *= np.exp(-1j * (h + 1) * self.theta)[:, None]
        self.wave = wave
        loud = np.abs(wave).sum(axis=0).max(axis=1)
        self.p_ref = float(np.percentile(loud[self.f0 > 0], 90))
        hop = self.fs // self.fs_wave
        n = len(self.reed) // hop
        blocks = self.reed[: n * hop].reshape(n, hop)
        self.reed_lo, self.reed_hi = blocks.min(axis=1), blocks.max(axis=1)
        self.note_t, self.note_dur = d["note_t_s"], d["note_dur_s"]
        self.note_midi, self.note_slurred = d["note_midi"], d["note_slurred"]
        self.bar_t, self.bar_no = d["bar_t_s"], d["bar_no"]
        self.prof_x, self.prof_r = d["profile_x_m"], d["profile_r_m"]
        self.hole_x, self.hole_b, self.hole_t = d["hole_x_m"], d["hole_b_m"], d["hole_t_m"]
        self.controls, self.holes = self.meta["controls"], self.meta["holes"]
        self.length = float(self.prof_x[-1])
        self.sx = (X1 - X0) / self.length
        self.sy = self.sx * WIDE
        self.sounding = np.abs(wave[0, :, 0]) > 0.08 * self.p_ref
        # The wall, for the drawing only: as thick as the finger holes' chimneys are long
        # (9.5 mm on the upper joint, 8.5 mm on the lower), thinning into the bell. The keyed
        # holes' shorter chimneys are drawn as seats cut into it.
        bell = float(self.meta["bell_x_m"])
        self.wall_x = np.array([0.0, 0.26, 0.32, bell - 0.02, bell + 0.03, self.length])
        self.wall_t = np.array([9.5e-3, 9.5e-3, 8.5e-3, 8.5e-3, 6.5e-3, 3.5e-3])

    # -- geometry ---------------------------------------------------------------------------
    def x(self, x_m):
        return X0 + np.asarray(x_m) * self.sx

    def r(self, x_m):
        return np.interp(x_m, self.prof_x, self.prof_r)

    def wall(self, x_m):
        return np.interp(x_m, self.wall_x, self.wall_t)

    def top(self, h: int) -> float:
        """The y of hole h's top: the bore's wall plus the chimney's own length."""
        return CY - (float(self.r(self.hole_x[h])) + float(self.hole_t[h])) * self.sy

    def shade(self, v: float) -> tuple[tuple[float, float, float], float]:
        """A pressure (in p_ref) as a colour and how strong it is (0 .. 1)."""
        u = min(abs(float(v)), 1.0) ** GAMMA
        return mix(AIR, HOT if v > 0 else COLD, u), u

    # -- time -------------------------------------------------------------------------------
    def ctl(self, t: float) -> int:
        return int(np.clip(round(t * self.fs_ctl), 0, len(self.mouth) - 1))

    def frame(self, t: float) -> int:
        return int(np.clip(round(t * self.fs_wave), 0, len(self.f0) - 1))

    def field(self, t: float) -> np.ndarray:
        """The slowed pressure at every node (Pa), 0 when nothing sounds."""
        fi = self.frame(t)
        if t < 0 or t > self.seconds or self.f0[fi] <= 0:
            return np.zeros(len(self.node_x))
        phi = 2 * math.pi * STROBE_HZ * t
        return sum((self.wave[h, fi] * np.exp(1j * (h + 1) * phi)).real for h in range(len(self.wave)))  # fmt: skip

    def reed_now(self, t: float) -> float:
        """The reed's opening (0 .. 1 of its largest) at the slowed wave's point of the cycle."""
        fi = self.frame(t)
        c = fi * (self.fs // self.fs_wave)
        f = self.f0[fi]
        if t < 0 or t > self.seconds or f <= 0:
            return float(self.reed[min(max(c, 0), len(self.reed) - 1)]) / self.reed_max
        period = 1 / f
        tau = ((2 * math.pi * STROBE_HZ * t - self.theta[fi]) / (2 * math.pi * f)) % period
        start = c - int(0.015 * self.fs)  # the probe's analysis window starts here
        i = start + round((tau + 3 * period) * self.fs)
        return float(self.reed[min(max(i, 0), len(self.reed) - 1)]) / self.reed_max

    def note_at(self, t: float) -> int | None:
        on = np.flatnonzero((self.note_t <= t) & (t < self.note_t + self.note_dur))
        return int(on[-1]) if len(on) else None


# -- drawing helpers ---------------------------------------------------------------------------
def text(ctx, s: str, x: float, y: float, size: float, color: str, align: str = "left",
         bold: bool = False, alpha: float = 1.0) -> None:  # fmt: skip
    ctx.select_font_face(theme.font_family(), cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)  # fmt: skip
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "right":
        x -= ext.x_advance
    elif align == "center":
        x -= ext.x_advance / 2
    ctx.set_source_rgba(*rgb(color), alpha)
    ctx.move_to(x, y)
    ctx.show_text(s)


def pill(ctx, x: float, y: float, w: float, h: float) -> None:
    """A rounded bar centred on (x, y)."""
    r = min(w, h) / 2
    ctx.new_sub_path()
    ctx.arc(x - w / 2 + r, y, r, math.pi / 2, 3 * math.pi / 2)
    ctx.arc(x + w / 2 - r, y, r, -math.pi / 2, math.pi / 2)
    ctx.close_path()


def spread(xs: list[float], gap: float) -> list[float]:
    """The same places in order, at least `gap` apart, moved as little as that needs."""
    order = np.argsort(xs)
    p = np.array(xs, float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(p)):
            short = gap - (p[i] - p[i - 1])
            if short > 1e-6:
                p[i - 1] -= short / 2
                p[i] += short / 2
                moved = True
        if not moved:
            break
    out = np.empty(len(p))
    out[order] = p
    return list(out)


class Scene:
    def __init__(self, take: Take, spec: dict):
        self.k, self.spec = take, spec
        k = take
        self.pad_y, self.kind = {}, k.meta["kind"]
        # each control's button: over the holes it closes, the keys in one row, the fingers
        # in another
        self.at: dict[str, tuple[float, float]] = {}
        for row, names in ((ROW_KEYS, [c for c in k.controls if c not in FINGERS]),
                           (ROW_FINGERS, [c for c in k.controls if c in FINGERS])):  # fmt: skip
            want = []
            for c in names:
                mine = [i for i, ln in enumerate(k.meta["links"]) if c in ln]
                first = [i for i in mine if k.meta["standing"][i] == "O"] or mine
                want.append(float(np.mean(k.x(k.hole_x[first]))))
            for c, x in zip(names, spread(want, 86.0), strict=True):
                self.at[c] = (x, row)

    # -- the tube ---------------------------------------------------------------------------
    def _bore_path(self, ctx) -> None:
        """The air: the bore, and every hole's chimney up to its top."""
        k = self.k
        xs = k.prof_x
        ctx.new_path()
        ctx.move_to(k.x(xs[0]), CY - k.r(xs[0]) * k.sy)
        for x in xs[1:]:
            ctx.line_to(k.x(x), CY - k.r(x) * k.sy)
        for x in xs[::-1]:
            ctx.line_to(k.x(x), CY + k.r(x) * k.sy)
        ctx.close_path()
        for h, (x, b) in enumerate(zip(k.hole_x, k.hole_b, strict=True)):
            ctx.rectangle(k.x(x) - b * k.sx, k.top(h), 2 * b * k.sx, CY - k.top(h))

    def tube(self, ctx, t: float) -> None:
        k = self.k
        up, bell = k.meta["upper_joint_x_m"], k.meta["bell_x_m"]
        # the breath in the mouth, around the reed
        breath = float(k.mouth[k.ctl(t)]) / 7000.0 if 0 <= t <= k.seconds else 0.0
        glow = cairo.RadialGradient(X0 - 30, CY, 4, X0 - 30, CY, 95)
        glow.add_color_stop_rgba(0, *rgb(theme.ACCENT_3), 0.7 * min(breath, 1.0))
        glow.add_color_stop_rgba(1, *rgb(theme.ACCENT_3), 0.0)
        ctx.set_source(glow)
        ctx.arc(X0 - 30, CY, 95, 0, 2 * math.pi)
        ctx.fill()
        # the wood
        xs = k.prof_x[k.prof_x >= up]
        ctx.new_path()
        ctx.move_to(k.x(xs[0]), CY - (k.r(xs[0]) + k.wall(xs[0])) * k.sy)
        for x in xs[1:]:
            ctx.line_to(k.x(x), CY - (k.r(x) + k.wall(x)) * k.sy)
        for x in xs[::-1]:
            ctx.line_to(k.x(x), CY + (k.r(x) + k.wall(x)) * k.sy)
        ctx.close_path()
        ctx.set_source_rgb(*rgb(WOOD))
        ctx.fill_preserve()
        ctx.set_source_rgb(*rgb(WOOD_EDGE))
        ctx.set_line_width(2)
        ctx.stroke()
        for h in range(len(k.holes)):  # the keyed holes' seats
            x, surface_y = k.hole_x[h], CY - (k.r(k.hole_x[h]) + k.wall(k.hole_x[h])) * k.sy
            if k.top(h) > surface_y + 1:
                half = k.hole_b[h] * k.sx + 9
                ctx.rectangle(k.x(x) - half, surface_y - 2, 2 * half, k.top(h) - surface_y + 2)
                ctx.set_source_rgb(*rgb(theme.BG))
                ctx.fill()
        ctx.set_source_rgb(*rgb(WOOD_EDGE))
        for xj in (bell,):  # the bell's joint
            ctx.move_to(k.x(xj), CY - (k.r(xj) + k.wall(xj)) * k.sy)
            ctx.line_to(k.x(xj), CY + (k.r(xj) + k.wall(xj)) * k.sy)
            ctx.stroke()
        # the staple, then the cane
        reed_end = 0.028
        for a, b, color, thick in ((reed_end, up, STAPLE, 1.0e-3), (0.0, reed_end, CANE, 0.5e-3)):
            xs = k.prof_x[(k.prof_x >= a) & (k.prof_x <= b)]
            ctx.new_path()
            ctx.move_to(k.x(xs[0]), CY - (k.r(xs[0]) + thick) * k.sy)
            for x in xs[1:]:
                ctx.line_to(k.x(x), CY - (k.r(x) + thick) * k.sy)
            for x in xs[::-1]:
                ctx.line_to(k.x(x), CY + (k.r(x) + thick) * k.sy)
            ctx.close_path()
            ctx.set_source_rgb(*rgb(color))
            ctx.fill()
        # the air, coloured by the slowed pressure
        p = k.field(t) / k.p_ref
        grad = cairo.LinearGradient(X0, 0, k.x(k.node_x[-1]), 0)
        span = k.node_x[-1]
        for x, v in zip(k.node_x, p, strict=True):
            grad.add_color_stop_rgb(x / span, *k.shade(v)[0])
        ctx.save()
        self._bore_path(ctx)
        ctx.clip()
        ctx.set_source(grad)
        ctx.paint()
        ctx.restore()
        # the reed's blades, closing on the slit
        gap = 1.5 + 9.0 * max(0.0, min(1.0, k.reed_now(t)))
        back = k.r(reed_end) * k.sy + 3
        for s in (-1, 1):
            ctx.new_path()
            ctx.move_to(X0 - 2, CY + s * gap / 2)
            ctx.line_to(k.x(reed_end), CY + s * back)
            ctx.line_to(k.x(reed_end), CY + s * (back + 4))
            ctx.line_to(X0 - 2, CY + s * (gap / 2 + 2.2))
            ctx.close_path()
            ctx.set_source_rgb(*rgb(CANE))
            ctx.fill()
        # the tongue on the reed
        i = k.ctl(t) if 0 <= t <= k.seconds else 0
        if 0 <= t <= k.seconds and k.tongue[i] > 0.02:
            ctx.set_source_rgba(*rgb("#e98a8a"), 0.35 + 0.65 * float(k.tongue[i]))
            ctx.new_path()
            ctx.move_to(X0 - 4, CY)
            ctx.line_to(X0 - 46, CY - 13)
            ctx.line_to(X0 - 46, CY + 13)
            ctx.close_path()
            ctx.fill()

    def slit(self, ctx, t: float) -> None:
        """The reed's tip seen end on: the slit between the blades, as open as the simulated reed.

        The simulation's reed is one number, the slit's area; the lens is a drawing of it.
        """
        k = self.k
        x, y, a = 190.0, 262.0, 46.0
        opened = max(0.0, min(1.0, k.reed_now(t)))
        ctx.new_path()
        ctx.arc(x, y, 64, 0, 2 * math.pi)
        ctx.set_source_rgb(*rgb("#161c26"))
        ctx.fill_preserve()
        ctx.set_source_rgba(*rgb(theme.MUTED), 0.6)
        ctx.set_line_width(1.5)
        ctx.stroke()
        for half, h, color in ((a + 5, 30.0, CANE), (a, 2.0 + 22.0 * opened, AIR)):
            ctx.new_path()
            ctx.move_to(x - half, y)
            ctx.curve_to(x - half / 2, y - h, x + half / 2, y - h, x + half, y)
            ctx.curve_to(x + half / 2, y + h, x - half / 2, y + h, x - half, y)
            ctx.close_path()
            ctx.set_source_rgb(*rgb(color))
            ctx.fill()
        ctx.set_source_rgba(*rgb(theme.MUTED), 0.45)  # from the inset to the reed's tip
        ctx.set_line_width(1.2)
        ctx.move_to(x - 22, y + 60)
        ctx.line_to(X0, CY - 12)
        ctx.stroke()
        text(ctx, "the reed's slit, end on", x, y - 78, 16, theme.MUTED, "center")

    def covers(self, ctx, t: float) -> None:
        """The pads and fingertips over the holes, and what leaks from the open ones."""
        k = self.k
        i = k.ctl(min(max(t, 0.0), k.seconds))
        p = np.interp(k.hole_x, k.node_x, k.field(t)) / k.p_ref
        perforation = k.holes.index("16p")
        for h, name in enumerate(k.holes):
            if name == "16p":
                continue
            x, b = float(k.x(k.hole_x[h])), float(k.hole_b[h])
            top = k.top(h)
            lift = float(k.hole_h[i, h]) * k.sy
            opened = float(k.hole_open[i, h])
            if name == "16":  # the half-hole: the plate is down, its perforation breathes
                opened = max(opened, 0.5 * float(k.hole_open[i, perforation]))
            if opened > 0.01:  # the wave leaking out of an open hole
                color, u = k.shade(p[h])
                glow = cairo.RadialGradient(x, top - 4, 1, x, top - 4, 26 + 20 * u)
                glow.add_color_stop_rgba(0, *color, min(1.0, opened) * u)
                glow.add_color_stop_rgba(1, *color, 0.0)
                ctx.set_source(glow)
                ctx.arc(x, top - 4, 46, 0, 2 * math.pi)
                ctx.fill()
            self.pad_y[name] = top - lift
            w = 2 * b * k.sx
            if self.kind[name] == "hole":  # a bare hole under a fingertip
                pill(ctx, x, top - lift - 9, w + 18, 18)
                ctx.set_source_rgb(*rgb(FINGER))
                ctx.fill()
            else:  # a pad on a key
                pill(ctx, x, top - lift - 4.5, max(w + 12, 20), 9)
                ctx.set_source_rgb(*rgb(PAD))
                ctx.fill()
                if name == "16" and k.hole_open[i, perforation] > 0.01:
                    ctx.arc(x, top - lift - 4.5, 2.6, 0, 2 * math.pi)
                    ctx.set_source_rgb(*rgb(COLD))
                    ctx.fill()

    def buttons(self, ctx, t: float) -> None:
        k = self.k
        i = k.ctl(min(max(t, 0.0), k.seconds))
        down = {c: float(k.pressed[i, n]) for n, c in enumerate(k.controls)}
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for h, name in enumerate(k.holes):  # each link, from the button to its hole's cover
            target = "16" if name == "16p" else name
            for c in k.meta["links"][h]:
                bx, by = self.at[c]
                u = down[c]
                ctx.set_source_rgba(*mix(theme.MUTED, theme.ACCENT, u), 0.28 + 0.6 * u)
                ctx.set_line_width(1.4 + 1.2 * u)
                ctx.move_to(bx, by + 26)
                ctx.line_to(float(k.x(k.hole_x[h])), self.pad_y.get(target, CY - 120) - 12)
                ctx.stroke()
        for c, (bx, by) in self.at.items():
            u = down[c]
            y = by + 5 * u
            if c in FINGERS:
                ctx.new_path()
                ctx.arc(bx, y, 27, 0, 2 * math.pi)
            else:
                pill(ctx, bx, y, 74, 38)
            ctx.set_source_rgb(*mix("#1c232e", theme.ACCENT, u))
            ctx.fill_preserve()
            ctx.set_source_rgba(*mix(theme.MUTED, theme.ACCENT, u), 0.9)
            ctx.set_line_width(2)
            ctx.stroke()
            text(ctx, LABEL.get(c, c), bx, y + 6, 17, theme.BG if u > 0.5 else theme.FG, "center",
                 bold=u > 0.5)  # fmt: skip

    # -- the lanes ---------------------------------------------------------------------------
    def lanes(self, ctx, t: float) -> None:
        k = self.k
        lo_m, hi_m = int(k.note_midi.min()) - 2, int(k.note_midi.max()) + 2
        past_s = (NOW_X - LANE_X[0]) / PPS

        def lx(time):
            return NOW_X + (np.asarray(time) - t) * PPS

        def ly(midi):
            return ROLL[1] - (np.asarray(midi, float) - lo_m) / (hi_m - lo_m) * (ROLL[1] - ROLL[0])

        ctx.save()
        ctx.rectangle(LANE_X[0], ROLL[0] - 40, LANE_X[1] - LANE_X[0], REED[1] - ROLL[0] + 50)
        ctx.clip()
        for bt, bn in zip(k.bar_t, k.bar_no, strict=True):
            x = float(lx(bt))
            ctx.set_source_rgba(*rgb(theme.MUTED), 0.35)
            ctx.set_line_width(1.2)
            ctx.move_to(x, ROLL[0] - 8)
            ctx.line_to(x, ROLL[1] + 8)
            ctx.stroke()
            if LANE_X[0] < x < LANE_X[1] - 75:
                text(ctx, f"bar {int(bn)}", x + 7, ROLL[0] - 14, 17, theme.MUTED)
        now = k.note_at(t)
        for n in range(len(k.note_t)):
            a, b = float(lx(k.note_t[n])), float(lx(k.note_t[n] + k.note_dur[n]))
            if b < LANE_X[0] or a > LANE_X[1]:
                continue
            y = float(ly(k.note_midi[n]))
            if k.note_slurred[n] and n:  # reached legato: tied to the note before
                px = float(lx(k.note_t[n - 1] + k.note_dur[n - 1]))
                py = float(ly(k.note_midi[n - 1]))
                ctx.set_source_rgba(*rgb(theme.FG), 0.45)
                ctx.set_line_width(1.6)
                ctx.move_to(px - 2, py)
                ctx.line_to(a + 2, y)
                ctx.stroke()
            pill(ctx, (a + b) / 2, y, max(b - a - 3, 6), 10)
            if n == now:
                ctx.set_source_rgb(*rgb(theme.ACCENT))
            elif k.note_t[n] < t:
                ctx.set_source_rgba(*rgb(theme.MUTED), 0.5)
            else:
                ctx.set_source_rgba(*rgb(theme.FG), 0.8)
            ctx.fill()
        # the pitch measured in the mouthpiece, where the tube is sounding, over the notes
        j1 = k.frame(t) if t > 0 else -1
        j0 = max(0, j1 - int(past_s * k.fs_wave) - 1)
        ctx.set_source_rgb(*rgb(theme.ACCENT_2))
        ctx.set_line_width(2.4)
        pen = False
        for j in range(j0, j1 + 1):
            if not k.sounding[j] or k.f0[j] <= 0:
                pen = False
                continue
            y = float(ly(69 + 12 * math.log2(k.f0[j] / 440.0)))
            (ctx.line_to if pen else ctx.move_to)(float(lx(j / k.fs_wave)), y)
            pen = True
        ctx.stroke()
        # the breath (the player's, so only what has been played)
        i1 = k.ctl(min(max(t, 0.0), k.seconds))
        i0 = max(0, i1 - int(past_s * k.fs_ctl))
        if t > 0 and i1 > i0 + 1:
            step = max(1, k.fs_ctl // 250)
            idx = np.arange(i0, i1 + 1, step)
            xs = lx(idx / k.fs_ctl)
            ys = BREATH[1] - np.clip(k.mouth[idx] / 7000.0, 0, 1) * (BREATH[1] - BREATH[0])
            ctx.new_path()
            ctx.move_to(float(xs[0]), BREATH[1])
            for x, y in zip(xs, ys, strict=True):
                ctx.line_to(float(x), float(y))
            ctx.line_to(float(xs[-1]), BREATH[1])
            ctx.close_path()
            ctx.set_source_rgba(*rgb(theme.ACCENT_3), 0.6)
            ctx.fill()
            on = k.tongue[idx] > 0.5  # the tongue on the reed
            ctx.set_source_rgb(*rgb("#f0a0a0"))
            for x in xs[on]:
                ctx.rectangle(float(x), BREATH[0] - 9, max(PPS * step / k.fs_ctl, 1.0) + 0.5, 5)
            ctx.fill()
        # the reed's opening: its least and most over each 1/60 s
        j1 = min(k.frame(max(t, 0.0)), len(k.reed_hi) - 1)
        j0 = max(0, j1 - int(past_s * k.fs_wave))
        if t > 0 and j1 > j0 + 1:
            idx = np.arange(j0, j1 + 1)
            xs = lx(idx / k.fs_wave)
            hi = REED[1] - np.clip(k.reed_hi[idx] / k.reed_max, 0, 1) * (REED[1] - REED[0])
            lo = REED[1] - np.clip(k.reed_lo[idx] / k.reed_max, 0, 1) * (REED[1] - REED[0])
            ctx.new_path()
            ctx.move_to(float(xs[0]), float(lo[0]))
            for x, y in zip(xs, hi, strict=True):
                ctx.line_to(float(x), float(y))
            for x, y in zip(xs[::-1], lo[::-1], strict=True):
                ctx.line_to(float(x), float(y))
            ctx.close_path()
            ctx.set_source_rgba(*rgb(CANE), 0.75)
            ctx.fill()
        ctx.restore()
        ctx.set_source_rgba(*rgb(theme.FG), 0.6)  # now
        ctx.set_line_width(1.5)
        ctx.move_to(NOW_X, ROLL[0] - 6)
        ctx.line_to(NOW_X, REED[1] + 2)
        ctx.stroke()
        kpa = float(k.mouth[i1]) / 1000.0 if 0 <= t <= k.seconds else 0.0
        x = NOW_X + 18
        text(ctx, "the breath", x, BREATH[1] - 22, 17, theme.FG)
        text(ctx, f"{kpa:.1f} kPa in the mouth; the marks above it are the tongue on the reed",
             x, BREATH[1] - 1, 15, theme.MUTED)  # fmt: skip
        text(ctx, "the reed's opening", x, REED[1] - 22, 17, theme.FG)
        text(
            ctx,
            "from shut (the bottom) to its widest, as it beats",
            x,
            REED[1] - 1,
            15,
            theme.MUTED,
        )

    # -- a frame ----------------------------------------------------------------------------
    def draw(self, ctx, t: float) -> None:
        k = self.k
        text(ctx, self.spec.get("title", ""), 56, 62, 34, theme.FG)
        text(ctx, self.spec.get("subtitle", ""), 56, 96, 19, theme.MUTED)
        n = k.note_at(t)
        fi = k.frame(max(t, 0.0))
        if n is not None:
            text(
                ctx,
                note_name(int(k.note_midi[n])),
                W - 56,
                84,
                62,
                theme.ACCENT,
                "right",
                bold=True,
            )
        if 0 <= t <= k.seconds and k.f0[fi] > 0 and k.sounding[fi]:
            text(ctx, f"{k.f0[fi]:.0f} Hz", W - 56, 116, 22, theme.MUTED, "right")
        self.tube(ctx, t)
        self.slit(ctx, t)
        self.covers(ctx, t)
        self.buttons(ctx, t)
        text(ctx, "reed", X0 - 20, CY + 58, 17, theme.MUTED, "center")
        text(ctx, "bell", X1, CY + 128, 17, theme.MUTED, "right")
        y = CY + 128
        x = X0 + 120
        for word, color in (("the air's pressure along the bore, slowed down:", None), ("above the room's", HOT),
                            ("below it", COLD)):  # fmt: skip
            if color:
                ctx.rectangle(x, y - 13, 24, 14)
                ctx.set_source_rgb(*rgb(color))
                ctx.fill()
                x += 32
            text(ctx, word, x, y, 17, theme.MUTED)
            ctx.set_font_size(17)
            x += ctx.text_extents(word).x_advance + 22
        text(ctx, "the notes, and the pitch that sounds", LANE_X[0], ROLL[0] - 44, 17, theme.FG)
        ctx.set_font_size(17)
        x = LANE_X[0] + ctx.text_extents("the notes, and the pitch that sounds").x_advance + 14
        ctx.set_source_rgb(*rgb(theme.ACCENT_2))
        ctx.set_line_width(2.4)
        ctx.move_to(x, ROLL[0] - 50)
        ctx.line_to(x + 34, ROLL[0] - 50)
        ctx.stroke()
        text(ctx, self.spec.get("note", ""), W - 56, 1058, 15, theme.MUTED, "right")
        self.lanes(ctx, t)


def render(spec: dict, ctx, out: Path) -> Path:
    take = Take(ctx.assets[spec["asset"]])
    scene = Scene(take, spec)
    start = float(ctx.beats.get("sound", spec.get("at_s", 0.0)))
    with FramePipe(out, ctx.size, ctx.fps) as pipe:
        for i in range(ctx.n_frames):
            surf, c = surface(ctx.size, theme.BG)
            c.scale(ctx.size[0] / W, ctx.size[1] / H)
            scene.draw(c, i / ctx.fps - start)
            pipe.write(np.ascontiguousarray(pixels(surf)[:, :, 2::-1]))
    return out


def still(asset: Path, t: float, out: Path, size: tuple[int, int] = (W, H), spec: dict | None = None) -> Path:  # fmt: skip
    """One frame as a PNG, for a look."""
    scene = Scene(Take(asset), spec or {})
    surf, c = surface(size, theme.BG)
    c.scale(size[0] / W, size[1] / H)
    scene.draw(c, t)
    surf.write_to_png(str(out))
    return out
