"""Data scenes driven by a Tutti probe (probes/clarinet_note.py): the simulation's own reed.

- reed_phase: the reed's characteristic (flow vs pressure drop, from the engine's reed equation
  held still) and the simulated note's operating point running around it, slowed down.
- reed_scope: the same note against time, slowed (mouthpiece pressure, breath, slit), with a
  reed glyph that follows the slit; at the sound insert it switches to the note at real speed.

Spec: {kind, asset, slow: 400, from_s: 0.8 (sim time where the slowed view starts)}.
Everything plotted is the probe's data or the engine's equations on the probe's constants.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from ..video import FramePipe  # noqa: E402
from . import theme  # noqa: E402

DPI = 100


# -- the probe's data --------------------------------------------------------------------------
class Note:
    def __init__(self, path: Path):
        d = np.load(path)
        self.prm = json.loads(str(d["params"]))
        self.fs = int(d["fs"])
        self.mouth = d["mouth_pa"].astype(np.float64)
        self.p = d["mouthpiece_pa"].astype(np.float64)
        self.h = d["reed_h_m"].astype(np.float64)
        self.radiated = d["radiated_pa"].astype(np.float64)
        self.dp = self.mouth - self.p
        self.u = self.flow(self.h, self.dp)
        self.static_dp = d["static_dp_pa"]
        self.static_h = d["static_h_m"]
        self.static_u = self.flow(self.static_h, self.static_dp)
        self.f0 = float(self.prm["f0_hz"])
        self.h0 = float(self.prm["REED_OPENING_M"])
        self.p_m = float(self.prm["REED_CLOSING_PA"])

    def flow(self, h: np.ndarray, dp: np.ndarray) -> np.ndarray:
        """Bernoulli through the slit, as the engine computes it (REED_CHANNEL_M = 0)."""
        w, rho = self.prm["REED_WIDTH_M"], self.prm["RHO"]
        return w * np.maximum(h, 0) * np.sqrt(2 * np.abs(dp) / rho) * np.sign(dp)

    def at(self, t_sim: float) -> int:
        return int(np.clip(round(t_sim * self.fs), 0, len(self.h) - 1))


# -- drawing helpers ---------------------------------------------------------------------------
def _style(scale: float) -> None:
    plt.rcParams.update({
        "font.family": theme.font_family(), "font.size": 20 * scale,
        "text.color": theme.FG, "axes.labelcolor": theme.FG, "axes.edgecolor": theme.MUTED,
        "xtick.color": theme.MUTED, "ytick.color": theme.MUTED,
        "axes.facecolor": theme.BG, "figure.facecolor": theme.BG,
        "axes.linewidth": 1.2 * scale, "lines.linewidth": 3 * scale,
    })  # fmt: skip


def _ramp(t: float, t0: float | None, dur: float = 0.4) -> float:
    """0 before t0, rising to 1 over dur: fade-ins on beats."""
    if t0 is None:
        return 0.0
    return float(np.clip((t - t0) / dur, 0.0, 1.0))


def _frame(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()


def _figure(size: tuple[int, int]):
    w, h = size
    return plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)


# -- the characteristic and the operating point -----------------------------------------------
def render_phase(spec: dict, ctx, out: Path) -> Path:
    note = Note(ctx.assets[spec["asset"]])
    slow, t_from = float(spec.get("slow", 400)), float(spec.get("from_s", 0.8))
    scale = ctx.size[1] / 1080
    _style(scale)
    b = ctx.beats
    fig = _figure(ctx.size)
    ax = fig.add_axes((0.08, 0.14, 0.58, 0.74))
    kpa, lps = 1e-3, 1e3  # Pa -> kPa, m^3/s -> L/s
    sdp, su = note.static_dp * kpa, note.static_u * lps
    ax.set_xlim(-0.3, 1.75 * note.p_m * kpa)
    ax.set_ylim(-0.05 * su.max(), 1.25 * su.max())
    ax.set_xlabel("pressure drop across the reed, mouth minus mouthpiece (kPa)")
    ax.set_ylabel("flow through the slit (L/s)")
    ax.axhline(0, color=theme.MUTED, lw=1 * scale)
    ax.grid(alpha=0.12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.08, 0.92, "The reed's characteristic", fontsize=34 * scale, weight="bold")

    (curve,) = ax.plot([], [], color=theme.ACCENT, lw=4 * scale, zorder=3)
    # The linear reed (no roll): h = h0 (1 - dp / p_M), for comparison.
    h_lin = np.clip(note.h0 * (1 - note.static_dp / note.p_m), 0, None)
    (lin,) = ax.plot(sdp, note.flow(h_lin, note.static_dp) * lps, color=theme.MUTED,
                     lw=2.5 * scale, ls="--", alpha=0, zorder=2)  # fmt: skip
    peak = int(np.argmax(su))
    fall = (sdp >= sdp[peak]) & (su > 0.02 * su.max())
    band = ax.axvspan(sdp[peak], sdp[fall][-1], color=theme.ACCENT_3, alpha=0, lw=0)
    roll_i = int(np.argmin(np.abs(note.static_h - note.prm["ROLL_START"] * note.h0)))
    (roll_mark,) = ax.plot([sdp[roll_i]], [su[roll_i]], "o", ms=13 * scale, mfc="none",
                           mec=theme.LAY, mew=3 * scale, alpha=0, zorder=6)  # fmt: skip
    # Captions, one per beat, stacked in the right-hand column.
    captions = [
        ("rise", "rising: more pressure, more flow", theme.ACCENT),
        ("falls", "falling: the slit closes faster", theme.ACCENT_3),
        ("energy", "the falling slope feeds the air", theme.ACCENT_3),
        ("roll", "the reed rolls onto the lay", theme.LAY),
        ("lag", "the loop: the reed lags the pressure", theme.ACCENT_2),
    ]
    cap_txt = [fig.text(0.70, 0.46 - 0.055 * i, text, color=color, alpha=0,
                        fontsize=21 * scale) for i, (_, text, color) in enumerate(captions)]  # fmt: skip
    lin_txt = ax.text(0.62 * note.p_m * kpa, 0.08 * su.max(), "without the roll",
                      color=theme.MUTED, alpha=0)  # fmt: skip

    trail = LineCollection([], linewidths=3 * scale, zorder=4)
    ax.add_collection(trail)
    (dot,) = ax.plot([], [], "o", ms=16 * scale, color=theme.ACCENT_2, zorder=5)
    panel = fig.text(0.70, 0.70, "", fontsize=24 * scale, color=theme.FG, va="top",
                     family="monospace", linespacing=1.6)  # fmt: skip
    tag = fig.text(0.70, 0.80, "", fontsize=26 * scale, color=theme.ACCENT_2, weight="bold")
    fig.text(0.70, 0.12, "Tutti's clarinet, written G3, mf\nsimulated at 96 kHz",
                      fontsize=18 * scale, color=theme.MUTED)  # fmt: skip

    t_curve = b.get("curve", 0.3)
    t_curve_end = b.get("falls", t_curve + 3.0) + 1.0
    t_play = b.get("play")
    period = 1 / note.f0
    trail_s = 1.05 * period
    base = to_rgba(theme.ACCENT_2)
    with FramePipe(out, ctx.size, ctx.fps) as pipe:
        for k in range(ctx.n_frames):
            t = k / ctx.fps
            reveal = _ramp(t, t_curve, t_curve_end - t_curve)
            n = int(reveal * len(sdp))
            curve.set_data(sdp[:n], su[:n])
            for txt, (beat, _, _) in zip(cap_txt, captions, strict=True):
                txt.set_alpha(_ramp(t, b.get(beat)))
            band.set_alpha(0.16 * _ramp(t, b.get("falls")))
            r = _ramp(t, b.get("roll"))
            roll_mark.set_alpha(r)
            lin.set_alpha(0.8 * r)
            lin_txt.set_alpha(r)
            if t_play is not None and t >= t_play:
                ts = t_from + (t - t_play) / slow
                i1 = note.at(ts)
                i0 = note.at(ts - trail_s)
                x, y = note.dp[i0 : i1 + 1] * kpa, note.u[i0 : i1 + 1] * lps
                if len(x) > 1:
                    segs = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)
                    alpha = np.linspace(0.0, 1.0, len(segs)) ** 1.5
                    trail.set_segments(segs)
                    trail.set_color([(*base[:3], al) for al in alpha])
                dot.set_data([note.dp[i1] * kpa], [note.u[i1] * lps])
                dot.set_alpha(_ramp(t, t_play, 0.3))
                periods = (ts - t_from) * note.f0
                panel.set_text(
                    f"pressure drop {note.dp[i1] * kpa:5.2f} kPa\n"
                    f"slit           {note.h[i1] * 1e3:5.3f} mm\n"
                    f"flow           {note.u[i1] * lps:5.3f} L/s\n"
                    f"period         {periods:5.2f}"
                )
                tag.set_text(f"slowed x{slow:g}")
            pipe.write(_frame(fig))
    plt.close(fig)
    return out


# -- the note against time ---------------------------------------------------------------------
GLYPH_GAP = 0.9  # the glyph's drawn tip opening for h0


def _glyph_reed(h_m: float, h0: float) -> np.ndarray:
    """The reed glyph's outline for a slit h: its tip deflects toward the lay."""
    d = GLYPH_GAP * (1 - np.clip(h_m / h0, 0, 1.5))
    xs = np.linspace(0, 5, 40)
    s = np.clip((3.2 - xs) / 3.2, 0, None)
    top = d * s**2
    bottom = top - (0.08 + 0.25 * xs / 5)
    return np.r_[np.c_[xs, top], np.c_[xs[::-1], bottom[::-1]]]


def render_scope(spec: dict, ctx, out: Path) -> Path:
    note = Note(ctx.assets[spec["asset"]])
    slow, t_from = float(spec.get("slow", 400)), float(spec.get("from_s", 0.8))
    window_s = float(spec.get("window_s", 2.2 / note.f0))
    scale = ctx.size[1] / 1080
    _style(scale)
    b = ctx.beats
    fig = _figure(ctx.size)
    ms, kpa, mm = 1e3, 1e-3, 1e3

    # The reed glyph (left): lay, reed, and the gap at the tip.
    gax = fig.add_axes((0.02, 0.30, 0.25, 0.42))
    gax.set_xlim(-0.6, 5.2)
    gax.set_ylim(-1.4, 2.2)
    gax.set_axis_off()
    xs = np.linspace(0, 5, 40)
    lay_y = GLYPH_GAP * np.clip((3.2 - xs) / 3.2, 0, None) ** 2
    gax.fill_between(xs, lay_y, 1.6, color="#262b34", lw=0)
    gax.plot(xs, lay_y, color=theme.LAY, lw=3 * scale)
    reed = MplPolygon(_glyph_reed(note.h0, note.h0), closed=True, fc="#d9b56b", ec="#b08a45")
    gax.add_patch(reed)
    gax.text(2.5, 1.85, "the slit, drawn large", ha="center", color=theme.MUTED,
             fontsize=18 * scale)  # fmt: skip
    gap_txt = gax.text(-0.5, -1.2, "", color=theme.FG, fontsize=22 * scale, family="monospace")

    pax = fig.add_axes((0.34, 0.56, 0.62, 0.32))
    hax = fig.add_axes((0.34, 0.14, 0.62, 0.32), sharex=pax)
    for ax in (pax, hax):
        ax.grid(alpha=0.12)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    pr = max(np.abs(note.p).max(), note.mouth.max()) * kpa
    pax.set_ylim(-1.15 * pr, 1.75 * pr)  # headroom for the labels
    pax.set_ylabel("pressure (kPa)")
    hax.set_ylim(-0.03, 1.15 * note.h0 * mm)
    hax.set_ylabel("slit (mm)")
    hax.set_xlabel("time (ms, simulated)")
    pax.tick_params(labelbottom=False)
    hax.axhspan(-0.03, 0, color=theme.ACCENT, alpha=0.25, lw=0)
    hax.axhline(note.h0 * mm, color=theme.MUTED, lw=1.5 * scale, ls="--")
    hax.text(0.005, 0.97, "at rest", transform=hax.transAxes, color=theme.MUTED, va="top",
             fontsize=18 * scale)  # fmt: skip
    (p_line,) = pax.plot([], [], color=theme.ACCENT_2, label="mouthpiece")
    (m_line,) = pax.plot([], [], color=theme.ACCENT_3, ls="--", lw=2.5 * scale, label="mouth")
    (h_line,) = hax.plot([], [], color=theme.ACCENT)
    pax.legend(loc="upper left", frameon=False, ncol=2, fontsize=18 * scale)
    breath_txt = pax.text(0.99, 0.0, "", transform=pax.transAxes, ha="right",
                          color=theme.ACCENT_3, fontsize=20 * scale)  # fmt: skip
    shut_txt = hax.text(0.99, 0.08, "", transform=hax.transAxes, ha="right", color=theme.FG,
                        fontsize=20 * scale)  # fmt: skip
    half_txt = pax.text(0, 0, "", ha="center", color=theme.FG, fontsize=18 * scale)
    (half_line,) = pax.plot([], [], color=theme.FG, lw=2 * scale)
    tag = fig.text(0.34, 0.92, f"slowed x{slow:g}", color=theme.ACCENT_2, weight="bold",
                   fontsize=26 * scale)  # fmt: skip
    title = fig.text(0.02, 0.92, "One note, against time", fontsize=34 * scale,
                     weight="bold")  # fmt: skip

    # The real-speed view at the sound insert: the radiated wave over the whole note.
    rax = fig.add_axes((0.08, 0.18, 0.86, 0.6))
    rax.set_axis_off()
    t_note = np.arange(len(note.radiated)) / note.fs
    step = max(1, len(t_note) // 4000)
    env = note.radiated / np.abs(note.radiated).max()
    (wave,) = rax.plot(t_note[::step], env[::step], color=theme.ACCENT_2, lw=1.2 * scale)
    (head,) = rax.plot([], [], color=theme.FG, lw=3 * scale)
    rax.set_xlim(0, t_note[-1])
    rax.set_ylim(-1.1, 1.1)
    real_txt = fig.text(0.08, 0.84, "the sound at 1 m, real speed", fontsize=28 * scale,
                        color=theme.FG)  # fmt: skip

    t_sound = ctx.row.get("sound_at_s")
    t_switch = (t_sound - 0.6) if t_sound is not None else None
    i_from = note.at(t_from)
    i_to = note.at(t_from + 0.2)
    h_min = note.h[i_from:i_to].min()
    breath = note.mouth[i_from:i_to].mean()
    with FramePipe(out, ctx.size, ctx.fps) as pipe:
        for k in range(ctx.n_frames):
            t = k / ctx.fps
            ts = t_from + t / slow
            i1, i0 = note.at(ts), note.at(ts - window_s)
            tt = np.arange(i0, i1 + 1) / note.fs * ms
            p_line.set_data(tt, note.p[i0 : i1 + 1] * kpa)
            m_line.set_data(tt, note.mouth[i0 : i1 + 1] * kpa)
            h_line.set_data(tt, note.h[i0 : i1 + 1] * mm)
            pax.set_xlim(tt[0], tt[0] + window_s * ms)
            reed.set_xy(_glyph_reed(note.h[i1], note.h0))
            gap_txt.set_text(f"h = {note.h[i1] * mm:5.3f} mm")
            breath_txt.set_position((0.62, (breath * kpa + 0.15 * pr + 1.15 * pr) / (2.9 * pr)))
            breath_txt.set_text(
                f"breath {breath * kpa:.1f} kPa" if _ramp(t, b.get("breath")) else ""
            )
            breath_txt.set_alpha(_ramp(t, b.get("breath")))
            shut_txt.set_text(f"closest: {h_min * mm:.2f} mm, never shut")
            shut_txt.set_alpha(_ramp(t, b.get("shut")))
            for ax, beat in ((hax, "bottom"), (pax, "above")):
                glow = _ramp(t, b.get(beat), 0.3) * (1 - _ramp(t, (b.get(beat) or 0) + 2.0, 0.6))
                color = theme.ACCENT if glow > 0.5 else theme.MUTED
                for side in ("left", "bottom"):
                    ax.spines[side].set_color(color)
                    ax.spines[side].set_linewidth((1.2 + 2.5 * glow) * scale)
            a = _ramp(t, b.get("wave"))
            if a > 0:  # half a period, the bore's round trip, drawn at the window's end
                x_end = tt[-1] - 0.25 / note.f0 * ms
                x_start = x_end - 0.5 / note.f0 * ms
                y = 1.42 * pr
                half_line.set_data([x_start, x_start, x_end, x_end], [y - 0.05 * pr, y, y,
                                                                     y - 0.05 * pr])  # fmt: skip
                half_txt.set_position(((x_start + x_end) / 2, y + 0.04 * pr))
                half_txt.set_text("round trip: half a period")
            half_line.set_alpha(a)
            half_txt.set_alpha(a)
            # The switch to real speed.
            s = 1.0 if t_switch is not None and t >= t_switch else 0.0  # a clean cut
            tag.set_alpha(1 - s)
            for ax in (gax, pax, hax):
                ax.set_visible(s < 0.5)
            title.set_text("One note, against time" if s < 0.5 else "One note, at full speed")
            rax.set_visible(s > 0.5)
            real_txt.set_alpha(s)
            if t_sound is not None and t >= t_sound:
                x = min(t - t_sound, t_note[-1])
                head.set_data([x, x], [-1.1, 1.1])
            pipe.write(_frame(fig))
    plt.close(fig)
    return out
