"""Probe: a passage of Mozart's K. 314 on Tutti's oboe, with everything the player and the tube
did while it sounded.

Runs in TUTTI's environment (ytgen.tutti.run_probe), never in ytgen's, and changes nothing in
Tutti. It plays the passage exactly as `scripts/woodwind/oboe_mozart_k314.py` renders a take
(the same score, fingers' seed, dynamics and vibrato), and keeps what that script throws away:

- the player: each of the 16 controls' position (fingers, pinky keys, octave keys; 0 up .. 1
  down), the breath, the tongue, the lips' tracks;
- the tube: each of the 21 holes' cover height and open area, as the keys' links give them;
- the sound's cause: the reed's opening, the mouthpiece pressure, the radiated sound;
- the standing wave: the pressure along the bore at the note's pitch and its next two
  harmonics. The engine doesn't output its bore's state, so this is the engine's own grid
  solved as a linear system (the same matrices as `oboe_design.input_impedance`, kept here to
  get every node and not only the reed's; checked against that function on every run) at the
  pitch measured in the mouthpiece, with the holes as open as they are at that instant, scaled
  by the mouthpiece pressure's own harmonics. Linear: the holes' jet loss is left out, as there.

    python oboe_passage.py --out x.npz --args '{"passage": "39-47", "seed": 2}'
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg, signal

ROOT = Path.cwd()  # Tutti's checkout (run_probe's cwd)
sys.path.insert(0, str(ROOT / "scripts" / "woodwind"))

import oboe_mozart_k314 as k314  # noqa: E402
from tutti.woodwind import double_reed as dr  # noqa: E402
from tutti.woodwind import oboe as ob  # noqa: E402
from tutti.woodwind import oboe_design as od  # noqa: E402
from tutti.woodwind import study, vibrato  # noqa: E402

FS_SIM = od.FS_SIM
CTL_HZ = 1000  # the controls' tracks are kept at this rate (they move over milliseconds)
WAVE_HZ = 60  # the standing wave is solved this often
HARMONICS = 3


class Tube:
    """`oboe_design.input_impedance`'s system for one state of the holes, solved for the
    pressure at every node (a unit volume flow blown in at the reed's node)."""

    def __init__(self, geo):
        bore = geo.bore()
        dx = od.C / FS_SIM / dr.COURANT
        n_cells = int(bore.length_m / dx)
        self.extra = bore.length_m - n_cells * dx
        self.nn = n_cells + 1
        self.x = np.arange(self.nn) * dx
        r_node = bore.radius(self.x)
        r_half = bore.radius(self.x[:-1] + dx / 2)
        s_node, s_half = math.pi * r_node**2, math.pi * r_half**2
        vol = s_node * dx
        vol[0] /= 2
        vol[-1] /= 2
        vol[0] += geo.reed_volume_m3
        self.b = np.asarray(bore.hole_b_m)
        t = np.asarray(bore.hole_t_m)
        self.hole_s = math.pi * self.b**2
        pos = np.asarray(bore.hole_x_m) / dx
        self.j = np.floor(pos).astype(int)
        self.a = pos - self.j
        np.add.at(vol, self.j, (1 - self.a) * self.hole_s * t)
        np.add.at(vol, self.j + 1, self.a * self.hole_s * t)
        self.vol = vol
        self.mass = od.RHO * dx / s_half
        self.scale = od.LOSS_REF_RADIUS_M / r_half
        self.r_end = float(r_node[-1])
        self.l_in = od.RHO * (t + dr.HOLE_INNER_CORR * self.b) / self.hole_s
        self.visc = dr.HOLE_VISCOUS if geo.hole_viscous is None else geo.hole_viscous
        self.loss = self.visc and dr.hole_loss_terms(self.l_in, self.b, self.visc)

    def pressure(self, area: np.ndarray, f_hz: float) -> np.ndarray:
        """p at each node (complex, Pa per m^3/s) with the holes' open areas `area` (m^2)."""
        w = 2 * math.pi * f_hz
        alpha0, alpha_k = od.loss_terms()
        hp = sum(ak * (1j * w) / (1j * w + 2 * math.pi * fk)
                 for ak, fk in zip(alpha_k, od.LOSS_CORNERS_HZ, strict=True))  # fmt: skip
        y_cell = 1 / (1j * w * self.mass + 2 * od.C * self.scale * self.mass * (alpha0 + hp))
        d = 1j * w * self.vol / (od.RHO * od.C**2) + 0j
        d[:-1] += y_cell
        d[1:] += y_cell
        s_end = math.pi * self.r_end**2
        l_bell = od.RHO * (0.61 * self.r_end + self.extra) / s_end
        d[-1] += 1 / (od.RHO * od.C / s_end) + 1 / (1j * w * l_bell)
        o = -y_cell
        for h in np.flatnonzero(area > 1e-12):
            l_out = od.RHO * dr.HOLE_OUTER_CORR * self.b[h] / area[h]
            z_out = 1 / (area[h] / (od.RHO * od.C) + 1 / (1j * w * l_out))
            z_in = 1j * w * self.l_in[h]
            if self.visc:
                r0, rk = self.loss
                z_in += r0[h] + sum(rk[i][h] * 1j * w / (1j * w + 2 * math.pi * fk)
                                    for i, fk in enumerate(dr.LOSS_CORNERS_HZ))  # fmt: skip
            y_h = 1 / (z_in + z_out)
            jj, aa = self.j[h], self.a[h]
            d[jj] += (1 - aa) ** 2 * y_h
            d[jj + 1] += aa * aa * y_h
            o[jj] += (1 - aa) * aa * y_h
        ab = np.zeros((3, self.nn), complex)
        ab[0, 1:], ab[1], ab[2, :-1] = o, d, o
        q = np.zeros(self.nn, complex)
        q[0] = 1.0
        return linalg.solve_banded((1, 1), ab, q)


def pitch(x: np.ndarray, lo_hz: float = 180.0, hi_hz: float = 1500.0) -> float:
    """The pitch of a short piece of the mouthpiece pressure by autocorrelation (the first
    lag as strong as 0.9 of the strongest, refined between samples); 0 if it has none."""
    x = x - x.mean()
    if np.sqrt(np.mean(x**2)) < 30.0:  # Pa: a sounding oboe's mouthpiece swings by kPa
        return 0.0
    ac = signal.correlate(x, x, "full", "fft")[len(x) - 1 :]
    ac /= ac[0]
    a, b = int(FS_SIM / hi_hz), int(FS_SIM / lo_hz)
    best = float(ac[a:b].max())
    if best < 0.5:
        return 0.0
    i = a + int(np.argmax(ac[a:b] > 0.9 * best))
    while i + 1 < b and ac[i + 1] > ac[i]:
        i += 1
    y0, y1, y2 = ac[i - 1], ac[i], ac[i + 1]
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
    return FS_SIM / (i + shift)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--args", default="{}")
    ns = ap.parse_args()
    a = json.loads(ns.args)
    passage, seed, mode = a.get("passage", "39-47"), int(a.get("seed", 1)), a.get("mode", "lips")

    # -- the take, as oboe_mozart_k314._render plays it -------------------------------------
    geo = od.main_oboe()
    inst = k314._geometry()
    played = k314.perform(False, passage)
    ev = k314.events(played)
    seconds = max(e.t_s for e in ev) + 0.6
    ctl = inst.perform(ev, seconds, seed=seed, ideal=False)
    ctl = k314.with_dynamics(ctl, played, passage, mode, geo)
    spans = [(p.t_s, p.t_s + p.dur_s) for p in played]
    ctl = vibrato.apply(ctl, spans, vibrato.Vibrato(), seed)
    t0 = time.perf_counter()
    sim = inst.simulate(ctl)
    sim_s = time.perf_counter() - t0
    print(f"simulated {seconds:.1f} s in {sim_s:.1f} s", flush=True)

    # -- the standing wave --------------------------------------------------------------------
    tube = Tube(geo)
    mp = np.asarray(sim["mouthpiece"], float)
    n = len(mp)
    hop = FS_SIM // WAVE_HZ
    half = int(0.015 * FS_SIM)
    frames = range(0, n, hop)
    f0 = np.zeros(len(frames))
    wave = np.zeros((HARMONICS, len(frames), tube.nn), np.complex64)
    area_all = np.asarray(ctl.hole_area_m2, float)
    checked = 0
    for fi, c in enumerate(frames):
        seg = mp[max(0, c - half) : c + half]
        if len(seg) < 2 * half:
            continue
        f = pitch(seg)
        if not f:
            continue
        f0[fi] = f
        whole = int(math.floor(2 * half * f / FS_SIM) * FS_SIM / f)  # whole periods, inside it
        s = seg[:whole] - seg[:whole].mean()
        tt = np.arange(whole) / FS_SIM
        for h in range(HARMONICS):
            amp = 2 * np.mean(s * np.exp(-2j * math.pi * (h + 1) * f * tt))  # at the mouthpiece
            p = tube.pressure(area_all[c], (h + 1) * f)
            wave[h, fi] = amp * p / p[0]
            if h == 0 and fi % 97 == 0:  # the replica against Tutti's own impedance
                ref = od.input_impedance(geo, np.array([f]), np.asarray(ctl.hole_h_m)[c][None])[0, 0]
                err = abs(p[0] - ref) / abs(ref)
                if err > 1e-6:
                    raise SystemExit(f"the probe's tube differs from input_impedance: {err:.2e}")
                checked += 1
    print(f"standing wave: {int((f0 > 0).sum())} frames, checked {checked} against input_impedance", flush=True)  # fmt: skip

    # -- out ----------------------------------------------------------------------------------
    step = FS_SIM // CTL_HZ
    keys = geo.keys()
    pressed = np.asarray(ctl.hole_h_m, float)  # ReedControls keeps the controls' positions here
    heights = dr.hole_heights(keys, pressed[::step])
    bore = geo.bore()
    own = math.pi * np.asarray(bore.hole_b_m) ** 2

    def track(x):
        return None if x is None else np.asarray(x, np.float32)[::step]

    extra = {k: track(getattr(ctl, k)) for k in ("reed_hz", "p_m_pa", "damping_s", "smooth_s", "k_s_pa_m2")}  # fmt: skip
    np.savez_compressed(
        ns.out,
        fs=FS_SIM,
        fs_ctl=CTL_HZ,
        fs_wave=WAVE_HZ,
        seconds=seconds,
        sim_s=sim_s,
        # the player
        pressed=pressed[::step].astype(np.float32),
        mouth_pa=track(ctl.mouth_pa),
        tongue=track(ctl.tongue),
        **{k: v for k, v in extra.items() if v is not None},
        # the tube
        hole_h_m=heights.astype(np.float32),
        hole_open=(area_all[::step] / own).astype(np.float32),
        # the sound's cause
        reed=np.asarray(sim["reed"], np.float32),
        mouthpiece_pa=mp.astype(np.float32),
        radiated_pa=np.asarray(sim["radiated"], np.float32),
        radiated_48=study.to48(np.asarray(sim["radiated"], float)).astype(np.float32),
        # the standing wave
        f0_hz=f0.astype(np.float32),
        wave=wave,
        node_x_m=tube.x,
        # the notes
        note_t_s=np.array([p.t_s for p in played]),
        note_dur_s=np.array([p.dur_s for p in played]),
        note_midi=np.array([p.midi for p in played]),
        note_vel=np.array([p.vel for p in played]),
        note_slurred=np.array([p.slurred_in for p in played]),
        note_bar=np.array([p.bar for p in played]),
        bar_t_s=np.array([b[0] for b in k314.bar_arc(passage)]),
        bar_no=np.arange(k314.PASSAGES[passage][0], k314.PASSAGES[passage][0] + len(k314.PASSAGES[passage][1])),  # fmt: skip
        # the instrument
        profile_x_m=np.asarray(geo.profile_x_m),
        profile_r_m=np.asarray(geo.profile_r_m),
        hole_x_m=np.asarray(bore.hole_x_m),
        hole_b_m=np.asarray(bore.hole_b_m),
        hole_t_m=np.asarray(bore.hole_t_m),
        hole_lift_m=np.asarray(keys.lift_m),
        meta=json.dumps(
            {
                "passage": passage, "seed": seed, "mode": mode,
                "controls": list(ob.CONTROLS),
                "holes": [str(h) for h in ob.HOLE_KEYS],
                "standing": list(keys.standing),
                "links": [[ob.CONTROLS[c] for c in ln] for ln in keys.links],
                "blockers": [[ob.CONTROLS[c] for c in ln] for ln in keys.blockers],
                "kind": {str(h): od.KIND.get(h, "perforation") for h in ob.HOLE_KEYS},
                "source": k314.SOURCE,
                "instrument": "oboe_design.main_oboe() (config/woodwind/oboe.json)",
                "upper_joint_x_m": od.X_UPPER, "bell_x_m": od.X_BELL,
            }
        ),  # fmt: skip
    )


if __name__ == "__main__":
    main()
