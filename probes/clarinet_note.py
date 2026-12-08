"""Probe: one clarinet note through Tutti's own engine, with the reed's state.

Runs in TUTTI's environment (ytgen.tutti.run_probe calls Tutti's .venv python), never in
ytgen's. Changes nothing in Tutti: it plays a note the way `clarinet.blow` does and saves what
`simulate` returns (reed opening, mouthpiece pressure, radiated sound, all at FS_SIM) together
with the controls (mouth pressure) and the reed's constants as the clarinet sets them.

    python clarinet_note.py --out note.npz --args '{"written": "G3", "vel": 0.5, "seconds": 1.5}'
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from tutti.woodwind import air, clarinet
from tutti.woodwind.air import Event


def static_opening(dp: np.ndarray, p: dict) -> np.ndarray:
    """The reed's resting opening h under a steady pressure drop dp, from the engine's reed
    equation with the time derivatives zero (air.simulate: force = -dp / mu - w2 x, the roll
    below h_roll, the lay's contact below 0). Monotonic in h, so bisection."""
    w2 = (2 * math.pi * p["REED_F_HZ"]) ** 2
    h0, p_m = p["REED_OPENING_M"], p["REED_CLOSING_PA"]
    mu = p_m / h0 / w2
    w2_lay = p["LAY_STIFFNESS"] * w2
    h_roll = p["ROLL_START"] * h0 if p["REED_ROLL"] else 0.0
    roll = w2 * h0 * p["ROLL_GAIN"] if p["REED_ROLL"] else 0.0

    def resid(h, d):
        x = h - h0
        f = -d / mu - w2 * x
        if h < 0:
            f -= w2_lay * h
        if h < h_roll:
            f += roll * ((h_roll - h) / h0) ** 2
        return f  # decreasing in h

    out = np.empty_like(dp)
    for k, d in enumerate(dp):
        lo, hi = -0.5 * h0, 3 * h0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if resid(mid, d) > 0 else (lo, mid)
        out[k] = 0.5 * (lo + hi)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--args", default="{}")
    a = json.loads(ap.parse_args().args)
    out_path = ap.parse_args().out
    written, vel, seconds = a.get("written", "G3"), a.get("vel", 0.5), a.get("seconds", 1.5)

    geo = clarinet.tune(verbose=False)  # cached in Tutti; a miss would re-fit (minutes)
    midi = clarinet.midi_of(written) - clarinet.WRITTEN_SHIFT
    ev = [Event(0.02, midi, True, vel), Event(seconds, midi, False)]
    ctl = clarinet.perform(ev, seconds + 0.01, ideal=True)
    out = clarinet.simulate(geo, ctl)
    with clarinet.air_reed():  # the reed's constants as the clarinet plays them
        names = ("REED_F_HZ", "REED_DAMPING_S", "REED_ROLL", "REED_CLOSING_PA",
                 "REED_OPENING_M", "REED_WIDTH_M", "REED_SWEPT_M2", "ROLL_START",
                 "ROLL_GAIN", "LAY_STIFFNESS", "RHO", "C", "FS_SIM", "COURANT",
                 "REED_CHANNEL_M")  # fmt: skip
        params = {k: getattr(air, k) for k in names}
    params["REED_ROLL"] = bool(params["REED_ROLL"])
    params.update(
        written=written,
        concert_midi=midi,
        vel=vel,
        seconds=seconds,
        f0_hz=air.hz(midi),
        bore_length_m=geo.bore().length_m,
    )
    dp = np.linspace(-0.2, 1.8, 801) * params["REED_CLOSING_PA"]
    h_static = static_opening(dp, params)
    np.savez_compressed(
        out_path,
        fs=params["FS_SIM"],
        mouth_pa=ctl.mouth_pa.astype(np.float32),
        tongue=ctl.tongue.astype(np.float32),
        mouthpiece_pa=out["mouthpiece"].astype(np.float32),
        reed_h_m=out["reed"].astype(np.float32),
        radiated_pa=out["radiated"].astype(np.float32),
        static_dp_pa=dp,
        static_h_m=h_static,
        params=json.dumps(params),
    )
    print(json.dumps({k: params[k] for k in ("written", "concert_midi", "f0_hz", "vel")}))


if __name__ == "__main__":
    main()
