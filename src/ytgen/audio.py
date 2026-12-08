"""Loudness and mixing.

Two targets, never confused:
- comparisons (instrument A/B, sim vs real) are matched at -20 LUFS, Tutti's rule, so loudness
  can't bias the ear;
- the finished video's mix is mastered to -14 LUFS integrated, YouTube's playback reference
  (louder uploads are turned down, quieter ones are not turned up), with peaks under -1 dBTP.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln

COMPARE_LUFS = -20.0
MASTER_LUFS = -14.0
PEAK_CEILING_DB = -1.0


def lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness (ITU-R BS.1770-4). Clips under 0.4 s are padded with silence."""
    x = np.asarray(audio, dtype=np.float64)
    min_len = int(0.4 * sr) + 1
    if len(x) < min_len:
        x = np.pad(x, (0, min_len - len(x)))
    return float(pyln.Meter(sr).integrated_loudness(x))


def gain_to(audio: np.ndarray, sr: int, target_lufs: float) -> float:
    """The linear gain that brings `audio` to `target_lufs`."""
    level = lufs(audio, sr)
    if not np.isfinite(level):
        return 1.0
    return float(10 ** ((target_lufs - level) / 20))


def normalize(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    return (audio * gain_to(audio, sr, target_lufs)).astype(np.float32)


def peak_db(audio: np.ndarray, oversample: int = 4) -> float:
    """Sample peak of a 4x oversampled copy, a cheap stand-in for true peak."""
    x = np.asarray(audio, dtype=np.float64)
    if len(x) == 0:
        return -np.inf
    n = len(x) * oversample
    spec = np.fft.rfft(x)
    up = np.fft.irfft(spec, n) * oversample
    peak = max(np.max(np.abs(up)), np.max(np.abs(x)))
    return float(20 * np.log10(peak + 1e-12))


def bounds(x: np.ndarray, sr: int, floor_db: float = -45.0, keep_s: float = 0.03) -> tuple[int, int]:  # fmt: skip
    """Where a clip's sound is: [first, past last] sample over `floor_db` of its peak, widened
    by `keep_s`. (0, len) for silence."""
    env = np.abs(x)
    if not env.any():
        return 0, len(x)
    loud = np.flatnonzero(env > env.max() * 10 ** (floor_db / 20))
    k = round(keep_s * sr)
    return max(0, int(loud[0]) - k), min(len(x), int(loud[-1]) + 1 + k)


def cut(x: np.ndarray, sr: int, a: int, b: int, fade_s: float = 0.005) -> np.ndarray:
    """x[a:b] with a raised-cosine fade at each end."""
    y = np.array(x[a:b], np.float32)
    n = min(len(y) // 2, round(fade_s * sr))
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def silence(seconds: float, sr: int) -> np.ndarray:
    return np.zeros(max(0, round(seconds * sr)), dtype=np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (scipy's Kaiser window), exact for rational ratios."""
    from math import gcd

    from scipy.signal import resample_poly

    if sr_in == sr_out:
        return np.asarray(x, np.float32)
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_insert(path, spec: dict, sr_out: int) -> np.ndarray:
    """A sound insert: a wav, or one channel of a probe's npz (`channel`, rate in `fs`), cut to
    [from_s, to_s], resampled, with raised-cosine fades of `fade_s` at both ends."""
    from pathlib import Path

    import soundfile as sf

    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path)
        x, sr = d[spec.get("channel", "radiated_pa")].astype(np.float64), int(d["fs"])
    else:
        x, sr = sf.read(path, dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
    a = round(float(spec.get("from_s", 0.0)) * sr)
    b = round(float(spec["to_s"]) * sr) if "to_s" in spec else len(x)
    y = resample(x[a:b], sr, sr_out)
    n = min(len(y) // 2, round(float(spec.get("fade_s", 0.02)) * sr_out))
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y.astype(np.float32)
