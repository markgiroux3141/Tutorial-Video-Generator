"""Lip sync: the voice's phonemes -> the mouth's shapes over time.

Kokoro's phoneme alphabet (misaki's, one character a phoneme: `A` is the vowel of "day", `I` of
"my", `W` of "now", `Y` of "boy", `O` / `Q` of "go" in American / British English) maps onto the
six lip-sync shapes of `poses.MOUTHS` plus "mid" (the half-open mouth of the quick consonants
and the schwa). Diphthongs glide between two shapes. Sounds made behind the lips (k, g, ng, h)
leave the mouth where it was.

The mapping is the usual animators' grouping of mouth shapes (provisional: model knowledge of
the Preston Blair phoneme set), not a measurement.
"""

from __future__ import annotations

Phone = tuple[str, float, float]  # symbol, start_s, end_s

SHAPE_OF: dict[str, tuple[str, ...]] = {
    **dict.fromkeys("mbp", ("closed",)),
    **dict.fromkeys("fv", ("fv",)),
    **dict.fromkeys("wuʊɹ", ("small",)),
    **dict.fromkeys("ɔɒo", ("round",)),
    **dict.fromkeys("ɑaæʌɐ", ("open",)),
    **dict.fromkeys("iɪeɛj", ("wide",)),
    **dict.fromkeys("əɜᵊᵻtdnlszθðɾʃʒʧʤ", ("mid",)),
    "A": ("mid", "wide"),
    "I": ("open", "wide"),
    "W": ("open", "small"),
    "Y": ("round", "wide"),
    "O": ("round", "small"),
    "Q": ("mid", "small"),
}
HELD = set("kɡgŋhʔ")  # no shape of their own
MARKS = set("ˈˌː")  # stress and length: their time belongs to the neighbouring sound
PAUSE_S = 0.14  # a gap this long closes the mouth
HOLD_S = 0.28  # a sound drawn out longer than this (the last one of a phrase) is let go


def keys(phones: list[Phone], rest: str = "rest") -> list[tuple[float, str]]:
    """(time, shape) keys for the mouth: each shape is aimed at from its key's time."""
    out: list[tuple[float, str]] = []
    last_end = None
    for sym, a, b in phones:
        if not sym.isalpha():  # punctuation has a time of its own, and no sound
            continue
        b = min(b, a + HOLD_S)
        if last_end is not None and a - last_end > PAUSE_S:
            out.append((last_end + 0.03, rest))
        shapes = SHAPE_OF.get(sym)
        if shapes:
            step = (b - a) / len(shapes)
            out += [(a + i * step, s) for i, s in enumerate(shapes)]
        last_end = b
    if last_end is not None:
        out.append((last_end, rest))
    return out


def split(phonemes: str, start_s: float, durations_s: list[float]) -> list[Phone]:
    """One token's phoneme string and each character's duration -> timed phones. Stress marks
    give their time to the sound after them, length marks to the sound before."""
    out: list[Phone] = []
    t, pending = start_s, 0.0
    for ch, d in zip(phonemes, durations_s, strict=True):
        if ch in "ˈˌ" or ch.isspace():
            pending += d
        elif ch == "ː" and out:
            sym, a, b = out[-1]
            out[-1] = (sym, a, round(b + d, 4))
            t += d
        else:
            out.append((ch, round(t, 4), round(t + pending + d, 4)))
            t, pending = t + pending + d, 0.0
    return out


def span(phones: list[Phone]) -> tuple[float, float]:
    return (phones[0][1], phones[-1][2]) if phones else (0.0, 0.0)
