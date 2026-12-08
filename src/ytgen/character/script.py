"""From an episode's cues to the character's performance.

A cue is a small mapping, inline in the spoken text (`{pose: curious, look: reed}`, timed to the
word that follows it) or in a scene's `note:` list (timed by `at`: a beat's name, seconds from
the scene's start, "start" or "end"; `shift` moves it by seconds). What a cue may hold:

    pose: curious            a named pose (character/poses.py); `with: {lean: 0.1}` adjusts it
    look: reed               an anchor's name, [x, y], "viewer", or "free" (the pose's own gaze)
    point: reed              point at an anchor or [x, y]; `for: 1.8` seconds; `hand: l | r`
    hop: true                a hop (or its height)
    move: 0.3                walk to x (a frame fraction, an anchor's name, or "home"); `dur`
    place: 0.3               be there at once
    enter / leave / blink: true

Anchors are named places of the picture, as frame fractions (x right, y down): a scene's
`anchors:` in the episode, and a Manim scene class's `ANCHORS` (in Manim's units).

The character is on screen in the scenes that have cues or a `note:` list (an empty list will
do), and one performance runs through the whole episode, so it carries on across cuts.
"""

from __future__ import annotations

import importlib
import re

from ..tts.base import Word
from .motion import HEIGHT, HOME, MOVE_S, Performance, Point, Still

VOICE = "bf_emma"  # provisional: the character's voice is the user's call
KNOWN = {"at", "shift", "pose", "with", "look", "point", "for", "hand", "hop", "move", "dur",
         "place", "enter", "leave", "blink"}  # fmt: skip
MANIM_FRAME = (8.0 * 16 / 9, 8.0)
_NORM = re.compile(r"[^\w']+")


def from_manim(x: float, y: float) -> Point:
    """A point in Manim's units (origin at the centre, y up) as a frame fraction."""
    return 0.5 + x / MANIM_FRAME[0], 0.5 - y / MANIM_FRAME[1]


def anchors_of(scene) -> dict[str, Point]:
    out: dict[str, Point] = {}
    if scene.visual.get("kind") == "manim":
        module, cls = scene.visual["scene"].split(":")
        declared = getattr(getattr(importlib.import_module(module), cls), "ANCHORS", {})
        out.update({k: from_manim(*v) for k, v in declared.items()})
    out.update(scene.anchors)
    return out


def cue_time(words: list[Word], offset: int) -> float:
    """When the word that follows `offset` spoken letters starts."""
    spoken = 0
    for w in words:
        n = len(_NORM.sub("", w.text.lower()))
        if n and spoken >= offset:
            return w.start_s
        spoken += n
    return words[-1].end_s if words else 0.0


def _at(cue: dict, row: dict) -> float:
    at = cue.get("at", "start")
    if isinstance(at, (int, float)):
        return float(at)
    if at == "start":
        return 0.0
    if at == "end":
        return row["duration_s"]
    if at not in row["beats"]:
        raise KeyError(f"scene {row['id']}: cue at {at!r}: no such beat ({sorted(row['beats'])})")
    return row["beats"][at]


def _place(value, anchors: dict[str, Point], row: dict) -> Point:
    if isinstance(value, str):
        if value not in anchors:
            raise KeyError(f"scene {row['id']}: no anchor {value!r} (known: {sorted(anchors)})")
        return tuple(anchors[value])
    return float(value[0]), float(value[1])


def _apply(perf: Performance, t: float, cue: dict, anchors: dict[str, Point], row: dict) -> None:
    if set(cue) - KNOWN:
        raise ValueError(f"scene {row['id']}: unknown cue keys {sorted(set(cue) - KNOWN)}")

    def x_of(value) -> float:
        if value == "home":
            return perf.home[0]
        return _place(value, anchors, row)[0] if isinstance(value, str) else float(value)

    if cue.get("enter"):
        perf.enter(t)
    if "place" in cue:
        perf.move(t, x_of(cue["place"]), 1e-6)
    if "move" in cue:
        perf.move(t, x_of(cue["move"]), float(cue.get("dur", MOVE_S)))
    if "look" in cue:
        look = cue["look"]
        target = None if look in (None, "free", "none") else look if look == "viewer" else _place(look, anchors, row)  # fmt: skip
        perf.look(t - (0.1 if "pose" in cue else 0.0), target)  # the eyes lead a pose change
    if "pose" in cue:
        perf.pose(t, cue["pose"], **(cue.get("with") or {}))
    if "point" in cue:
        perf.point(t, _place(cue["point"], anchors, row), t + float(cue.get("for", 1.8)), cue.get("hand"))  # fmt: skip
    if cue.get("hop"):
        perf.hop(t, 0.14 if cue["hop"] is True else float(cue["hop"]))
    if cue.get("blink"):
        perf.blink(t)
    if cue.get("leave"):
        perf.leave(t)


def perform(ep, rows: list[dict], speech: dict) -> list[Still]:
    """The whole episode's frames. `speech`: each scene's Speech (its `lines` carry the
    character's phonemes)."""
    cfg = ep.character
    perf = Performance(
        sum(r["n_frames"] for r in rows),
        ep.fps,
        ep.size,
        seed=ep.seed,
        home=tuple(cfg.get("home", HOME)),
        height=float(cfg.get("height", HEIGHT)),
    )
    on = False
    for scene, row in zip(ep.scenes, rows, strict=True):
        t0 = row["start_s"]
        perf.show(t0, scene.has_note)
        if not scene.has_note:
            on = False
            continue
        if not on:  # back after a scene away: at home, at ease
            perf.pose(t0, "neutral", dur=1e-6)
            perf.look(t0, None, dur=1e-6)
            perf.move(t0, perf.home[0], 1e-6)
        on = True
        anchors = anchors_of(scene)
        words = [Word(**w) for w in row["words"]]
        timed = [(_at(c, row) + float(c.get("shift", 0.0)), c) for c in scene.note]
        timed += [(cue_time(words, offset), c) for offset, c in scene.cues]
        sp = speech.get(scene.id)
        lead = row["speech_at_s"]
        for line, meta in zip(scene.script, sp.lines if sp else [], strict=True):
            first, past = meta["words"]
            timed += [(cue_time(words[first:past], offset), c) for offset, c in line.cues]
            if line.speaker == "note":
                perf.say(t0 + lead, meta["phones"])
        for t, cue in sorted(timed, key=lambda c: c[0]):
            _apply(perf, t0 + t, cue, anchors, row)
    return perf.stills()
