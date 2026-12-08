"""Named poses, expressions and mouth shapes: each a few changes to the neutral `Pose`.

Signs: `tilt`, `lean`, `stem_bend` are + counter-clockwise (toward the character's left side of
the picture); `look_x` + is to the right of the picture.
"""

from __future__ import annotations

import math

from .rig import Pose

NEUTRAL = Pose()

# -- mouths: the six lip-sync shapes, two expressions, and two helpers ---------------------------
MOUTHS: dict[str, dict[str, float]] = {
    # the brief's six
    "closed": dict(mouth_w=0.40, mouth_open=0.0, mouth_smile=0.05),  # M, B, P
    "open": dict(mouth_w=0.52, mouth_open=0.80, mouth_smile=0.15, mouth_round=0.25, mouth_teeth=0.3),  # A
    "wide": dict(mouth_w=0.80, mouth_open=0.34, mouth_smile=0.50, mouth_teeth=1.0),  # E, I
    "round": dict(mouth_w=0.26, mouth_open=0.62, mouth_smile=0.0, mouth_round=1.0),  # O
    "small": dict(mouth_w=0.05, mouth_open=0.30, mouth_smile=0.0, mouth_round=1.0),  # U, W
    "fv": dict(mouth_w=0.46, mouth_open=0.22, mouth_smile=0.10, mouth_teeth=1.0, mouth_bite=1.0),  # F, V
    # expressions
    "smile": dict(mouth_w=0.86, mouth_open=0.0, mouth_smile=1.0),
    "oh": dict(mouth_w=0.10, mouth_open=0.42, mouth_smile=0.0, mouth_round=1.0),  # a small surprise
    # helpers: the mouth at rest, and the half-open shape of the quick consonants and the schwa
    "rest": dict(mouth_w=0.50, mouth_open=0.0, mouth_smile=0.45),
    "mid": dict(mouth_w=0.50, mouth_open=0.24, mouth_smile=0.25, mouth_teeth=0.6),
}  # fmt: skip
_MOUTH_ZERO = dict(mouth_round=0.0, mouth_teeth=0.0, mouth_bite=0.0, mouth_x=0.0)
LIPSYNC_SHAPES = ("closed", "open", "wide", "round", "small", "fv")


def mouth(name: str) -> dict[str, float]:
    """All the mouth's numbers for a named shape."""
    return {**_MOUTH_ZERO, **MOUTHS[name]}


# -- poses ---------------------------------------------------------------------------------------
_D = math.radians
POSES: dict[str, dict[str, float]] = {
    "neutral": {},
    # Head tilted, one brow up, the stem and flag perked.
    "curious": dict(
        tilt=_D(9), brow_r=1.0, brow_l=-0.15, brow_l_rot=_D(-6), eye=1.05,
        mouth_w=0.30, mouth_smile=0.30, mouth_x=0.35,
        stem_lean=_D(-4), stem_bend=_D(10), flag=_D(24),
    ),
    # Leaning in for a close look (to its left; give `lean` and `face_x` the other sign for the right).
    "peer": dict(
        lean=_D(7), tilt=_D(4), face_x=-0.5, lid=0.76, squint=0.28, brow_l=-0.50, brow_r=-0.25,
        brow_l_rot=_D(-7), brow_r_rot=_D(-4), mouth_w=0.20, mouth_smile=0.05,
        stem_bend=_D(12), flag=_D(12),
    ),
    # Brows knit, the stem droops.
    "confused": dict(
        tilt=_D(-7), brow_l=0.35, brow_r=-0.10, brow_l_rot=_D(20), brow_r_rot=_D(14), lid=0.88,
        mouth_w=0.30, mouth_smile=-0.60, mouth_x=-0.55,
        stem_lean=_D(-4), stem_bend=_D(-46), flag=_D(22), squash=-0.025,
    ),
    # Hand to the chin, eyes up.
    "thinking": dict(
        tilt=_D(5), look_x=-0.55, look_y=0.80, brow_l=0.70, brow_r=0.15, brow_r_rot=_D(-8),
        mouth_w=0.26, mouth_smile=0.10, mouth_x=0.50,
        rh_x=0.105, rh_y=-0.215, stem_bend=_D(16), flag=_D(-6),
    ),
    # It gets it: eyes wide, arms up, the flag flicks (the hop is a gesture, see motion.py).
    "aha": dict(
        eye=1.14, pupil=0.92, brow_l=1.0, brow_r=1.0, squash=0.045,
        mouth_w=0.66, mouth_open=0.62, mouth_smile=0.85, mouth_teeth=0.8, mouth_round=0.15,
        lh_x=-0.42, lh_y=0.10, rh_x=0.43, rh_y=0.13, stem_bend=_D(8), flag=_D(42),
    ),
    # Delighted: the smile reaches the eyes.
    "happy": dict(
        squint=0.55, brow_l=0.45, brow_r=0.45, mouth_w=0.84, mouth_open=0.30, mouth_smile=1.0,
        mouth_teeth=1.0, flag=_D(16),
    ),
    "surprised": dict(
        eye=1.17, pupil=0.80, brow_l=1.0, brow_r=1.0, squash=0.03, **mouth("oh"),
        lh_x=-0.42, lh_y=-0.16, rh_x=0.43, rh_y=-0.14, stem_bend=_D(4), flag=_D(50),
    ),
    "point_left": dict(
        tilt=_D(4), face_x=-0.85, look_x=-0.90, look_y=0.10, brow_l=0.4, brow_r=0.4,
        mouth_w=0.42, mouth_open=0.20, mouth_smile=0.5, mouth_teeth=0.5,
        lh_x=-0.565, lh_y=-0.045, l_point=1.0, l_finger=_D(176), stem_bend=_D(8), flag=_D(10),
    ),
    "point_right": dict(
        tilt=_D(-4), face_x=0.85, look_x=0.90, look_y=0.10, brow_l=0.4, brow_r=0.4,
        mouth_w=0.42, mouth_open=0.20, mouth_smile=0.5, mouth_teeth=0.5,
        rh_x=0.575, rh_y=-0.02, r_point=1.0, r_finger=_D(4), stem_bend=_D(-8), flag=_D(10),
    ),
    # Palms out, brows up, the head sinks between the shoulders.
    "shrug": dict(
        tilt=_D(6), squash=-0.05, brow_l=0.9, brow_r=0.9, brow_l_rot=_D(14), brow_r_rot=_D(14),
        lid=0.90, mouth_w=0.46, mouth_smile=-0.45,
        lh_x=-0.43, lh_y=-0.03, rh_x=0.44, rh_y=0.0, stem_bend=_D(-18), flag=_D(-4),
    ),
    # Talking: a hand joins in (the mouth comes from the lip sync).
    "talking": dict(
        tilt=_D(3), brow_l=0.35, brow_r=0.35, eye=1.02, lh_x=-0.43, lh_y=-0.13, **mouth("open"),
    ),
    # Listening: still, attentive, the flag half raised.
    "listening": dict(
        tilt=_D(-6), brow_l=0.30, brow_r=0.30, eye=1.04, mouth_w=0.34, mouth_smile=0.30,
        stem_lean=_D(3), flag=_D(14),
    ),
}  # fmt: skip


def pose(name: str, **more: float) -> Pose:
    return NEUTRAL.but(**{**POSES[name], **more})
