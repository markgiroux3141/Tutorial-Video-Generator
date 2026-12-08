"""The note: an eighth note with a face, as one parametric rig.

`build(pose)` turns a `Pose` (a flat set of numbers) into a list of `Shape`s: cubic Bezier paths
with a flat fill and / or a stroke, back to front. Nothing else is drawn, so every expression is a
point in the pose's space and any two blend smoothly (`Pose.blend`).

Character space: the origin is on the ground between the feet, x right, y up, and 1.0 is the
standing height (ground to the top of the stem). Stroke widths are in the same unit.

The design (proportions, colours) is ours, 2026-12-08: `design: by eye, on the brief in
docs/handoffs/NOTE_CHARACTER_DESIGN.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

# -- colours -----------------------------------------------------------------------------------
# Jade: the one hue the diagrams' palette leaves free (brass, air blue, reed red, lay violet,
# cane yellow are physics; see visuals/theme.py).
BODY = "#5fd0a4"
SHADE = "#2f8f6e"  # the darker tone: outlines, the head's underside
INK = "#12332a"  # brows, lid lines, the mouth's line
EYE = "#f6f3ec"
PUPIL = "#141a20"
MOUTH = "#4a1626"
TONGUE = "#e0707a"
TEETH = "#f6f3ec"

# -- proportions (character units) ---------------------------------------------------------------
HEAD_A, HEAD_B = 0.305, 0.238  # the head's half axes
HEAD_SLANT = math.radians(17)  # a note head leans up to the right
LEG = 0.125  # ground to the head's underside
OUTLINE = 0.011
STEM_W = 0.044
STEM_LEN = 0.524
STEM_AT = (0.262, 0.085)  # where the stem leaves the head (head frame)
LIMB_W = 0.034
ARM = (0.155, 0.150)  # upper arm, forearm
SHOULDER_L, SHOULDER_R = (-0.262, -0.075), (0.272, -0.045)
HAND_R = 0.047
HIP_L, HIP_R = (-0.095, -0.17), (0.105, -0.17)
FOOT_L, FOOT_R = (-0.115, 0.027), (0.125, 0.027)
FOOT = (0.062, 0.027)
FACE_AT = (0.030, -0.004)  # the face's centre on the head
EYE_DX, EYE_Y = 0.098, 0.03
EYE_RX, EYE_RY = 0.076, 0.096
PUPIL_R = 0.047
BROW_Y, BROW_LEN, BROW_W = 0.122, 0.098, 0.023
MOUTH_Y = -0.112


def head_centre_y() -> float:
    """The head's centre above the ground at rest (its underside sits on the legs)."""
    return LEG + math.hypot(HEAD_A * math.sin(HEAD_SLANT), HEAD_B * math.cos(HEAD_SLANT))


# -- the pose ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Pose:
    """Every number the rig takes. Angles in radians, lengths in character units."""

    # the body
    lean: float = 0.0  # the whole body about the feet (+ to its left, counter-clockwise)
    tilt: float = 0.0  # the head about its centre (+ counter-clockwise)
    squash: float = 0.0  # + taller and thinner, - shorter and wider (area kept)
    crouch: float = 0.0  # the head drops, the legs bend
    hop: float = 0.0  # the whole character above the ground
    # the face
    face_x: float = 0.0  # the features slide on the head, -1..1: a small turn of the head
    face_y: float = 0.0
    look_x: float = 0.0  # the pupils, -1..1 (the vector is clamped to the unit circle)
    look_y: float = 0.0
    lid: float = 1.0  # upper lids: 1 open, 0 shut
    squint: float = 0.0  # lower lids pushed up, 0..1 (a smile reaches the eyes)
    eye: float = 1.0  # the eyes' size
    pupil: float = 1.0  # the pupils' size
    brow_l: float = 0.0  # each brow's height, -1..1
    brow_r: float = 0.0
    brow_l_rot: float = 0.0  # + the inner end rises (worried), - it drops (intent)
    brow_r_rot: float = 0.0
    # the mouth
    mouth_w: float = 0.50  # half width, 0..1
    mouth_open: float = 0.0  # 0..1
    mouth_smile: float = 0.45  # corners up (+) or down (-), -1..1
    mouth_round: float = 0.0  # 0 a lens with pointed corners, 1 an oval
    mouth_teeth: float = 0.0  # the upper teeth show, 0..1
    mouth_bite: float = 0.0  # the teeth rest on the lower lip (F, V), 0..1
    mouth_x: float = 0.0  # the mouth slides sideways (a smirk), -1..1
    # the stem and its flag
    stem_lean: float = 0.0  # the stem's angle where it leaves the head (+ counter-clockwise)
    stem_bend: float = 0.0  # its curl from base to tip (+ counter-clockwise, toward the face)
    flag: float = 0.0  # the flag about the stem's tip (+ lifts it)
    # the arms: each hand's place relative to the head's centre, and its pointing finger
    lh_x: float = -0.365
    lh_y: float = -0.300
    rh_x: float = 0.375
    rh_y: float = -0.275
    l_point: float = 0.0  # 0 a mitten, 1 the index finger out
    r_point: float = 0.0
    l_finger: float = math.radians(-100)  # the finger's direction (absolute)
    r_finger: float = math.radians(-80)

    def blend(self, other: Pose, u: float) -> Pose:
        """The pose a fraction `u` of the way to `other`."""
        if u <= 0.0:
            return self
        if u >= 1.0:
            return other
        return Pose(*(a + (b - a) * u for a, b in zip(self.values(), other.values(), strict=True)))

    def values(self) -> tuple[float, ...]:
        return tuple(getattr(self, f.name) for f in fields(self))

    def but(self, **changes: float) -> Pose:
        return replace(self, **changes)


POSE_FIELDS = tuple(f.name for f in fields(Pose))


# -- paths ---------------------------------------------------------------------------------------
Cmd = tuple  # ("M", x, y) | ("L", x, y) | ("C", x1, y1, x2, y2, x, y) | ("Z",)
KAPPA = 0.5522847498


class Path:
    """A list of move / line / cubic / close commands."""

    def __init__(self, cmds: list[Cmd] | None = None):
        self.cmds: list[Cmd] = cmds or []

    def M(self, x, y) -> Path:
        self.cmds.append(("M", float(x), float(y)))
        return self

    def L(self, x, y) -> Path:
        self.cmds.append(("L", float(x), float(y)))
        return self

    def C(self, x1, y1, x2, y2, x, y) -> Path:
        self.cmds.append(("C", *(float(v) for v in (x1, y1, x2, y2, x, y))))
        return self

    def Q(self, cx, cy, x, y) -> Path:
        """A quadratic, raised to a cubic."""
        x0, y0 = self.cmds[-1][-2:]
        return self.C(
            x0 + 2 / 3 * (cx - x0), y0 + 2 / 3 * (cy - y0),
            x + 2 / 3 * (cx - x), y + 2 / 3 * (cy - y), x, y,
        )  # fmt: skip

    def Z(self) -> Path:
        self.cmds.append(("Z",))
        return self

    def map(self, m: np.ndarray) -> Path:
        """This path under the affine map `m` (2 x 3)."""
        out = []
        for c in self.cmds:
            xy = np.array(c[1:], float).reshape(-1, 2)
            xy = xy @ m[:, :2].T + m[:, 2]
            out.append((c[0], *xy.ravel().tolist()))
        return Path(out)

    def points(self) -> np.ndarray:
        """Every on-curve and control point (n x 2)."""
        pts = [v for c in self.cmds for v in c[1:]]
        return np.array(pts, float).reshape(-1, 2)


def ellipse(cx: float, cy: float, rx: float, ry: float, rot: float = 0.0) -> Path:
    p = Path().M(rx, 0)
    k = KAPPA
    p.C(rx, k * ry, k * rx, ry, 0, ry).C(-k * rx, ry, -rx, k * ry, -rx, 0)
    p.C(-rx, -k * ry, -k * rx, -ry, 0, -ry).C(k * rx, -ry, rx, -k * ry, rx, 0).Z()
    return p.map(affine(cx, cy, rot))


def polyline(pts) -> Path:
    p = Path().M(*pts[0])
    for q in pts[1:]:
        p.L(*q)
    return p


def affine(tx=0.0, ty=0.0, rot=0.0, sx=1.0, sy=1.0) -> np.ndarray:
    """Scale, then rotate, then translate."""
    c, s = math.cos(rot), math.sin(rot)
    return np.array([[c * sx, -s * sy, tx], [s * sx, c * sy, ty]])


def then(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The map `a` followed by `b`."""
    return np.hstack([b[:, :2] @ a[:, :2], (b[:, :2] @ a[:, 2] + b[:, 2])[:, None]])


def apply(m: np.ndarray, p) -> np.ndarray:
    return m[:, :2] @ np.asarray(p, float) + m[:, 2]


@dataclass
class Shape:
    name: str
    path: Path
    fill: str | None = None
    stroke: str | None = None
    width: float = 0.0
    clip: Path | None = None
    alpha: float = 1.0


# -- the parts -----------------------------------------------------------------------------------
@dataclass
class Frame:
    """Where the pose puts the rig's landmarks, in character space."""

    head: np.ndarray  # the head frame's map (head units -> character space)
    centre: np.ndarray
    face: np.ndarray  # the face's map
    eye_l: np.ndarray
    eye_r: np.ndarray
    shoulder_l: np.ndarray
    shoulder_r: np.ndarray
    stem_base: np.ndarray
    stem_tip: np.ndarray
    stem_tip_angle: float


def _stretch(squash: float) -> tuple[float, float]:
    sy = 1.0 + squash
    return 1.0 / sy, sy


def frame(pose: Pose) -> Frame:
    sx, sy = _stretch(pose.squash)
    rest_c = head_centre_y()
    cy = LEG - pose.crouch + (rest_c - LEG) * sy
    lean = affine(0, pose.hop, pose.lean)
    centre = apply(lean, (0.0, cy))
    head = affine(centre[0], centre[1], pose.tilt + pose.lean, sx, sy)
    face = then(affine(FACE_AT[0] + 0.045 * pose.face_x, FACE_AT[1] + 0.028 * pose.face_y), head)
    base = apply(head, STEM_AT)
    a0 = math.pi / 2 + pose.tilt + pose.lean + pose.stem_lean
    tip, tip_angle = _stem_points(base, a0, pose.stem_bend)[-1], a0 + pose.stem_bend
    return Frame(
        head=head,
        centre=centre,
        face=face,
        eye_l=apply(face, (-EYE_DX, EYE_Y)),
        eye_r=apply(face, (EYE_DX, EYE_Y)),
        shoulder_l=apply(head, SHOULDER_L),
        shoulder_r=apply(head, SHOULDER_R),
        stem_base=base,
        stem_tip=tip,
        stem_tip_angle=tip_angle,
    )


def _stem_points(base: np.ndarray, a0: float, bend: float, n: int = 14) -> np.ndarray:
    """The stem's centre line: an arc of constant curvature from the base."""
    ds = STEM_LEN / n
    pts = [np.asarray(base, float)]
    for i in range(n):
        a = a0 + bend * (i + 0.5) / n
        pts.append(pts[-1] + ds * np.array([math.cos(a), math.sin(a)]))
    return np.array(pts)


def _flag(tip: np.ndarray, angle: float, lift: float) -> Path:
    """The flag, drawn hanging from the stem's tip; `lift` swings it up about the tip."""
    w = STEM_W / 2
    p = Path().M(-w, 0.012)
    p.C(0.02, -0.10, 0.27, -0.13, 0.195, -0.385)  # the outer edge, out and down to the tail
    p.C(0.215, -0.255, 0.10, -0.215, -w, -0.170)  # the inner edge, back to the stem
    p.Z()
    swing = affine(0, 0, lift)
    return p.map(then(swing, affine(tip[0], tip[1], angle - math.pi / 2)))


def _ik(shoulder: np.ndarray, hand: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray]:
    """A two-bone arm: the elbow and the (reachable) hand. `side` -1 bends it to the left."""
    l1, l2 = ARM
    d = hand - shoulder
    dist = float(np.hypot(*d))
    reach = float(np.clip(dist, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4))
    u = d / dist if dist > 1e-9 else np.array([0.0, -1.0])
    hand = shoulder + u * reach
    a = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    elbow = shoulder + u * a + side * h * np.array([-u[1], u[0]])
    return elbow, hand


def _limb(name: str, a: np.ndarray, mid: np.ndarray, b: np.ndarray) -> list[Shape]:
    """A noodle from a to b, pulled toward `mid` (the elbow, the knee)."""
    ctrl = mid + 0.25 * (mid - (a + b) / 2)
    path = Path().M(*a).Q(ctrl[0], ctrl[1], b[0], b[1])
    return [
        Shape(name + "_edge", path, stroke=SHADE, width=LIMB_W + 2 * OUTLINE),
        Shape(name, path, stroke=BODY, width=LIMB_W),
    ]


def _arm(name: str, shoulder, hand_at, side: float, point: float, finger: float) -> list[Shape]:
    elbow, hand = _ik(shoulder, hand_at, side)
    shapes = []
    tip = None
    if point > 0.02:
        d = np.array([math.cos(finger), math.sin(finger)])
        tip = hand + d * (HAND_R + 0.074 * point)
        shapes.append(
            Shape(name + "_finger_edge", polyline([hand, tip]), stroke=SHADE, width=0.03 + 2 * OUTLINE)
        )  # fmt: skip
    shapes += _limb(name, np.asarray(shoulder, float), elbow, hand)
    shapes.append(
        Shape(name + "_hand", ellipse(hand[0], hand[1], HAND_R, HAND_R), BODY, SHADE, OUTLINE)
    )
    if tip is not None:
        shapes.append(Shape(name + "_finger", polyline([hand, tip]), stroke=BODY, width=0.03))
    return shapes


def _leg(name: str, hip: np.ndarray, foot: tuple[float, float], hop: float, out: float):
    ankle = np.array([foot[0] - 0.012 * out, foot[1] + hop + 0.012])
    span = ankle - hip
    dist = float(np.hypot(*span))
    slack = max(0.0, LEG * 1.25 - dist)  # a short leg bows outward: the knee
    mid = (hip + ankle) / 2 + np.array([out * (0.012 + 0.9 * slack), 0.0])
    shapes = _limb(name, hip, mid, ankle)
    shapes.append(
        Shape(name + "_foot", ellipse(foot[0] + 0.02 * out, foot[1] + hop, *FOOT), BODY, SHADE, OUTLINE)
    )  # fmt: skip
    return shapes


def _eye(name: str, face: np.ndarray, x: float, pose: Pose) -> list[Shape]:
    rx, ry = EYE_RX * pose.eye, EYE_RY * pose.eye
    here = then(affine(x, EYE_Y), face)
    ball = ellipse(0, 0, rx, ry).map(here)
    look = np.array([pose.look_x, pose.look_y])
    n = float(np.hypot(*look))
    if n > 1.0:
        look = look / n
    pr = PUPIL_R * pose.pupil
    px, py = look[0] * (rx - pr) * 0.80, look[1] * (ry - pr) * 0.80
    shapes = [
        Shape(name, ball, fill=EYE),
        Shape(name + "_pupil", ellipse(px, py, pr, pr * 1.06).map(here), fill=PUPIL, clip=ball),
        Shape(
            name + "_glint",
            ellipse(px - 0.33 * pr, py + 0.36 * pr, 0.30 * pr, 0.30 * pr).map(here),
            fill=EYE,
            clip=ball,
        ),
    ]
    # Lids: body-coloured covers from above and below, clipped to the eye, edged in ink. The
    # upper lid does the blinking; the lower one comes up to meet it (and for a smile).
    shut_y, over = -0.26 * ry, 1.25
    cu = 1.0 - pose.lid
    cl = max(pose.squint, cu * cu)
    k_shut = ry * (-0.16 + 0.90 * pose.squint)  # shut: a soft U, or an arch when smiling
    yu = 1.08 * ry + (shut_y - 1.08 * ry) * cu
    ku = ry * 0.30 * (1.0 - cu) + k_shut * cu
    yl = -1.08 * ry + (shut_y + 1.08 * ry) * cl
    kl = ry * -0.30 * (1.0 - cl) * (1.0 - pose.squint) + k_shut * cl
    shut = cu > 0.9
    for part, on, y, k, far, ink in (
        ("lid", cu > 0.005, yu, ku, 2 * ry, INK),
        ("low", cl > 0.005, yl, kl, -2 * ry, INK if shut else SHADE),
    ):
        if not on:
            continue
        cover = Path().M(-over * rx, far).L(-over * rx, y - k)
        cover.Q(0, y + k, over * rx, y - k).L(over * rx, far).Z()
        edge = Path().M(-over * rx, y - k).Q(0, y + k, over * rx, y - k)
        shapes.append(Shape(f"{name}_{part}", cover.map(here), fill=BODY, clip=ball))
        shapes.append(Shape(f"{name}_{part}_edge", edge.map(here), stroke=ink, width=0.013, clip=ball))  # fmt: skip
    shapes.append(Shape(name + "_rim", ball, stroke=SHADE, width=OUTLINE * 0.9))
    return shapes


def _brow(name: str, face: np.ndarray, x: float, inner: float, lift: float, rot: float, eye: float):
    """A brow over the eye at x; `inner` is +1 if the nose side is to the right of it."""
    y = EYE_Y + EYE_RY * (eye - 1.0) + BROW_Y + 0.028 * lift
    half = BROW_LEN / 2
    here = then(affine(x - 0.006 * inner, y, rot * inner), face)
    path = Path().M(-half, -0.004).Q(0, 0.016, half, -0.004)
    return Shape(name, path.map(here), stroke=INK, width=BROW_W)


def _mouth(face: np.ndarray, pose: Pose) -> list[Shape]:
    w = 0.022 + 0.086 * pose.mouth_w
    op = 0.105 * pose.mouth_open
    rnd = pose.mouth_round
    lift = 0.034 * pose.mouth_smile * (1.0 - 0.6 * rnd)  # the corners above the middle
    here = then(affine(0.022 * pose.mouth_x, MOUTH_Y, 0.10 * pose.mouth_x), face)
    if op < 0.004:  # shut: one line
        line = Path().M(-w, lift).C(-0.45 * w, -lift, 0.45 * w, -lift, w, lift)
        return [Shape("mouth", line.map(here), stroke=INK, width=0.017)]
    top = -lift + 0.42 * op * rnd + 0.10 * op
    bot = top - op
    hv_t, hv_b = (
        (top - lift) * (0.25 + 0.75 * rnd) * KAPPA * 1.6,
        (lift - bot) * (0.3 + 0.7 * rnd) * KAPPA,
    )
    hh = w * (0.62 - 0.07 * rnd)
    lips = Path().M(-w, lift)
    lips.C(-w, lift + hv_t, -hh, top, 0, top).C(hh, top, w, lift + hv_t, w, lift)
    lips.C(w, lift - hv_b, hh, bot, 0, bot).C(-hh, bot, -w, lift - hv_b, -w, lift).Z()
    lips = lips.map(here)
    shapes = [Shape("mouth", lips, fill=MOUTH)]
    tongue = ellipse(0.0, bot - 0.012 + 0.030 * pose.mouth_open, 0.62 * w, 0.045)
    shapes.append(Shape("tongue", tongue.map(here), fill=TONGUE, clip=lips))
    if pose.mouth_teeth > 0.02:
        depth = (0.30 + 0.25 * pose.mouth_bite) * op * pose.mouth_teeth + 0.004
        teeth = (
            Path().M(-w, top + 0.05).L(-w, top - depth).Q(0, top - depth - 0.006, w, top - depth)
        )
        teeth.L(w, top + 0.05).Z()
        shapes.append(Shape("teeth", teeth.map(here), fill=TEETH, clip=lips))
    shapes.append(Shape("mouth_line", lips, stroke=INK, width=0.013))
    return shapes


def build(pose: Pose) -> list[Shape]:
    """The character in this pose: shapes in character space, back to front."""
    f = frame(pose)
    shapes: list[Shape] = []
    # Legs and feet (behind the head).
    shapes += _leg("leg_l", apply(f.head, HIP_L), FOOT_L, pose.hop, -1.0)
    shapes += _leg("leg_r", apply(f.head, HIP_R), FOOT_R, pose.hop, +1.0)
    # The stem and its flag (the stem's base hides behind the head).
    a0 = math.pi / 2 + pose.tilt + pose.lean + pose.stem_lean
    stem = polyline(_stem_points(f.stem_base, a0, pose.stem_bend))
    flag = _flag(f.stem_tip, f.stem_tip_angle, pose.flag)
    shapes += [
        Shape("flag", flag, BODY, SHADE, OUTLINE),
        Shape("stem_edge", stem, stroke=SHADE, width=STEM_W + 2 * OUTLINE),
        Shape("stem", stem, stroke=BODY, width=STEM_W),
        Shape("flag_join", flag, fill=BODY),
    ]
    # The head, with a darker underside.
    head = ellipse(0, 0, HEAD_A, HEAD_B, HEAD_SLANT).map(f.head)
    under = ellipse(0.03, 0.055, HEAD_A * 1.02, HEAD_B * 1.02, HEAD_SLANT).map(f.head)
    shapes += [
        Shape("head_shade", head, fill=SHADE),
        Shape("head", under, fill=BODY, clip=head),
        Shape("head_rim", head, stroke=SHADE, width=OUTLINE),
    ]
    # The face.
    shapes += _eye("eye_l", f.face, -EYE_DX, pose)
    shapes += _eye("eye_r", f.face, +EYE_DX, pose)
    shapes.append(_brow("brow_l", f.face, -EYE_DX, +1.0, pose.brow_l, pose.brow_l_rot, pose.eye))
    shapes.append(_brow("brow_r", f.face, +EYE_DX, -1.0, pose.brow_r, pose.brow_r_rot, pose.eye))
    shapes += _mouth(f.face, pose)
    # The arms, in front.
    lh = f.centre + np.array([pose.lh_x, pose.lh_y])
    rh = f.centre + np.array([pose.rh_x, pose.rh_y])
    shapes += _arm("arm_l", f.shoulder_l, lh, -1.0, pose.l_point, pose.l_finger)
    shapes += _arm("arm_r", f.shoulder_r, rh, +1.0, pose.r_point, pose.r_finger)
    return shapes


def reach(pose: Pose, hand: str, toward: np.ndarray, stretch: float = 0.97) -> dict[str, float]:
    """The pose changes that point `hand` ("l" or "r") at `toward` (character space): the arm
    out toward it, the index finger along the line."""
    f = frame(pose)
    shoulder = f.shoulder_l if hand == "l" else f.shoulder_r
    d = np.asarray(toward, float) - shoulder
    n = float(np.hypot(*d)) or 1.0
    at = shoulder + d / n * min(n, sum(ARM) * stretch) - f.centre
    return {
        f"{hand}h_x": float(at[0]),
        f"{hand}h_y": float(at[1]),
        f"{hand}_point": 1.0,
        f"{hand}_finger": math.atan2(d[1], d[0]),
    }
