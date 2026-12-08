"""The character's acting: cues on a clock -> one pose a frame.

A `Performance` collects cues (change pose, look at a point, point at it, hop, say these
phonemes, walk over there) and `stills()` plays them: poses blend, the eyes lead, the lids
blink, the chest breathes, and the stem and flag trail behind every move on springs.

Times are seconds on the performance's clock. Places on screen are frame fractions `(x, y)`,
x right and y down, so one script serves every frame size.

Motion notes (30 fps; the numbers below are seconds):
- a pose change takes 0.40 s (12 frames), ease in-out; the eyes go first, in 0.20 s, ease-out;
- a blink is 0.07 closing, 0.035 shut, 0.11 opening (6-7 frames), every 2.2-5.5 s, at random
  from the seed, and on every large jump of the eyes;
- the breath is a 1 % squash and stretch every 3.6 s;
- the hop: 0.13 crouch, 0.07 push, 0.36 in the air, a 0.05 landing squash that rings out;
- the stem (3.1 Hz, damping 0.26) and the flag (2.3 Hz, 0.20) are driven springs: they lag the
  head's accelerations and overshoot each pose's own stem and flag angles.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from . import lipsync, poses, rig
from .rig import Pose

Point = tuple[float, float]  # frame fractions, y down

HOME: Point = (0.885, 0.835)  # the feet: the right corner, on top of the captions' band
HEIGHT = 0.30  # standing height, as a fraction of the frame's height
POSE_S, LOOK_S, POINT_S, MOVE_S = 0.40, 0.20, 0.36, 0.9
MOUTH_FIELDS = tuple(f for f in rig.POSE_FIELDS if f.startswith("mouth_"))


def smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def ease_out(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 1.0 - (1.0 - u) ** 3


def rng(seed: int, name: str) -> np.random.Generator:
    """All randomness: a generator per (seed, name)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])


@dataclass(frozen=True)
class Still:
    """One frame: the pose, where the feet stand (pixels, y down) and the height in pixels."""

    pose: Pose
    x: float
    y: float
    scale: float
    visible: bool = True

    def key(self) -> tuple:
        return (*(round(v, 6) for v in self.pose.values()), round(self.x, 3), round(self.y, 3),
                round(self.scale, 3), self.visible)  # fmt: skip


class Performance:
    def __init__(
        self,
        n_frames: int,
        fps: int,
        size: tuple[int, int],
        seed: int = 0,
        home: Point = HOME,
        height: float = HEIGHT,
        start: str = "neutral",
        life: float = 1.0,
    ):
        self.n_frames, self.fps, self.size, self.seed = n_frames, fps, size, seed
        self.home, self.height, self.life = home, height, life
        self.start = poses.pose(start)
        self._poses: list[tuple[float, Pose, float]] = []
        self._looks: list[tuple[float, Point | str | None, float]] = []
        self._points: list[tuple[float, float, Point, str | None]] = []
        self._hops: list[tuple[float, float]] = []
        self._moves: list[tuple[float, float, float]] = []
        self._rises: list[tuple[float, float, float]] = []
        self._shown: list[tuple[float, bool]] = []
        self._talks: list[list[tuple[float, str]]] = []
        self._blinks: list[float] = []

    # -- cues ----------------------------------------------------------------------------------
    def pose(self, t: float, name: str | Pose, dur: float = POSE_S, **more: float) -> None:
        """Blend to a named pose (plus any changes to it) from time `t`."""
        target = name.but(**more) if isinstance(name, Pose) else poses.pose(name, **more)
        self._poses.append((t, target, dur))

    def look(self, t: float, target: Point | str | None, dur: float = LOOK_S) -> None:
        """Look at a point of the frame, at the "viewer", or (None) wherever the pose looks."""
        self._looks.append((t, target, dur))

    def point(self, t: float, target: Point, until: float, hand: str | None = None) -> None:
        """Point at a place from `t` to `until` (the nearer hand, unless told "l" or "r")."""
        self._points.append((t, until, target, hand))

    def hop(self, t: float, height: float = 0.14) -> None:
        self._hops.append((t, height))

    def move(self, t: float, x: float, dur: float = MOVE_S) -> None:
        """Walk to another place along the ground (`x` a frame fraction)."""
        self._moves.append((t, x, dur))

    def enter(self, t: float, dur: float = 0.45) -> None:
        """Rise into the frame from below."""
        self._rises += [(t - 1e-6, 1.0, 1e-6), (t, 0.0, dur)]

    def leave(self, t: float, dur: float = 0.40) -> None:
        self._rises.append((t, 1.0, dur))

    def show(self, t: float, on: bool = True) -> None:
        """Present or absent from `t` (a cut, not a move)."""
        self._shown.append((t, on))

    def say(self, t: float, phones: list[lipsync.Phone]) -> None:
        """Move the mouth to these phonemes; their times count from `t`."""
        if phones:
            self._talks.append([(t + at, shape) for at, shape in lipsync.keys(phones)])

    def blink(self, t: float) -> None:
        self._blinks.append(t)

    # -- playing -------------------------------------------------------------------------------
    def stills(self) -> list[Still]:
        w, h = self.size
        scale = self.height * h
        ground = self.home[1] * h
        blinks = sorted(self._blinks + self._auto_blinks())
        raw: list[tuple[Pose, float, float, bool]] = []
        for i in range(self.n_frames):
            t = i / self.fps
            pose = self._base(t)
            x = self._fold(self._moves, t, self.home[0], smooth) * w
            rise = self._fold(self._rises, t, 0.0, ease_out)
            y = ground + rise * (h - ground + 1.25 * scale)
            hop, crouch, squash = self._hopping(t)
            pose = pose.but(hop=pose.hop + hop, crouch=pose.crouch + crouch, squash=pose.squash + squash)  # fmt: skip
            pose = self._walk(pose, t, scale / w)
            pose = self._idle(pose, t)
            pose = self._gaze(pose, t, x, y, scale)
            pose = self._pointing(pose, t, x, y, scale)
            pose = self._talking(pose, t)
            pose = pose.but(lid=pose.lid * self._lid(t, blinks))
            shown = self._shown_at(t)
            raw.append((pose, x, y, shown))
        return [
            Still(p, x, y, scale, shown) for (p, x, y, shown) in self._follow_through(raw, scale)
        ]

    @staticmethod
    def _fold(cues: list[tuple[float, float, float]], t: float, value: float, ease) -> float:
        for at, target, dur in sorted(cues):
            if at > t:
                break
            value += (target - value) * ease((t - at) / dur)
        return value

    def _base(self, t: float) -> Pose:
        pose = self.start
        for at, target, dur in sorted(self._poses, key=lambda c: c[0]):
            if at > t:
                break
            pose = pose.blend(target, smooth((t - at) / dur))
        return pose

    def _shown_at(self, t: float) -> bool:
        on = True
        for at, flag in sorted(self._shown):
            if at <= t + 1e-9:
                on = flag
        return on

    def _px(self, target: Point) -> np.ndarray:
        return np.array([target[0] * self.size[0], target[1] * self.size[1]])

    def _in_character(self, target: Point, x: float, y: float, scale: float) -> np.ndarray:
        px = self._px(target)
        return np.array([(px[0] - x) / scale, (y - px[1]) / scale])

    def _look_vector(self, pose: Pose, target, x, y, scale) -> np.ndarray:
        if target == "viewer":
            return np.zeros(2)
        f = rig.frame(pose)
        d = self._in_character(target, x, y, scale) - (f.eye_l + f.eye_r) / 2
        dist = float(np.hypot(*d))
        return d / dist * math.tanh(dist / 0.7) if dist > 1e-6 else np.zeros(2)

    def _gaze(self, pose: Pose, t: float, x: float, y: float, scale: float) -> Pose:
        vec, weight = np.zeros(2), 0.0
        for at, target, dur in sorted(self._looks, key=lambda c: c[0]):
            if at > t:
                break
            e = ease_out((t - at) / dur)
            if target is None:
                weight += (0.0 - weight) * e
            else:
                vec = vec + (self._look_vector(pose, target, x, y, scale) - vec) * e
                weight += (1.0 - weight) * e
        if weight < 1e-4:
            return pose
        return pose.but(
            look_x=pose.look_x + (vec[0] - pose.look_x) * weight,
            look_y=pose.look_y + (vec[1] - pose.look_y) * weight,
            face_x=float(np.clip(pose.face_x + 0.75 * weight * vec[0], -1, 1)),
            face_y=float(np.clip(pose.face_y + 0.60 * weight * vec[1], -1, 1)),
            tilt=pose.tilt - 0.035 * weight * vec[0],
        )

    def _pointing(self, pose: Pose, t: float, x: float, y: float, scale: float) -> Pose:
        for at, until, target, hand in self._points:
            weight = smooth((t - at) / POINT_S) * (1.0 - smooth((t - until) / POINT_S))
            if weight < 1e-4:
                continue
            to = self._in_character(target, x, y, scale)
            side = hand or ("l" if to[0] < rig.frame(pose).centre[0] else "r")
            aim = rig.reach(pose, side, to)
            rest = getattr(pose, f"{side}_finger")
            turn = (aim[f"{side}_finger"] - rest + math.pi) % (2 * math.pi) - math.pi
            aim[f"{side}_finger"] = rest + turn  # the short way round
            pose = pose.blend(pose.but(**aim), weight)
        return pose

    def _hopping(self, t: float) -> tuple[float, float, float]:
        hop = crouch = squash = 0.0
        for at, height in self._hops:
            a, b, c = _hop(t - at, height)
            hop, crouch, squash = hop + a, crouch + b, squash + c
        return hop, crouch, squash

    def _walk(self, pose: Pose, t: float, per_frame_width: float) -> Pose:
        """While moving: lean into it and bounce a little, a step every 0.22 s."""
        for at, target, dur in self._moves:
            u = (t - at) / dur
            if 0.0 < u < 1.0:
                earlier = [m for m in self._moves if m[0] < at]
                go = target - self._fold(earlier, at, self.home[0], smooth)
                swing = math.sin(math.pi * u)
                step = abs(math.sin(math.pi * (t - at) / 0.22))
                return pose.but(
                    lean=pose.lean - 0.09 * swing * math.copysign(1.0, go),
                    hop=pose.hop + 0.022 * swing * step,
                    squash=pose.squash + 0.02 * swing * (step - 0.5),
                )
        return pose

    def _idle(self, pose: Pose, t: float) -> Pose:
        k = self.life
        breath = math.sin(2 * math.pi * t / 3.6)
        return pose.but(
            squash=pose.squash + 0.010 * k * breath,
            lh_y=pose.lh_y + 0.005 * k * math.sin(2 * math.pi * t / 3.6 - 0.9),
            rh_y=pose.rh_y + 0.005 * k * math.sin(2 * math.pi * t / 3.6 - 1.3),
            lean=pose.lean + 0.004 * k * math.sin(2 * math.pi * t / 7.3),
            stem_bend=pose.stem_bend + 0.014 * k * math.sin(2 * math.pi * t / 5.1 + 1.0),
            flag=pose.flag + 0.030 * k * math.sin(2 * math.pi * t / 2.9 + 2.0),
        )

    def _talking(self, pose: Pose, t: float) -> Pose:
        for keys in self._talks:
            start, end = keys[0][0], keys[-1][0]
            weight = smooth((t - (start - 0.07)) / 0.08) * (1.0 - smooth((t - end) / 0.18))
            if weight < 1e-4:
                continue
            own = {f: getattr(pose, f) for f in MOUTH_FIELDS}
            shape = dict(own)
            for at, name in keys:
                at -= 0.035  # the mouth is ahead of the sound
                if at > t:
                    break
                goal = own if name == "rest" else poses.mouth(name)
                e = smooth((t - at) / 0.085)
                shape = {f: shape[f] + (goal[f] - shape[f]) * e for f in MOUTH_FIELDS}
            talk = pose.but(**shape)
            talk = talk.but(
                squash=talk.squash + 0.022 * talk.mouth_open,
                brow_l=talk.brow_l + 0.18,
                brow_r=talk.brow_r + 0.18,
            )
            pose = pose.blend(talk, weight)
        return pose

    def _auto_blinks(self) -> list[float]:
        r = rng(self.seed, "blinks")
        out, t, end = [], float(r.uniform(0.8, 2.5)), self.n_frames / self.fps
        while t < end:
            out.append(t)
            if r.random() < 0.15:
                out.append(t + 0.30)
            t += float(r.uniform(2.2, 5.5))
        # The eyes blink as they jump to something new.
        jumps = sorted(self._looks, key=lambda c: c[0])
        for (_, a, _), (at, b, _) in zip(jumps[:-1], jumps[1:], strict=True):
            if isinstance(a, tuple) and isinstance(b, tuple) and math.dist(a, b) > 0.30:
                out.append(at - 0.03)
        return out

    @staticmethod
    def _lid(t: float, blinks: list[float]) -> float:
        lid = 1.0
        for at in blinks:
            dt = t - at
            if -0.01 < dt < 0.25:
                if dt < 0.07:
                    v = 1.0 - smooth(dt / 0.07)
                elif dt < 0.105:
                    v = 0.0
                else:
                    v = smooth((dt - 0.105) / 0.11)
                lid = min(lid, v)
        return lid

    def _follow_through(self, raw, scale: float):
        """The stem and the flag as driven springs: they aim at the pose's own angles, and the
        head's accelerations (sideways for the stem, up and down for the flag) throw them."""
        n = len(raw)
        if n == 0:
            return []
        dt = 1.0 / self.fps
        base = np.array([rig.frame(p).stem_base + (x / scale, 0.0) for p, x, _, _ in raw])
        acc = np.zeros_like(base)
        if n > 2:
            acc[1:-1] = (base[2:] - 2 * base[1:-1] + base[:-2]) / dt**2
        acc = np.clip(acc, -40.0, 40.0)
        w_s, z_s = 2 * math.pi * 3.1, 0.26
        w_f, z_f = 2 * math.pi * 2.3, 0.20
        bend, bend_v = raw[0][0].stem_bend, 0.0
        flag, flag_v = raw[0][0].flag, 0.0
        sub = 8
        h = dt / sub
        out = []
        for i, (pose, x, y, shown) in enumerate(raw):
            if i > 0 and shown and not raw[i - 1][3]:  # a cut: start at rest
                bend, bend_v, flag, flag_v = pose.stem_bend, 0.0, pose.flag, 0.0
            for _ in range(sub):
                a = w_s**2 * (pose.stem_bend - bend) - 2 * z_s * w_s * bend_v + 7.0 * acc[i, 0]
                bend_v += a * h
                bend += bend_v * h
                a = w_f**2 * (pose.flag - flag) - 2 * z_f * w_f * flag_v - 5.0 * acc[i, 1] - 0.6 * bend_v * w_f  # fmt: skip
                flag_v += a * h
                flag += flag_v * h
            bend = float(np.clip(bend, pose.stem_bend - 0.7, pose.stem_bend + 0.7))
            flag = float(np.clip(flag, pose.flag - 1.0, pose.flag + 1.0))
            out.append((pose.but(stem_bend=bend, flag=flag), x, y, shown))
        return out


def _hop(dt: float, height: float) -> tuple[float, float, float]:
    """(hop, crouch, squash) a time `dt` after a hop's cue."""
    crouch_s, push_s, air_s, land_s = 0.13, 0.07, 0.36, 0.05
    if dt <= 0.0:
        return 0.0, 0.0, 0.0
    if dt < crouch_s:
        u = smooth(dt / crouch_s)
        return 0.0, 0.040 * u, -0.08 * u
    dt -= crouch_s
    if dt < push_s:
        u = smooth(dt / push_s)
        return 0.0, 0.040 * (1 - u), -0.08 + 0.17 * u
    dt -= push_s
    if dt < air_s:
        u = dt / air_s
        return 4 * height * u * (1 - u), 0.0, 0.09 - 0.05 * math.sin(math.pi * u)
    dt -= air_s
    if dt < land_s:
        u = smooth(dt / land_s)
        return 0.0, 0.035 * u, 0.09 - 0.20 * u
    dt -= land_s
    ring = math.exp(-dt / 0.10)
    return 0.0, 0.035 * ring, -0.11 * ring * math.cos(2 * math.pi * dt / 0.30)
