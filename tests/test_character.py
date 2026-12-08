"""The character: the rig, its acting, lip sync, and the cues of an episode (no model needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

from ytgen.build import _join, timeline
from ytgen.character import lipsync, poses, render, rig, script
from ytgen.character.motion import Performance
from ytgen.episode import Episode, Line, Scene, split_cues
from ytgen.tts.base import Speech, Word
from ytgen.tts.kokoro_tts import _phones

SIZE, FPS = (960, 540), 30


def test_every_pose_and_mouth_builds_finite_shapes():
    for name in poses.POSES:
        shapes = rig.build(poses.pose(name))
        assert len(shapes) > 20
        assert all(np.isfinite(s.path.points()).all() for s in shapes)
    for name in poses.MOUTHS:
        rig.build(poses.NEUTRAL.but(**poses.mouth(name)))
    assert set(poses.LIPSYNC_SHAPES) <= set(poses.MOUTHS)


def test_blend_is_linear_between_poses():
    a, b = poses.pose("neutral"), poses.pose("aha")
    assert a.blend(b, 0.0) == a and a.blend(b, 1.0) == b
    mid = a.blend(b, 0.5)
    assert mid.flag == pytest.approx((a.flag + b.flag) / 2)
    assert mid.mouth_open == pytest.approx(b.mouth_open / 2)


def test_stands_on_the_ground_one_unit_tall():
    pts = np.vstack([s.path.points() for s in rig.build(poses.NEUTRAL)])
    assert pts[:, 1].min() == pytest.approx(0.0, abs=0.01)
    assert rig.frame(poses.NEUTRAL).stem_tip[1] + rig.STEM_W / 2 == pytest.approx(1.0, abs=0.005)


def test_reach_points_the_finger_along_the_line():
    aim = rig.reach(poses.NEUTRAL, "l", np.array([-3.0, 0.4]))
    assert aim["l_point"] == 1.0
    f = rig.frame(poses.NEUTRAL)
    hand = f.centre + (aim["lh_x"], aim["lh_y"])
    assert np.hypot(*(hand - f.shoulder_l)) == pytest.approx(sum(rig.ARM) * 0.97)
    assert abs(abs(aim["l_finger"]) - np.pi) < 0.1  # to the left


# -- lip sync ------------------------------------------------------------------------------------
def test_split_gives_marks_time_to_their_neighbours():
    phones = lipsync.split("ɹˈiːd", 1.0, [0.05, 0.02, 0.10, 0.04, 0.06])
    assert [p[0] for p in phones] == ["ɹ", "i", "d"]
    assert phones[1][1:] == (1.05, pytest.approx(1.21))  # the stress before, the length after
    assert phones[2][1:] == (pytest.approx(1.21), pytest.approx(1.27))


def test_keys_follow_the_phonemes_and_rest_in_pauses():
    phones = [("m", 0.0, 0.1), ("I", 0.1, 0.3), ("?", 0.3, 0.4), ("k", 0.7, 0.8), ("u", 0.8, 0.9)]
    keys = lipsync.keys(phones)
    assert [k[1] for k in keys] == ["closed", "open", "wide", "rest", "small", "rest"]
    assert keys[1][0] == pytest.approx(0.1) and keys[2][0] == pytest.approx(0.2)
    assert keys[3][0] == pytest.approx(0.33)  # after the diphthong, not after the "?"


def test_phones_walk_matches_kokoros_durations():
    toks = [
        SimpleNamespace(phonemes="ðə", whitespace=" ", start_ts=0.0),
        SimpleNamespace(phonemes="", whitespace="", start_ts=None),
        SimpleNamespace(phonemes="tjˈuːb", whitespace="", start_ts=0.25),
    ]
    pred = [4, 2, 4, 2, 3, 2, 1, 6, 2, 4, 9]  # <bos>, ð ə, the space, t j ˈ u ː b, <eos>
    phones = _phones(toks, pred, offset_s=10.0)
    assert [p[0] for p in phones] == ["ð", "ə", "t", "j", "u", "b"]
    assert phones[0][1:] == (10.0, 10.05)
    assert phones[4][1:] == (pytest.approx(10.375), pytest.approx(10.60))


# -- acting --------------------------------------------------------------------------------------
def act(seed=0, seconds=6.0) -> Performance:
    return Performance(round(seconds * FPS), FPS, SIZE, seed=seed)


def test_same_seed_same_frames_other_seed_other_blinks():
    a, b, c = act(0).stills(), act(0).stills(), act(1).stills()
    assert [s.key() for s in a] == [s.key() for s in b]
    assert [s.pose.lid for s in a] != [s.pose.lid for s in c]
    assert min(s.pose.lid for s in a) < 0.05  # it blinks


def test_looks_points_hops_and_talks():
    p = act()
    p.look(1.0, (0.1, 0.1))  # up and to the left of its corner
    p.point(1.0, (0.1, 0.1), until=2.0)
    p.hop(3.0)
    p.say(4.0, [("ɑ", 0.0, 0.3), ("m", 0.3, 0.5)])
    frames = p.stills()
    at = lambda t: frames[round(t * FPS)].pose  # noqa: E731
    assert at(1.8).look_x < -0.5 and at(1.8).look_y > 0.3
    assert at(1.8).l_point > 0.95 and at(0.5).l_point == 0.0 and at(2.9).l_point < 0.01
    assert at(3.38).hop > 0.1 and at(2.9).hop == 0.0 and at(4.0).hop == 0.0
    assert at(4.2).mouth_open > 0.5 and at(4.45).mouth_open < 0.15 and at(0.5).mouth_open == 0.0
    assert max(abs(s.pose.stem_bend) for s in frames) < 0.8  # the springs stay bounded


def test_overlay_box_holds_the_character_inside_the_frame():
    p = act(seconds=2.0)
    p.hop(0.5)
    stills = p.stills()
    x, y, w, h = render.crop_box(stills, SIZE)
    assert x % 2 == y % 2 == w % 2 == h % 2 == 0
    assert 0 <= x and x + w <= SIZE[0] and 0 <= y and y + h <= SIZE[1]
    assert h >= 0.30 * SIZE[1]
    assert render.stills_key(stills) == render.stills_key(stills)


# -- the episode's cues --------------------------------------------------------------------------
def test_split_cues_counts_spoken_letters():
    text, cues = split_cues("{pose: peer, with: {lean: -0.1}} The reed? It {hop: true} vibrates.")
    assert text == "The reed? It vibrates."
    assert cues == [(0, {"pose": "peer", "with": {"lean": -0.1}}), (9, {"hop": True})]


def test_cue_time_survives_the_voices_own_tokens():
    words = [Word("The", 0.0, 0.1), Word("reed", 0.1, 0.4), Word("?", 0.4, 0.5),
             Word("It", 0.6, 0.7), Word("'s", 0.7, 0.8), Word("here", 0.8, 1.0)]  # fmt: skip
    assert script.cue_time(words, 0) == 0.0
    assert script.cue_time(words, 7) == 0.6  # after "Thereed"
    assert script.cue_time(words, 11) == 0.8  # after "It's", though the voice split it
    assert script.cue_time(words, 99) == 1.0


def speech_of(text: str, t: float = 0.3) -> Speech:
    words = [Word(w, i * t, (i + 1) * t) for i, w in enumerate(text.split())]
    phones = [("ɑ", i * t, (i + 1) * t) for i in range(len(words))]
    return Speech(np.zeros(round(len(words) * t * 24_000), np.float32), 24_000, words, phones)


def test_join_offsets_the_lines():
    sp = _join([("narrator", speech_of("one two")), ("note", speech_of("three"))], [0.5])
    assert sp.duration_s == pytest.approx(0.6 + 0.5 + 0.3)
    assert [ln["speaker"] for ln in sp.lines] == ["narrator", "note"]
    assert sp.lines[1]["start_s"] == pytest.approx(1.1) and sp.lines[1]["words"] == [2, 3]
    assert sp.words[2].start_s == pytest.approx(1.1)
    assert sp.lines[1]["phones"][0][1] == pytest.approx(1.1)


def test_perform_follows_the_script(tmp_path):
    lines = [Line("narrator", "one two three", [(3, {"look": "spot", "pose": "curious"})]),
             Line("note", "four five", [(0, {"hop": True})])]  # fmt: skip
    ep = Episode(
        path=tmp_path / "episode.yaml",
        title="t",
        fps=FPS,
        size=SIZE,
        scenes=[
            Scene("card", "", min_s=1.0),
            Scene("talk", script=lines, note=[{"at": "end", "shift": -0.5, "pose": "happy"}],
                  anchors={"spot": (0.1, 0.1)}, pad_s=(0.5, 1.5), line_gap_s=0.4),
        ],
    )  # fmt: skip
    speech = {"talk": _join([("narrator", speech_of("one two three")),
                             ("note", speech_of("four five"))], [0.4])}  # fmt: skip
    rows = timeline(ep, speech)
    assert [ln["speaker"] for ln in rows[1]["lines"]] == ["narrator", "note"]
    assert "lines" not in rows[0]
    stills = script.perform(ep, rows, speech)
    assert len(stills) == sum(r["n_frames"] for r in rows)
    first = rows[0]["n_frames"]
    assert not any(s.visible for s in stills[:first]) and all(s.visible for s in stills[first:])
    t0 = rows[1]["start_s"] + 0.5  # the scene's speech starts here

    def at(t: float):
        return stills[round((t0 + t) * FPS)].pose

    assert at(0.2).look_x == 0.0  # before "two": not looking yet
    assert at(0.9).look_x < -0.5 and at(0.9).brow_r > 0.8  # curious, looking at the spot
    line2 = 0.9 + 0.4
    assert max(at(line2 + t).hop for t in (0.3, 0.38, 0.45)) > 0.1  # the hop on "four"
    assert at(line2 + 0.15).mouth_open > 0.4 and at(0.45).mouth_open == 0.0  # only its own line
    assert stills[-1].pose.squint > 0.4  # happy at the end


def test_unknown_cues_and_anchors_are_errors(tmp_path):
    def run(cue):
        ep = Episode(path=tmp_path / "e.yaml", title="t", fps=FPS, size=SIZE,
                     scenes=[Scene("a", "", min_s=1.0, note=[cue])])  # fmt: skip
        script.perform(ep, timeline(ep, {}), {})

    with pytest.raises(ValueError, match="unknown cue"):
        run({"at": "start", "poze": "happy"})
    with pytest.raises(KeyError, match="no anchor"):
        run({"at": "start", "look": "nowhere"})
    with pytest.raises(KeyError, match="no such beat"):
        run({"at": "never", "pose": "happy"})


@pytest.mark.tts
def test_kokoro_gives_phonemes_inside_their_words():
    from ytgen.tts import get_tts

    sp = get_tts(seed=0).synth("The tube? It vibrates.", "bf_emma")
    sounds = [p for p in sp.phones if p[0].isalpha()]
    assert len(sounds) >= 12 and all(a < b for _, a, b in sounds)
    tube = next(w for w in sp.words if w.text == "tube")
    inside = [p for p in sounds if tube.start_s - 1e-3 <= p[1] and p[2] <= tube.end_s + 1e-3]
    assert [p[0] for p in inside][0] == "t" and [p[0] for p in inside][-1] == "b"
    assert sounds[-1][2] <= sp.duration_s
