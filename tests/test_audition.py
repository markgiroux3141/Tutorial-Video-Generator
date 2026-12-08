"""The voice audition's layout and measures, and the Qwen bridge's jobs. No model runs here."""

from pathlib import Path

import numpy as np
import pytest

from ytgen import audio, audition, sampler
from ytgen.tts import qwen

ROOT = Path(__file__).resolve().parents[1]
SR = audition.SR


def tone(f0, f1, seconds, sr=SR):
    """A buzz (5 harmonics) gliding from f0 to f1."""
    t = np.arange(round(seconds * sr)) / sr
    phase = 2 * np.pi * np.cumsum(np.linspace(f0, f1, len(t))) / sr
    return (0.1 * sum(np.sin(k * phase) / k for k in range(1, 6))).astype(np.float32)


def test_trim_keeps_the_sound_and_its_margin():
    x = np.concatenate(
        [np.zeros(SR // 2, np.float32), tone(200, 200, 0.5), np.zeros(SR, np.float32)]
    )
    y = audition.trim(x, SR, keep_s=0.03)
    assert abs(len(y) / SR - 0.56) < 0.005
    assert audition.edges(x) == pytest.approx((0.5, 1.0), abs=0.005)


def test_end_pitch_tells_a_rise_from_a_fall():
    rise = audition.end_pitch(tone(180, 260, 0.8), SR)
    fall = audition.end_pitch(tone(260, 180, 0.8), SR)
    assert rise > 2.0 and fall < -2.0
    assert audition.end_pitch(np.zeros(SR, np.float32), SR) is None


def test_assemble_places_lines_and_matches_loudness():
    parts = [("narrator", tone(120, 120, 1.0)), ("note", 0.2 * tone(300, 300, 0.8)),
             ("narrator", tone(120, 110, 1.2))]  # fmt: skip
    mix, spans = audition.assemble(parts, [0.5, 0.25])
    assert np.allclose(spans, [(0.0, 1.0), (1.5, 2.3), (2.55, 3.75)], atol=1e-4)
    assert len(mix) == round(3.75 * SR)
    assert audio.lufs(mix, SR) == pytest.approx(-20.0, abs=0.1)
    # the quiet speaker was brought up to the other's level
    a, b = mix[:SR], mix[round(1.5 * SR) : round(2.3 * SR)]
    assert abs(audio.lufs(a, SR) - audio.lufs(b, SR)) < 3.0


def test_demo_spec_gives_consistent_jobs():
    spec = audition.load_spec(ROOT / "episodes" / "note_demo")
    assert [who for who, _ in spec["lines"]] == ["narrator", "note", "narrator", "note", "narrator"]
    assert all("{" not in text for _, text in spec["lines"])  # the note's cues are not spoken
    for name, take in spec["takes"].items():
        if take["engine"] != "qwen":
            continue
        refs, items = audition.qwen_items(spec, take)
        for it in [*refs, *items]:
            qwen.check(it)
        assert len(items) == 5, name
    # a clone is keyed on the voice it clones; a re-roll is another clip
    refs, clones = audition.qwen_items(spec, spec["takes"]["designed_cloned"])
    assert {Path(c["ref"]) for c in clones} == {qwen.cached(r) for r in refs}
    one = audition.qwen_items(spec, spec["takes"]["preset_directed"])[1]
    two = audition.qwen_items(spec, spec["takes"]["preset_directed_again"])[1]
    assert not {qwen.job_key(i) for i in one} & {qwen.job_key(i) for i in two}


def test_qwen_job_key_ignores_bookkeeping_and_checks_jobs():
    job = {"id": "a", "kind": "custom", "text": "The tube?", "speaker": "Aiden", "seed": 3}
    assert qwen.job_key(job) == qwen.job_key({**job, "id": "b", "out": "x.wav"})
    assert qwen.job_key(job) != qwen.job_key({**job, "instruct": "A slow, dawning guess."})
    assert qwen.job_key(job) != qwen.job_key({**job, "seed": 4})
    with pytest.raises(ValueError):
        qwen.check({**job, "speaker": "Nobody"})
    with pytest.raises(ValueError):
        qwen.check({"id": "c", "kind": "design", "text": "Hello."})


def test_sampler_spec_gives_valid_jobs():
    spec = sampler.load(ROOT / "episodes" / "note_demo" / "intonation.yaml")
    samples = [s for g in spec["groups"] for s in g["samples"]]
    assert len({s["id"] for s in samples}) == len(samples)
    kinds = set()
    for s in samples:
        job = sampler.job(spec, s)
        if job is None:
            assert s["voice"].startswith("kokoro ")
            continue
        qwen.check(job)
        kinds.add(job["kind"])
        if job["kind"] == "design":  # a described voice: the description leads the direction
            assert job["instruct"].startswith(s["voice"][:20])
    assert kinds == {"custom", "design"}


def test_delivery_is_read_beside_a_line_or_in_a_cue(tmp_path):
    from ytgen.episode import load

    (tmp_path / "episode.yaml").write_text(
        """
title: t
tts: qwen
scenes:
  - id: talk
    script:
      - narrator: "So where {look: viewer} does it come from?"
        say: A patient teacher.
      - note: "{pause: 0.5, say: 'A guess.', pose: peer} The reed?"
        seed: 3
""",
        encoding="utf-8",
    )
    one, two = load(tmp_path).scenes[0].script
    assert (one.say, one.seed, one.pause_s) == ("A patient teacher.", None, None)
    assert one.cues == [(7, {"look": "viewer"})]  # the delivery is not a cue of the note's
    assert (two.say, two.seed, two.pause_s) == ("A guess.", 3, 0.5)
    assert two.cues == [(0, {"pose": "peer"})] and two.text == "The reed?"


def test_qwen_episode_speaks_the_demo_and_reuses_the_audition():
    from ytgen.episode import load
    from ytgen.tts import get_tts

    demo = load(ROOT / "episodes" / "note_demo").scenes[0]
    ep = load(ROOT / "episodes" / "note_demo_qwen")
    lines = ep.scenes[0].script
    assert [ln.text for ln in lines] == [ln.text for ln in demo.script]
    assert all(ln.say for ln in lines) and [ln.pause_s for ln in lines][1:] == [
        0.55,
        0.3,
        0.7,
        0.25,
    ]
    # the episode's jobs are the audition's directed take's: a clip heard there is the clip used
    spec = audition.load_spec(ROOT / "episodes" / "note_demo")
    heard = audition.qwen_items(spec, spec["takes"]["preset_directed"])[1]
    tts = get_tts(ep.tts, seed=ep.seed)
    for ln, item in zip(lines, heard, strict=True):
        voice = ep.character["voice"] if ln.speaker == "note" else ep.voice
        assert qwen.job_key(tts.job(ln.text, voice, ln.say, ln.seed)) == qwen.job_key(item)


def test_letters_and_bounds():
    assert [qwen.letters(w) for w in ("reed\u2019s", "seventy-five", "Right?", "...")] == [
        "REED'S", "SEVENTYFIVE", "RIGHT", ""]  # fmt: skip
    x = np.concatenate([np.zeros(SR // 2, np.float32), tone(200, 200, 0.5), np.zeros(SR, np.float32)])  # fmt: skip
    a, b = audio.bounds(x, SR, keep_s=0.0)
    assert abs(a / SR - 0.5) < 0.005 and abs(b / SR - 1.0) < 0.005
    y = audio.cut(x, SR, a, b)
    assert len(y) == b - a and y[0] == 0.0


def test_screen_flags_a_clip_that_says_more_than_its_text():
    said = ["THE", "TUBE", "LETS", "WATCH"]
    good = [(0.0, 0.2, 0.99), (0.25, 0.6, 0.98), (1.1, 1.4, 0.97), (1.45, 1.8, 0.99)]
    assert qwen.screen(said, good, 1.8) == []
    laugh = [(0.0, 0.2, 0.99), (0.25, 0.6, 0.98), (5.9, 6.2, 0.97), (6.25, 6.6, 0.99)]
    why = qwen.screen(said, laugh, 6.6)
    assert len(why) == 2 and "LETS" in why[0] and "slow" in why[1]
    unsure = [(0.0, 0.2, 0.2), (0.25, 0.6, 0.3), (0.7, 1.0, 0.97), (1.05, 1.4, 0.99)]
    assert "unsure of 2 of 4" in qwen.screen(said, unsure, 1.4)[0]
