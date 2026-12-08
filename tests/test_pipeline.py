"""Pipeline checks that need no model: captions, anchors, the timeline, loudness."""

import numpy as np
import pytest

from ytgen import audio, subtitles
from ytgen.build import timeline
from ytgen.episode import Episode, Scene, clean_narration
from ytgen.tts.base import Speech, Word


def words_of(text: str, dt: float = 0.3) -> list[Word]:
    """Fake timings: each token `dt` long; punctuation split off like Kokoro's tokens."""
    out, t = [], 0.0
    for raw in text.split():
        core, punct = (raw[:-1], raw[-1]) if raw[-1] in ".,!?" else (raw, "")
        out.append(Word(core, t, t + dt, "" if punct else " "))
        t += dt
        if punct:
            out.append(Word(punct, t, t + 0.05, " "))
            t += 0.05
    return out


def test_cues_break_at_sentences_and_fit_lines():
    ws = words_of(
        "A reed is a valve. When the pressure in the player's mouth rises, it pushes "
        "the reed shut, and the tube answers with a note that it can hold."
    )
    cues = subtitles.cues(ws, max_chars=42, max_lines=2, max_s=30)
    assert cues[0][2] == "A reed is a valve."
    for _, _, text in cues:
        assert all(len(line) <= 42 for line in text.split("\n"))
        assert len(text.split("\n")) <= 2
    joined = " ".join(t.replace("\n", " ") for _, _, t in cues)
    assert "the player's mouth rises, it pushes" in joined
    starts = [a for a, _, _ in cues]
    assert starts == sorted(starts)


def test_srt_format():
    srt = subtitles.to_srt([(0.0, 1.5, "Hello."), (61.25, 3723.004, "Bye.")])
    assert "1\n00:00:00,000 --> 00:00:01,500\nHello.\n" in srt
    assert "2\n00:01:01,250 --> 01:02:03,004\nBye.\n" in srt


def test_find_phrase_ignores_case_and_punctuation():
    ws = words_of("The reed shuts. Then the Reed opens, and the reed shuts again.")
    a, b = subtitles.find_phrase(ws, "reed shuts", occurrence=2)
    assert ws[[w.text for w in ws].index("again") - 2].start_s == a
    assert b > a
    with pytest.raises(KeyError):
        subtitles.find_phrase(ws, "the bell")


def test_clean_narration_joins_lines_keeps_paragraphs():
    assert clean_narration("one\ntwo  three\n\n\nfour\n") == "one two three\n\nfour"


def test_timeline_whole_frames_and_beats(tmp_path):
    sr, fps = 24_000, 30
    sp = Speech(np.zeros(int(1.234 * sr), np.float32), sr, words_of("the tube answers now"))
    ep = Episode(
        path=tmp_path / "episode.yaml",
        title="t",
        fps=fps,
        scenes=[
            Scene("a", "the tube answers now", pad_s=(0.5, 0.5), beats={"tube": "tube answers"}),
            Scene("b", "", min_s=2.0),
        ],
    )
    rows = timeline(ep, {"a": sp})
    for r in rows:
        assert r["duration_s"] * fps == pytest.approx(r["n_frames"])
    assert rows[0]["n_frames"] == int(np.ceil((0.5 + 1.234 + 0.5) * fps))
    assert rows[1]["start_s"] == pytest.approx(rows[0]["duration_s"])
    assert rows[1]["n_frames"] == 60
    assert rows[0]["beats"]["tube"] == pytest.approx(0.5 + 0.3)  # pad + one word


def test_timeline_sound_after_narration(tmp_path):
    sr, fps = 24_000, 30
    sp = Speech(np.zeros(int(2.0 * sr), np.float32), sr, words_of("one two"))
    snd = {"asset": "n", "from_s": 0.25, "to_s": 1.75, "gap_s": 0.5}
    ep = Episode(path=tmp_path / "episode.yaml", title="t", fps=fps,
                 scenes=[Scene("a", "one two", pad_s=(0.3, 0.7), sound=snd)])  # fmt: skip
    (row,) = timeline(ep, {"a": sp})
    assert row["sound_at_s"] == pytest.approx(0.3 + 2.0 + 0.5)
    assert row["beats"]["sound"] == pytest.approx(row["sound_at_s"])
    assert row["n_frames"] == int(np.ceil((2.8 + 1.5 + 0.7) * fps))


def test_load_insert_cuts_resamples_and_fades(tmp_path):
    fs = 96_000
    x = np.ones(fs, np.float32)
    path = tmp_path / "probe.npz"
    np.savez(path, fs=fs, radiated_pa=x)
    y = audio.load_insert(path, {"from_s": 0.25, "to_s": 0.75, "fade_s": 0.01}, 48_000)
    assert len(y) == 24_000
    assert y[0] == pytest.approx(0.0, abs=1e-3) and y[-1] == pytest.approx(0.0, abs=1e-3)
    assert np.allclose(y[2000:-2000], 1.0, atol=1e-3)


def test_loudness_gain_hits_target():
    sr = 48_000
    t = np.arange(sr * 3) / sr
    x = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = audio.normalize(x, sr, audio.COMPARE_LUFS)
    assert audio.lufs(y, sr) == pytest.approx(audio.COMPARE_LUFS, abs=0.05)


@pytest.mark.tts
def test_kokoro_is_reproducible_and_timed():
    from ytgen.tts import get_tts

    tts = get_tts(seed=0)
    a = tts.synth("The tube answers.", "af_heart")
    b = tts.synth("The tube answers.", "af_heart")
    assert np.array_equal(a.audio, b.audio)
    spoken = [w for w in a.words if w.text.isalpha()]
    assert [w.text for w in spoken] == ["The", "tube", "answers"]
    assert all(0 <= w.start_s < w.end_s <= a.duration_s for w in spoken)
