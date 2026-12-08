"""Build an episode: assets -> narrate -> timeline -> soundtrack + captions -> visuals -> mux.

Outputs in build/<slug>/ (build/<slug>_preview/ with preview=True):
  narration/<scene>.wav (+ .words.json)   per-scene speech, from the TTS cache
  timeline.json                           scene starts, lengths, words, beats, sounds (seconds)
  soundtrack.wav                          the mastered mix (48 kHz)
  <slug>.srt, chapters.txt                captions and YouTube chapters
  clips/<scene>.mp4                       per-scene picture (re-rendered only when its key moves)
  clips/<scene>.note.mp4                  the same with the character laid over it
  <slug>.mp4                              the episode
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import audio, subtitles, tutti, visuals
from .cache import ROOT, key_of, path_for
from .episode import Episode
from .tts import Speech, Word, get_tts
from .video import concat_and_mux, ffmpeg

STEPS = ("narrate", "visuals", "assemble")
SR = 48_000  # the soundtrack's rate


def log(msg: str) -> None:
    print(f"[ytgen] {msg}", flush=True)


# -- assets ----------------------------------------------------------------------------------
def fetch_assets(ep: Episode) -> dict[str, Path]:
    """Each asset of the episode: a Tutti probe's npz (cached), or a file next to the episode."""
    out = {}
    for name, spec in ep.assets.items():
        if "probe" in spec:
            log(f"asset {name}: probe {spec['probe']}")
            out[name] = tutti.run_probe(spec["probe"], spec.get("args", {}))
        elif "file" in spec:
            out[name] = (ep.path.parent / spec["file"]).resolve()
        else:
            raise ValueError(f"asset {name}: needs 'probe' or 'file'")
    return out


# -- narrate ---------------------------------------------------------------------------------
def _how(tts, say: str = "", seed: int | None = None) -> dict:
    """A passage's delivery, for a voice that takes one (others ignore it)."""
    if not getattr(tts, "directable", False):
        return {}
    return {k: v for k, v in (("say", say), ("seed", seed)) if v not in ("", None)}


def _speak(
    tts, text: str, voice: str, speed: float, phones: bool = False, say: str = "",
    seed: int | None = None,
) -> Speech:  # fmt: skip
    """One passage through the TTS cache. `phones`: an entry cached without phoneme timings
    won't do (the character's lines need them). `say`, `seed`: its delivery."""
    how = _how(tts, say, seed)
    key = key_of({"tts": tts.cache_key(voice, speed), "text": text, **how})
    cached = path_for("tts", key, ".wav")
    if cached.exists() and cached.with_suffix(".words.json").exists():
        speech = Speech.load(cached)
        if speech.phones or not phones:
            return speech
    log(f"speaking {voice}: {text[:60]!r} ({len(text)} chars)")
    speech = tts.synth(text, voice=voice, speed=speed, **how)
    speech.save(cached)
    return speech


def _join(parts: list[tuple[str, Speech]], gaps_s: list[float]) -> Speech:
    """A dialogue's lines end to end, with these silences between them, as one Speech with
    its `lines`."""
    sr = parts[0][1].sr
    audio, words, phones, lines, t = [], [], [], [], 0.0
    for i, (speaker, sp) in enumerate(parts):
        if sp.sr != sr:
            raise ValueError("a dialogue's voices must share a sample rate")
        if i:
            n = round(gaps_s[i - 1] * sr)
            audio.append(np.zeros(n, np.float32))
            t += n / sr
        mine = [(sym, round(a + t, 4), round(b + t, 4)) for sym, a, b in sp.phones]
        lines.append({"speaker": speaker, "start_s": t, "end_s": t + sp.duration_s,
                      "words": [len(words), len(words) + len(sp.words)], "phones": mine})  # fmt: skip
        words += [Word(w.text, w.start_s + t, w.end_s + t, w.space_after) for w in sp.words]
        phones += mine
        audio.append(sp.audio)
        t += sp.duration_s
    return Speech(np.concatenate(audio), sr, words, phones, lines)


def narrate(ep: Episode, tts=None) -> dict[str, Speech]:
    """Synthesize each scene's narration, or its dialogue line by line, through the cache."""
    from .character.script import VOICE as NOTE_VOICE

    out: dict[str, Speech] = {}
    note_voice = ep.character.get("voice", NOTE_VOICE)
    note_speed = float(ep.character.get("speed", ep.speed))
    if any(s.narration or s.script for s in ep.scenes):
        tts = tts or get_tts(ep.tts, seed=ep.seed)
    if hasattr(tts, "warm"):  # every passage in one go (a model in another process loads once)
        todo = []
        for scene in ep.scenes:
            if scene.narration:
                todo.append({"text": scene.narration, "voice": ep.voice, **_how(tts, scene.say, scene.seed)})  # fmt: skip
            for line in scene.script:
                voice = note_voice if line.speaker == "note" else ep.voice
                todo.append({"text": line.text, "voice": voice, **_how(tts, line.say, line.seed)})
        tts.warm(todo, log=log)
    for scene in ep.scenes:
        if not scene.narration and not scene.script:
            continue
        if scene.script:
            parts = []
            for line in scene.script:
                if line.speaker == "note":
                    sp = _speak(tts, line.text, note_voice, note_speed, phones=True,
                                say=line.say, seed=line.seed)  # fmt: skip
                else:
                    sp = _speak(tts, line.text, ep.voice, ep.speed, say=line.say, seed=line.seed)
                parts.append((line.speaker, sp))
            gaps = [scene.line_gap_s if ln.pause_s is None else ln.pause_s for ln in scene.script[1:]]  # fmt: skip
            speech = _join(parts, gaps)
        else:
            speech = _speak(tts, scene.narration, ep.voice, ep.speed, say=scene.say, seed=scene.seed)  # fmt: skip
        speech.save(ep.build_dir / "narration" / f"{scene.id}.wav")
        out[scene.id] = speech
    return out


# -- timeline --------------------------------------------------------------------------------
def timeline(ep: Episode, speech: dict[str, Speech]) -> list[dict]:
    """Each scene's start and whole-frame length; its words, beats and sound in scene time."""
    rows, t = [], 0.0
    for scene in ep.scenes:
        sp = speech.get(scene.id)
        lead, tail = scene.pad_s
        spoken = sp.duration_s if sp else 0.0
        sound_at = sound_len = None
        end = lead + spoken
        if scene.sound:
            sound_at = end + float(scene.sound.get("gap_s", 0.4))
            sound_len = float(scene.sound["to_s"]) - float(scene.sound.get("from_s", 0.0))
            end = sound_at + sound_len
        n_frames = math.ceil(max(end + tail, scene.min_s, 1 / ep.fps) * ep.fps)
        words = [
            Word(w.text, w.start_s + lead, w.end_s + lead, w.space_after)
            for w in (sp.words if sp else [])
        ]
        beats = {
            name: subtitles.find_phrase(words, phrase)[0] for name, phrase in scene.beats.items()
        }
        if sound_at is not None:
            beats["sound"] = sound_at
        rows.append(
            {
                "id": scene.id,
                "start_s": t,
                "n_frames": n_frames,
                "duration_s": n_frames / ep.fps,
                "speech_at_s": lead,
                "speech_end_s": lead + spoken,
                "sound_at_s": sound_at,
                "sound_s": sound_len,
                "chapter": scene.chapter,
                "words": [asdict(w) for w in words],
                "beats": beats,
            }
        )
        if sp and sp.lines:  # a dialogue: who speaks when (scene time)
            rows[-1]["lines"] = [
                {"speaker": ln["speaker"], "start_s": ln["start_s"] + lead, "end_s": ln["end_s"] + lead}
                for ln in sp.lines
            ]  # fmt: skip
        t += n_frames / ep.fps
    return rows


# -- soundtrack + captions -------------------------------------------------------------------
def soundtrack(
    ep: Episode, speech: dict[str, Speech], rows: list[dict], assets: dict[str, Path]
) -> Path:
    """Narration and sound inserts at 48 kHz, each matched at -20 LUFS (each speaker's whole
    part as one, each insert alone), then mastered to -14 LUFS under a limiter."""
    total = round(sum(r["duration_s"] for r in rows) * SR)
    voices: dict[str, np.ndarray] = {"narrator": np.zeros(total, np.float32)}
    sounds = np.zeros(total, np.float32)
    for scene, r in zip(ep.scenes, rows, strict=True):
        sp = speech.get(r["id"])
        if sp is not None:
            seg = audio.resample(sp.audio, sp.sr, SR)
            a = round((r["start_s"] + r["speech_at_s"]) * SR)
            seg = seg[: max(0, total - a)]
            if sp.lines:
                for ln in sp.lines:
                    i, j = round(ln["start_s"] * SR), min(len(seg), round(ln["end_s"] * SR))
                    part = voices.setdefault(ln["speaker"], np.zeros(total, np.float32))
                    part[a + i : a + j] += seg[i:j]
            else:
                voices["narrator"][a : a + len(seg)] += seg
        if scene.sound:
            seg = audio.load_insert(assets[scene.sound["asset"]], scene.sound, SR)
            seg = audio.normalize(seg, SR, audio.COMPARE_LUFS)
            a = round((r["start_s"] + r["sound_at_s"]) * SR)
            seg = seg[: max(0, total - a)]
            sounds[a : a + len(seg)] += seg
    mix = sounds
    for part in voices.values():
        if np.any(part):
            mix = mix + audio.normalize(part, SR, audio.COMPARE_LUFS)
    # Master: gain to -14 LUFS, then a limiter holds the peaks under the ceiling (0.5 dB margin
    # for inter-sample peaks). The limiter's auto-level is off, so what it takes off the peaks
    # it takes off the loudness too (1.3 dB on a lively voice): drive it again by the
    # shortfall, a few times at most.
    mix *= audio.gain_to(mix, SR, audio.MASTER_LUFS)
    raw = ep.build_dir / "soundtrack_raw.wav"
    out = ep.build_dir / "soundtrack.wav"
    limit = 10 ** ((audio.PEAK_CEILING_DB - 0.5) / 20)
    drive_db = 0.0
    for _ in range(4):
        sf.write(raw, mix * 10 ** (drive_db / 20), SR, subtype="FLOAT")
        subprocess.run(
            [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-af",
             f"alimiter=limit={limit:.4f}:attack=5:release=60:level=0", "-c:a", "pcm_f32le",
             str(out)],
            check=True,
        )  # fmt: skip
        final, fsr = sf.read(out, dtype="float32")
        over = audio.peak_db(final) - audio.PEAK_CEILING_DB
        if over > 0:  # the limiter holds sample peaks; trim what still passes between samples
            final *= 10 ** (-(over + 0.05) / 20)
            sf.write(out, final, fsr, subtype="FLOAT")
        short_db = audio.MASTER_LUFS - audio.lufs(final, fsr)
        if abs(short_db) < 0.2:
            break
        drive_db += short_db
    raw.unlink()
    log(f"soundtrack: {audio.lufs(final, fsr):.1f} LUFS, peak {audio.peak_db(final):.1f} dB")
    return out


def captions(ep: Episode, rows: list[dict]) -> Path:
    words = [
        Word(w["text"], w["start_s"] + r["start_s"], w["end_s"] + r["start_s"], w["space_after"])
        for r in rows
        for w in r["words"]
    ]
    out = ep.build_dir / f"{ep.slug}.srt"
    out.write_text(subtitles.to_srt(subtitles.cues(words)), encoding="utf-8", newline="\n")
    return out


def chapters(ep: Episode, rows: list[dict]) -> Path | None:
    marks = [(r["start_s"], r["chapter"]) for r in rows if r["chapter"]]
    if not marks:
        return None
    if marks[0][0] > 0:  # YouTube needs the first chapter at 0:00
        marks.insert(0, (0.0, ep.title))
    lines = [f"{int(t // 60)}:{int(t % 60):02d} {name}" for t, name in marks]
    out = ep.build_dir / "chapters.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out


# -- visuals ---------------------------------------------------------------------------------
RENDERER_FILES = {
    "manim": ["visuals/manim_scene.py"],
    "reed_phase": ["visuals/reed_data.py"],
    "reed_scope": ["visuals/reed_data.py"],
    "oboe_keys": ["visuals/oboe_keys.py", "character/draw.py"],
}
COMMON_FILES = ["video.py", "visuals/__init__.py", "visuals/theme.py"]


def _visuals_code_key(visual: dict) -> str:
    """The code a clip depends on: the shared parts, its renderer, and a Manim scene's module."""
    src = ROOT / "src" / "ytgen"
    kind = visual.get("kind", "blank")
    files = COMMON_FILES + RENDERER_FILES.get(kind, ["visuals/cards.py"])
    if kind == "manim":
        module = visual["scene"].split(":")[0]
        files.append(module.removeprefix("ytgen.").replace(".", "/") + ".py")
    h = hashlib.sha256()
    for f in files:
        h.update((src / f).read_bytes())
    return h.hexdigest()[:16]


def render_visuals(
    ep: Episode, rows: list[dict], assets: dict[str, Path], only: set[str] | None = None
) -> list[Path]:
    clips = []
    for scene, r in zip(ep.scenes, rows, strict=True):
        out = ep.build_dir / "clips" / f"{scene.id}.mp4"
        key = key_of(
            {"visual": scene.visual, "row": {k: v for k, v in r.items() if k != "start_s"},
             "size": ep.size, "fps": ep.fps, "code": _visuals_code_key(scene.visual),
             "assets": {k: str(v) for k, v in assets.items()}}
        )  # fmt: skip
        key_file = out.with_suffix(".key")
        fresh = out.exists() and key_file.exists() and key_file.read_text() == key
        if (only is not None and scene.id not in only) or fresh:
            clips.append(out)
            continue
        ctx = visuals.Ctx(
            size=ep.size,
            fps=ep.fps,
            n_frames=r["n_frames"],
            words=[Word(**w) for w in r["words"]],
            beats=r["beats"],
            work_dir=ep.build_dir / "work" / scene.id,
            assets=assets,
            row=r,
        )
        log(f"visual {scene.id}: {scene.visual.get('kind')} ({r['duration_s']:.2f} s)")
        visuals.render(scene.visual, ctx, out)
        key_file.write_text(key)
        clips.append(out)
    return clips


# -- the character ---------------------------------------------------------------------------
def render_character(
    ep: Episode, rows: list[dict], speech: dict[str, Speech], clips: list[Path],
    only: set[str] | None = None,
) -> list[Path]:  # fmt: skip
    """Lay the character over the clips of the scenes it is in. One performance runs through
    the episode; a scene's overlay is redone only when its poses or its picture change."""
    if not any(scene.has_note for scene in ep.scenes):
        return clips
    from .character import render as note_render
    from .character.script import perform

    stills = perform(ep, rows, speech)
    out, first = [], 0
    for scene, r, clip in zip(ep.scenes, rows, clips, strict=True):
        mine = stills[first : first + r["n_frames"]]
        first += r["n_frames"]
        if not scene.has_note:
            out.append(clip)
            continue
        over = clip.with_suffix(".note.mp4")
        out.append(over)
        base_key = clip.with_suffix(".key")
        if not clip.exists() or not base_key.exists():
            continue
        key = key_of({"base": base_key.read_text(), "note": note_render.stills_key(mine)})
        key_file = over.with_suffix(".key")
        fresh = over.exists() and key_file.exists() and key_file.read_text() == key
        if (only is not None and scene.id not in only and over.exists()) or fresh:
            continue
        log(f"character {scene.id}: {r['n_frames']} frames")
        note_render.over_clip(clip, mine, ep.size, ep.fps, over)
        key_file.write_text(key)
    return out


# -- all -------------------------------------------------------------------------------------
def build(
    ep: Episode, upto: str = "assemble", preview: bool = False, only: set[str] | None = None
) -> Path:
    """``preview``: half size, own build dir. ``only``: re-render just these scenes' clips."""
    if upto not in STEPS:
        raise ValueError(f"step {upto!r}: one of {STEPS}")
    if preview:
        ep.size = (ep.size[0] // 2, ep.size[1] // 2)
        ep.variant = "preview"
    ep.build_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ep.path, ep.build_dir / "episode.yaml")
    assets = fetch_assets(ep)
    speech = narrate(ep)
    rows = timeline(ep, speech)
    (ep.build_dir / "timeline.json").write_text(
        json.dumps(rows, indent=1), encoding="utf-8", newline="\n"
    )
    track = soundtrack(ep, speech, rows, assets)
    srt = captions(ep, rows)
    chapters(ep, rows)
    if upto == "narrate":
        return track
    clips = render_visuals(ep, rows, assets, only)
    clips = render_character(ep, rows, speech, clips, only)
    if upto == "visuals":
        return ep.build_dir / "clips"
    missing = [c for c in clips if not c.exists()]
    if missing:
        raise FileNotFoundError(f"clips not rendered yet: {[c.stem for c in missing]}")
    # The captions stay beside the movie (YouTube takes the .srt on its own, and the viewer
    # switches it on): embedded, they sat over the diagrams, and the mux stopped at the last
    # caption's end, cutting the episode's closing pause.
    out = concat_and_mux(clips, track, ep.build_dir / f"{ep.slug}.mp4")
    log(f"captions: {srt}")
    log(f"done: {out}")
    return out
