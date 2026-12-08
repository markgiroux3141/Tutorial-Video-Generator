"""The bridge to Qwen3-TTS (Alibaba, Apache-2.0), which lives in an environment of its own.

Qwen3-TTS takes a line of text plus a plain-language instruction on how to say it ("a slow,
dawning guess, the pitch rising at the end"): the control Kokoro lacks. Its package pins a
transformers version the generator's stack can't share, so, as with Tutti's probes, ytgen runs
`engines/qwen/worker.py` with that folder's own python and reads the wavs it writes.

    uv sync --project engines/qwen        # once: engines/qwen/.venv

A clip is cached on everything that decides it (the job, the worker's source, the lock file,
the device). The worker seeds torch per clip; whether the same seed gives the same samples on
this GPU is checked on the first run, not assumed.

It runs on the GPU (about 4 GB of weights in bfloat16 for a 1.7B model): ask before a run when
other sessions are busy (CLAUDE.md, "Compute").
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from ..cache import ROOT, key_of, path_for

ENGINE = ROOT / "engines" / "qwen"
KINDS = ("custom", "design", "clone")
SPEAKERS = ("Aiden", "Ryan", "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ono_Anna", "Sohee")
DEVICE = "cuda:0"


def python() -> Path:
    exe = ENGINE / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not exe.exists():
        raise FileNotFoundError(f"{exe} not found: run `uv sync --project engines/qwen`")
    return exe


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def job_key(item: dict, device: str = DEVICE) -> str:
    """A hash of everything that decides the clip. `id` and `out` are bookkeeping."""
    job = {k: v for k, v in item.items() if k not in ("id", "out")}
    if "ref" in job:
        # The reference clip's content, not its path. A clip of this cache is named by its own
        # key, which stands for its content before it is made (a designed voice, then its clone).
        ref = Path(job["ref"])
        mine = ref.parent == path_for("qwen", "x", ".wav").parent
        job["ref"] = ref.stem if mine else _sha(ref)
    lock = ENGINE / "uv.lock"
    return key_of(
        {
            "job": job,
            "worker": _sha(ENGINE / "worker.py"),
            "lock": _sha(lock) if lock.exists() else "",
            "device": device,
        }
    )


def check(item: dict) -> None:
    if item.get("kind") not in KINDS:
        raise ValueError(f"qwen job {item.get('id')!r}: kind must be one of {KINDS}")
    need = {"custom": ("speaker",), "design": ("instruct",), "clone": ("ref", "ref_text")}
    missing = [k for k in ("text", *need[item["kind"]]) if not item.get(k)]
    if missing:
        raise ValueError(f"qwen job {item.get('id')!r} ({item['kind']}): missing {missing}")
    if item["kind"] == "custom" and item["speaker"] not in SPEAKERS:
        raise ValueError(f"qwen job {item.get('id')!r}: speaker {item['speaker']!r}; one of {SPEAKERS}")  # fmt: skip


def cached(item: dict, device: str = DEVICE) -> Path:
    """Where this job's clip is, or will be."""
    return path_for("qwen", job_key(item, device), ".wav")


def _run(script: str, jobs: Path, device: str, log, tag: str) -> None:
    """Run one of the engine's scripts on a jobs file with the engine's python; the file is
    removed after. Lines that start with `tag` are passed on."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    env.setdefault("HF_HUB_OFFLINE", "1")  # the weights are downloaded once, by hand
    env.setdefault("YTGEN_ALIGN_HOME", str(Path(env.get("HF_HOME", Path.home() / ".cache")) / "ytgen_align"))  # fmt: skip
    env.pop("VIRTUAL_ENV", None)
    proc = subprocess.Popen(
        [str(python()), str(ENGINE / script), "--jobs", str(jobs), "--device", device],
        cwd=ENGINE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail: list[str] = []
    for line in proc.stdout:
        tail = (tail + [line.rstrip()])[-30:]
        if line.startswith(tag):
            log(line.rstrip())
    code = proc.wait()
    jobs.unlink()
    if code != 0:
        raise RuntimeError(f"{script} failed:\n" + "\n".join(tail))


def speak(items: list[dict], device: str = DEVICE, log=print) -> list[Path]:
    """The clips for these jobs, running the worker (one process, each model loaded once) for
    those not in the cache."""
    for item in items:
        check(item)
    outs = [cached(item, device) for item in items]
    todo = [
        {**item, "out": str(out)} for item, out in zip(items, outs, strict=True) if not out.exists()
    ]
    if todo:
        jobs = path_for("qwen", "jobs_" + key_of([t["out"] for t in todo]), ".json")
        jobs.write_text(json.dumps({"items": todo}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")  # fmt: skip
        log(f"qwen: {len(todo)} clips to make ({len(items) - len(todo)} cached), on {device}")
        _run("worker.py", jobs, device, log, "[qwen]")
        if not all(Path(t["out"]).exists() for t in todo):
            raise RuntimeError("qwen worker wrote no clip for some jobs")
    return outs


def meta(clip: Path) -> dict:
    """What the worker recorded about a clip (seconds, time taken, GPU memory)."""
    side = Path(str(clip) + ".json")
    return json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}


# -- when each word is said ------------------------------------------------------------------
def letters(text: str) -> str:
    """A word as the aligner's alphabet has it: capitals and inner apostrophes."""
    return re.sub(r"[^A-Z']", "", text.upper().replace("\u2019", "'")).strip("'")


def align(clips: list[tuple[Path, list[str]]], log=print) -> list[list[tuple[float, float, float]]]:
    """Each clip's words (as `letters`) -> their (start_s, end_s, score) in the clip, by forced
    alignment (engines/qwen/align.py, on the CPU; cached beside the clip)."""
    code = _sha(ENGINE / "align.py")
    outs = [
        clip.with_name(f"{clip.stem}.{key_of({'words': words, 'align': code})}.align.json")
        for clip, words in clips
    ]
    todo = [
        {"id": clip.stem, "wav": str(clip.resolve()), "words": words, "out": str(out.resolve())}
        for (clip, words), out in zip(clips, outs, strict=True)
        if not out.exists()
    ]
    if todo:
        jobs = path_for("qwen", "align_" + key_of([t["out"] for t in todo]), ".json")
        jobs.write_text(json.dumps({"items": todo}, indent=1), encoding="utf-8", newline="\n")
        log(f"qwen: aligning {len(todo)} clips with their words")
        _run("align.py", jobs, "cpu", log, "[align]")
    return [
        [tuple(w) for w in json.loads(out.read_text(encoding="utf-8"))["words"]] for out in outs
    ]


# A sampling voice sometimes says more than the text: a laugh, or a run of invented words.
# The aligner still finds every real word (its scores stay high), so the screen is on time.
# design: thresholds set on the note demo's audition, 2026-12-08: a derailed line had 12 s
# between two words and 5.5 letters/s, a 5 s laugh 3.9 letters/s; the good clips had at most
# 0.9 s between words and at least 7.3 letters/s (a whispered line).
MAX_GAP_S = 2.0
MIN_LETTERS_PER_S = 6.0


def screen(said: list[str], spans: list[tuple[float, float, float]], sound_s: float) -> list[str]:
    """Reasons to listen to a clip before using it (empty: none found). Not a verdict."""
    why = []
    gaps = [(b[0] - a[1], w) for a, b, w in zip(spans, spans[1:], said[1:], strict=False)]
    if gaps and max(gaps)[0] > MAX_GAP_S:
        why.append(f"{max(gaps)[0]:.1f} s without a word of the text before {max(gaps)[1]!r}")
    rate = sum(map(len, said)) / max(sound_s, 1e-3)
    if rate < MIN_LETTERS_PER_S:
        why.append(f"slow, {rate:.1f} letters a second: a laugh, a drawn-out word, added words?")
    unsure = [w for w, span in zip(said, spans, strict=True) if span[2] < 0.5]
    if len(unsure) > max(1, len(said) // 5):
        why.append(f"unsure of {len(unsure)} of {len(said)} words: {' '.join(unsure[:6])}")
    return why


# -- the narration backend -------------------------------------------------------------------
class QwenTTS:
    """Qwen3-TTS as a narration backend: a voice that takes a direction with each passage.

    `voice`: a preset speaker (Ryan, Aiden: the two English ones) or, in any other words, a
    description of a voice (new at every passage: for trying out, not for an episode).

    What Kokoro gives and Qwen doesn't is found afterwards: the words' times by forced
    alignment against the known text; the phonemes, for the lip sync, from Kokoro's own
    text-to-phoneme step (misaki), each word's spread evenly over that word's time.
    """

    name = "qwen"
    directable = True

    def __init__(self, seed: int = 0, device: str = DEVICE, language: str = "English"):
        self.seed, self.device, self.language = seed, device, language
        self._g2p, self._units = None, {}

    def cache_key(self, voice: str, speed: float) -> dict:
        from importlib.metadata import version

        if speed != 1.0:
            raise ValueError("Qwen3-TTS has no speed setting: ask for the pace in `say`")
        lock = ENGINE / "uv.lock"
        return {
            "backend": self.name,
            "voice": voice,
            "seed": self.seed,
            "device": self.device,
            "language": self.language,
            "worker": _sha(ENGINE / "worker.py"),
            "align": _sha(ENGINE / "align.py"),
            "lock": _sha(lock) if lock.exists() else "",
            "misaki": version("misaki"),
        }

    def job(self, text: str, voice: str, say: str = "", seed: int | None = None) -> dict:
        item = {"id": text[:24], "text": text, "language": self.language,
                "seed": self.seed if seed is None else int(seed)}  # fmt: skip
        if voice in SPEAKERS:
            item |= {"kind": "custom", "speaker": voice}
            if say:
                item["instruct"] = say
        else:
            item |= {"kind": "design", "instruct": f"{voice} {say}".strip()}
        return item

    def units(self, text: str) -> list[list[tuple[str, str, str]]]:
        """The text as units said in one go, each a list of (word or punctuation, its phonemes,
        the space after it): tokens with no space between them ("does" + ".") are one unit."""
        if text not in self._units:
            if self._g2p is None:
                from kokoro import KPipeline

                self._g2p = KPipeline(lang_code="a", model=False)  # American English, no voice
            units, cur = [], []
            for t in self._g2p.g2p(text)[1]:
                cur.append((t.text, t.phonemes or "", t.whitespace or ""))
                if t.whitespace:
                    units.append(cur)
                    cur = []
            self._units[text] = [*units, cur] if cur else units
        return self._units[text]

    def said(self, text: str) -> list[str]:
        """The units that have letters, as the aligner takes them."""
        joined = ["".join(letters(w) for w, _, _ in unit) for unit in self.units(text)]
        return [w for w in joined if w]

    def warm(self, passages: list[dict], log=print) -> None:
        """Make and align every passage ({text, voice, say?, seed?}) in one run of each
        worker, so the passages' own `synth` calls find everything cached."""
        items = [self.job(p["text"], p["voice"], p.get("say", ""), p.get("seed")) for p in passages]
        clips = speak(items, self.device, log)
        align([(c, self.said(p["text"])) for c, p in zip(clips, passages, strict=True)], log)

    def synth(self, text: str, voice: str, speed: float = 1.0, say: str = "", seed: int | None = None):  # fmt: skip
        import soundfile as sf

        from .. import audio
        from ..character.lipsync import split
        from .base import Speech, Word

        (clip,) = speak([self.job(text, voice, say, seed)], self.device)
        x, sr = sf.read(clip, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        a, b = audio.bounds(x, sr)  # the model leaves silence of its own at both ends
        (spans,) = align([(clip, self.said(text))])
        for why in screen(self.said(text), spans, (b - a) / sr):
            print(f"[ytgen] qwen: listen to {text[:40]!r} ({clip.name}): {why}", flush=True)
        times = iter(spans)
        words, phones, t = [], [], 0.0
        for unit in self.units(text):
            n_unit = sum(len(letters(w)) for w, _, _ in unit)
            if n_unit:  # the unit's span, shared by its words in proportion to their letters
                start, end, _ = next(times)
                t = min(max(start - a / sr, 0.0), (b - a) / sr)
                per = (min(max(end - a / sr, t), (b - a) / sr) - t) / n_unit
            for word, phonemes, space in unit:
                n = len(letters(word))
                if not n:  # punctuation rides at the end of the word before
                    words.append(Word(word, round(t, 4), round(t, 4), space))
                    continue
                t0, t = t, t + n * per
                words.append(Word(word, round(t0, 4), round(t, 4), space))
                if phonemes:
                    phones += split(phonemes, t0, [(t - t0) / len(phonemes)] * len(phonemes))
        return Speech(audio=audio.cut(x, sr, a, b), sr=sr, words=words, phones=phones)
