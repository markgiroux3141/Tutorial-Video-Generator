"""The narration interface every TTS backend implements.

A backend turns text into audio plus per-word timings. The timings are what the animations sync
to (a scene's beat is anchored to a word), and what the subtitles are cut from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class Word:
    """One spoken word (or punctuation token) and where it sits in the audio, in seconds."""

    text: str
    start_s: float
    end_s: float
    # Whitespace that followed the word in the text, to rebuild lines for subtitles.
    space_after: str = " "


@dataclass
class Speech:
    """Synthesized narration: mono float32 audio and its word timings.

    `phones` are the voice's phonemes with their times, (symbol, start_s, end_s), for lip sync
    (empty for speech cached before they were kept). `lines` describes a scene's dialogue once
    its lines are joined: {speaker, start_s, end_s, words: [first, past_last]}.
    """

    audio: np.ndarray
    sr: int
    words: list[Word] = field(default_factory=list)
    phones: list[tuple[str, float, float]] = field(default_factory=list)
    lines: list[dict] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr

    def save(self, wav_path: Path) -> None:
        """Write `<name>.wav` and `<name>.words.json` side by side."""
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav_path, self.audio, self.sr, subtype="FLOAT")
        words_path = wav_path.with_suffix(".words.json")
        words_path.write_text(
            json.dumps([asdict(w) for w in self.words], indent=1), encoding="utf-8", newline="\n"
        )
        if self.phones:
            wav_path.with_suffix(".phones.json").write_text(
                json.dumps(self.phones, ensure_ascii=False), encoding="utf-8", newline="\n"
            )

    @classmethod
    def load(cls, wav_path: Path) -> Speech:
        audio, sr = sf.read(wav_path, dtype="float32")
        words_path = wav_path.with_suffix(".words.json")
        words = [Word(**w) for w in json.loads(words_path.read_text(encoding="utf-8"))]
        phones_path = wav_path.with_suffix(".phones.json")
        phones = []
        if phones_path.exists():
            phones = [tuple(x) for x in json.loads(phones_path.read_text(encoding="utf-8"))]
        return cls(audio=audio, sr=sr, words=words, phones=phones)


class TTS(Protocol):
    """A narration backend."""

    name: str

    def synth(self, text: str, voice: str, speed: float = 1.0) -> Speech: ...

    def cache_key(self, voice: str, speed: float) -> dict:
        """Everything besides the text that decides the audio (model, version, device)."""
        ...
