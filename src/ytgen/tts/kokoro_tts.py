"""Kokoro-82M narration (hexgrad/Kokoro-82M, Apache-2.0), run locally through `kokoro.KPipeline`.

Kokoro's English pipeline returns, per chunk, the tokens with start / end times derived from the
model's predicted phoneme durations; we offset them by the chunks before to get word timings for
the whole passage. The same durations, one per phoneme, give the phonemes' own times (for the
character's lip sync).

The vocoder draws noise (its sine source), so every synth seeds torch first: the same (text,
voice, speed, seed, device) gives the same samples.
"""

from __future__ import annotations

import os
from importlib.metadata import version

import numpy as np

from .base import Speech, Word

SR = 24_000
REPO_ID = "hexgrad/Kokoro-82M"

# Kokoro voice ids start with a language letter and a gender letter: bm_george = British male.
DEFAULT_VOICE = "bm_george"  # the narrator (the user's choice, 2026-12-08)
LANG_OF_PREFIX = {"a": "a", "b": "b"}  # American, British English; other languages not wired yet


class KokoroTTS:
    name = "kokoro"

    def __init__(self, device: str | None = None, threads: int | None = None, seed: int = 0):
        self.device = device or os.environ.get("YTGEN_TTS_DEVICE", "cpu")
        self.threads = threads or int(os.environ.get("YTGEN_TTS_THREADS", "4"))
        self.seed = seed
        self._model = None
        self._pipelines: dict[str, object] = {}

    # -- lazy loading: importing torch / kokoro takes seconds, so only when synthesizing --------
    def _pipeline(self, voice: str):
        import warnings

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        # Kokoro's own model code: an LSTM with dropout and the old weight_norm. Harmless.
        warnings.filterwarnings("ignore", message="dropout option adds dropout")
        warnings.filterwarnings("ignore", message=".*weight_norm.* is deprecated")
        import torch
        from kokoro import KModel, KPipeline

        lang = LANG_OF_PREFIX.get(voice[0])
        if lang is None:
            raise ValueError(f"voice {voice!r}: only English voices (a*, b*) are wired up")
        if self._model is None:
            torch.set_num_threads(self.threads)
            self._model = KModel(repo_id=REPO_ID).to(self.device).eval()
        if lang not in self._pipelines:
            self._pipelines[lang] = KPipeline(lang_code=lang, repo_id=REPO_ID, model=self._model)
        return self._pipelines[lang]

    def cache_key(self, voice: str, speed: float) -> dict:
        return {
            "backend": self.name,
            "kokoro": version("kokoro"),
            "misaki": version("misaki"),
            "repo": REPO_ID,
            "voice": voice,
            "speed": speed,
            "seed": self.seed,
            "device": self.device,
        }

    def synth(self, text: str, voice: str = DEFAULT_VOICE, speed: float = 1.0) -> Speech:
        import torch

        pipeline = self._pipeline(voice)
        torch.manual_seed(self.seed)
        chunks: list[np.ndarray] = []
        words: list[Word] = []
        phones: list[tuple[str, float, float]] = []
        offset_s = 0.0
        # One chunk per paragraph; Kokoro splits long paragraphs itself (~510 phonemes a chunk).
        for result in pipeline(text, voice=voice, speed=speed, split_pattern=r"\n\s*\n"):
            if result.audio is None:
                continue
            audio = result.audio.detach().cpu().numpy().astype(np.float32)
            for tok in result.tokens or []:
                if tok.start_ts is None or tok.end_ts is None:
                    # No phonemes, so no timing (rare symbols): keep the text for the captions,
                    # placed at the end of the word before.
                    t = words[-1].end_s if words else offset_s
                    start_s = end_s = t
                else:
                    start_s = round(offset_s + float(tok.start_ts), 4)
                    end_s = round(offset_s + float(tok.end_ts), 4)
                words.append(Word(tok.text, start_s, end_s, tok.whitespace or ""))
            if result.pred_dur is not None:
                phones += _phones(result.tokens or [], result.pred_dur.tolist(), offset_s)
            chunks.append(audio)
            offset_s += len(audio) / SR
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        return Speech(audio=audio, sr=SR, words=words, phones=phones)


FRAMES_PER_S = 40  # Kokoro's durations count frames of 600 samples at 24 kHz


def _phones(tokens, pred_dur: list[int], offset_s: float) -> list[tuple[str, float, float]]:
    """Each phoneme's time, from the model's per-phoneme durations. The walk over `pred_dur`
    mirrors `KPipeline.join_timestamps` (kokoro 0.9.4), which sets the tokens' own times: one
    entry per phoneme character, one per space between tokens, <bos> first."""
    from ..character.lipsync import split

    out: list[tuple[str, float, float]] = []
    i, n = 1, len(pred_dur)
    for tok in tokens:
        if i >= n - 1:
            break
        if not tok.phonemes:
            if tok.whitespace:
                i += 2
            continue
        j = i + len(tok.phonemes)
        if j >= n:
            break
        if tok.start_ts is not None:
            durations = [d / FRAMES_PER_S for d in pred_dur[i:j]]
            out += split(tok.phonemes, offset_s + float(tok.start_ts), durations)
        i = j + (1 if tok.whitespace else 0)
    return out


# Kokoro v1.0 English voices and overall grades, as the model author rates them:
# web: https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md (checked 2026-12-08).
VOICES = {
    "af_heart": "American female, grade A (the model's best)",
    "af_bella": "American female, grade A-",
    "af_nicole": "American female, B- (whispery)",
    "af_aoede": "American female, C+",
    "af_kore": "American female, C+",
    "af_sarah": "American female, C+",
    "am_fenrir": "American male, C+",
    "am_michael": "American male, C+",
    "am_puck": "American male, C+",
    "bf_emma": "British female, B-",
    "bf_isabella": "British female, C",
    "bm_george": "British male, C",
    "bm_fable": "British male, C",
}
