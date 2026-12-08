"""Narration backends. Kokoro is the default (local, free, word timings)."""

from .base import TTS, Speech, Word


def get_tts(name: str = "kokoro", **kwargs) -> TTS:
    if name == "kokoro":
        from .kokoro_tts import KokoroTTS

        return KokoroTTS(**kwargs)
    if name == "qwen":
        from .qwen import QwenTTS

        return QwenTTS(**kwargs)
    raise ValueError(f"unknown TTS backend {name!r}")


__all__ = ["TTS", "Speech", "Word", "get_tts"]
