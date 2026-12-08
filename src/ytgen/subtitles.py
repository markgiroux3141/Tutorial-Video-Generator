"""Subtitles and word anchors from the narration's word timings.

The script is known, so captions are exact: no speech recognition. Cues break at sentence ends,
or when a line would pass `max_chars` (with `max_lines` lines full) or a cue would pass `max_s`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .tts.base import Word

SENTENCE_END = {".", "!", "?"}
_NORM = re.compile(r"[^\w']+")


def _norm(s: str) -> str:
    return _NORM.sub("", s.lower())


@dataclass
class _Cue:
    start: float
    end: float
    lines: list[str] = field(default_factory=list)
    line: str = ""

    def text(self) -> str:
        return "\n".join(x.strip() for x in [*self.lines, self.line] if x.strip())


def cues(
    words: Iterable[Word], max_chars: int = 42, max_lines: int = 2, max_s: float = 6.0
) -> list[tuple[float, float, str]]:
    """Group words into (start_s, end_s, text) cues."""
    out: list[tuple[float, float, str]] = []
    cue: _Cue | None = None

    def flush() -> None:
        nonlocal cue
        if cue is not None and cue.text():
            out.append((cue.start, cue.end, cue.text()))
        cue = None

    for w in words:
        piece = w.text + (" " if w.space_after else "")
        if not any(c.isalnum() for c in w.text):  # punctuation rides on the cue it ends
            if cue is not None:
                cue.line += piece
                cue.end = max(cue.end, w.end_s)
                if w.text.strip() in SENTENCE_END:
                    flush()
            continue
        if cue is not None and len((cue.line + w.text).strip()) > max_chars:
            if len(cue.lines) + 1 >= max_lines:
                flush()
            else:
                cue.lines.append(cue.line)
                cue.line = ""
        if cue is None:
            cue = _Cue(start=w.start_s, end=w.end_s)
        cue.line += piece
        cue.end = w.end_s
        if cue.end - cue.start >= max_s:
            flush()
    flush()
    return out


def _ts(t: float) -> str:
    ms = max(0, round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cue_list: list[tuple[float, float, str]]) -> str:
    blocks = [f"{i}\n{_ts(a)} --> {_ts(b)}\n{t}\n" for i, (a, b, t) in enumerate(cue_list, 1)]
    return "\n".join(blocks)


def find_phrase(words: list[Word], phrase: str, occurrence: int = 1) -> tuple[float, float]:
    """(start_s, end_s) of the `occurrence`-th time `phrase` is spoken, matched word by word
    with case and punctuation ignored. Raises KeyError if it is never said."""
    target = [_norm(t) for t in phrase.split() if _norm(t)]
    spoken = [(i, _norm(w.text)) for i, w in enumerate(words) if _norm(w.text)]
    seen = 0
    for k in range(len(spoken) - len(target) + 1):
        if [s for _, s in spoken[k : k + len(target)]] == target:
            seen += 1
            if seen == occurrence:
                first, last = spoken[k][0], spoken[k + len(target) - 1][0]
                return words[first].start_s, words[last].end_s
    raise KeyError(f"phrase {phrase!r} (occurrence {occurrence}) is not in the narration")
