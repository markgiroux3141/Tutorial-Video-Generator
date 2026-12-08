"""An episode is a YAML file: settings plus an ordered list of scenes.

```yaml
title: Hello, Tutti
voice: bm_george       # Kokoro voice id (default: bm_george)
speed: 1.0
seed: 0
size: [1920, 1080]
fps: 30
scenes:
  - id: intro
    narration: |
      Every sound in this video comes from physics.
    visual: {kind: title, title: "Tutti", subtitle: "instruments from their physics"}
    pad_s: [0.4, 0.8]   # silence before / after the narration
    min_s: 3.0          # the scene lasts at least this long
    beats:              # named moments, anchored to spoken words, for the visuals
      physics: "from physics"
    chapter: Intro      # optional: a YouTube chapter starts here
```

The character (docs/CHARACTER.md). A scene may be a dialogue instead of one narration, and may
carry the note's cues, inline in the text or in a list:

```yaml
character: {name: Quaver, voice: bf_emma, home: [0.885, 0.835], height: 0.30}
scenes:
  - id: puzzle
    script:
      - narrator: So where does the wobble come from?
      - note: "{pose: peer, look: reed} The reed? It vibrates, right?"
    anchors: {reed: [0.30, 0.42]}        # named places of the picture (frame fractions, y down)
    note:
      - {at: start, enter: true}
      - {at: wobble, pose: thinking}     # `at`: a beat, seconds, "start" or "end"
    beats: {wobble: "the wobble"}
```

A voice that can be directed (`tts: qwen`, src/ytgen/tts/qwen.py) takes each line's delivery,
beside the line (or in a cue at its start, `{say: ..., pause: 0.5}`):

```yaml
tts: qwen
voice: Ryan
character: {voice: Aiden}
scenes:
  - id: puzzle
    script:
      - narrator: So where does the wobble come from?
        say: A patient teacher posing a puzzle.
      - note: "{pose: peer} The reed?"
        say: A hesitant guess, the pitch rising.
        pause: 0.55
        seed: 3
```

`say`: how to say it. `seed`: this line's own (another seed is another reading). `pause`: the
silence before the line, in place of the scene's `line_gap_s`. Kokoro ignores `say` and `seed`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .tts.kokoro_tts import DEFAULT_VOICE


def clean_narration(text: str) -> str:
    """YAML blocks keep line breaks: join lines into one paragraph, keep blank lines as breaks."""
    paras = re.split(r"\n\s*\n", (text or "").strip())
    return "\n\n".join(" ".join(p.split()) for p in paras if p.strip())


_CUE = re.compile(r"\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*")  # braces may nest once
_NORM = re.compile(r"[^\w']+")


def split_cues(text: str) -> tuple[str, list[tuple[int, dict]]]:
    """Take the inline cues (`{pose: curious}`) out of a passage. Each comes back with its
    place: the count of letters and digits spoken before it, which finds its word in the
    voice's timings however the voice split the text into tokens."""
    cues, clean, last = [], "", 0
    for m in _CUE.finditer(text):
        clean += text[last : m.start()]
        cue = yaml.safe_load("{" + m.group(1) + "}")
        cues.append((len(_NORM.sub("", clean.lower())), cue))
        clean += " "
        last = m.end()
    return (clean + text[last:]).strip(), cues


@dataclass
class Line:
    """One line of a dialogue."""

    speaker: str  # "narrator" or "note"
    text: str
    cues: list[tuple[int, dict]] = field(default_factory=list)
    # The delivery, for a voice that can be directed (Qwen): how to say the line, its own
    # seed (another seed is another reading), the silence before it (else the scene's gap).
    say: str = ""
    seed: int | None = None
    pause_s: float | None = None


DELIVERY = ("say", "seed", "pause")


def split_delivery(cues: list[tuple[int, dict]], where: str) -> tuple[list[tuple[int, dict]], dict]:  # fmt: skip
    """Take a passage's delivery (`{say: ..., seed: 2, pause: 0.5}`) out of its cues. It
    belongs to the whole passage, so it is written at its start."""
    rest, how = [], {}
    for offset, cue in cues:
        mine = {k: cue[k] for k in DELIVERY if k in cue}
        if mine and offset:
            raise ValueError(f"{where}: {sorted(mine)} go at the start of a line, not inside it")
        how |= mine
        cue = {k: v for k, v in cue.items() if k not in DELIVERY}
        if cue:
            rest.append((offset, cue))
    return rest, how


@dataclass
class Scene:
    id: str
    narration: str = ""
    visual: dict = field(default_factory=lambda: {"kind": "blank"})
    pad_s: tuple[float, float] = (0.3, 0.6)
    min_s: float = 0.0
    beats: dict[str, str] = field(default_factory=dict)
    chapter: str | None = None  # a YouTube chapter starts at this scene
    # A sound played after the narration: {asset, channel, from_s, to_s, gap_s, fade_s}.
    sound: dict | None = None
    # A dialogue instead of `narration`; `line_gap_s` of silence between its lines.
    script: list[Line] = field(default_factory=list)
    line_gap_s: float = 0.30
    say: str = ""  # the narration's delivery, as a Line's
    seed: int | None = None
    # The character: None = not in this scene; a list of cues (maybe empty) = on screen.
    note: list[dict] | None = None
    cues: list[tuple[int, dict]] = field(default_factory=list)  # inline in the narration
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def has_note(self) -> bool:
        return self.note is not None


@dataclass
class Episode:
    path: Path
    title: str
    scenes: list[Scene]
    voice: str = DEFAULT_VOICE
    speed: float = 1.0
    seed: int = 0
    tts: str = "kokoro"
    size: tuple[int, int] = (1920, 1080)
    fps: int = 30
    # name -> {probe: <probes/name.py>, args: {...}} or {file: <path next to the episode>}
    assets: dict[str, dict] = field(default_factory=dict)
    # The character: {name, voice, speed, home: [x, y], height} (defaults in character/).
    character: dict = field(default_factory=dict)
    variant: str = ""  # "preview": half size, own build dir

    @property
    def slug(self) -> str:
        return self.path.parent.name if self.path.name == "episode.yaml" else self.path.stem

    @property
    def build_dir(self) -> Path:
        from .cache import BUILD_ROOT

        return BUILD_ROOT / (f"{self.slug}_{self.variant}" if self.variant else self.slug)


def load(path: str | Path) -> Episode:
    path = Path(path)
    if path.is_dir():
        path = path / "episode.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    scenes = []
    ids = set()
    for i, s in enumerate(raw.get("scenes", [])):
        sid = str(s.get("id", f"s{i:02d}"))
        if sid in ids:
            raise ValueError(f"{path}: duplicate scene id {sid!r}")
        ids.add(sid)
        if s.get("script") and s.get("narration"):
            raise ValueError(f"{path}: scene {sid!r} has both narration and script")
        narration, cues = split_cues(clean_narration(s.get("narration")))
        cues, told = split_delivery(cues, f"{path}: scene {sid!r}")
        script = []
        for entry in s.get("script") or []:
            entry = dict(entry)
            beside = {k: entry.pop(k) for k in DELIVERY if k in entry}
            ((speaker, text),) = entry.items()
            if speaker not in ("narrator", "note"):
                raise ValueError(f"{path}: scene {sid!r}: unknown speaker {speaker!r}")
            said, line_cues = split_cues(clean_narration(text))
            line_cues, how = split_delivery(line_cues, f"{path}: scene {sid!r}, {speaker}")
            how |= beside
            if "pause" in how and not script:
                raise ValueError(f"{path}: scene {sid!r}: the first line's wait is pad_s")
            script.append(
                Line(
                    speaker,
                    said,
                    line_cues,
                    say=str(how.get("say", "")),
                    seed=how.get("seed"),
                    pause_s=None if "pause" not in how else float(how["pause"]),
                )  # fmt: skip
            )
        note = s.get("note")
        if note is None and (cues or any(ln.speaker == "note" or ln.cues for ln in script)):
            note = []
        scenes.append(
            Scene(
                id=sid,
                narration=narration,
                script=script,
                line_gap_s=float(s.get("line_gap_s", 0.30)),
                say=str(told.get("say", "")),
                seed=told.get("seed"),
                note=note,
                cues=cues,
                anchors={k: tuple(v) for k, v in (s.get("anchors") or {}).items()},
                visual=s.get("visual") or {"kind": "blank"},
                pad_s=tuple(s.get("pad_s", (0.3, 0.6))),
                min_s=float(s.get("min_s", 0.0)),
                beats=dict(s.get("beats") or {}),
                chapter=s.get("chapter"),
                sound=s.get("sound"),
            )
        )
    return Episode(
        path=path,
        title=raw["title"],
        scenes=scenes,
        voice=raw.get("voice", DEFAULT_VOICE),
        speed=float(raw.get("speed", 1.0)),
        seed=int(raw.get("seed", 0)),
        tts=raw.get("tts", "kokoro"),
        size=tuple(raw.get("size", (1920, 1080))),
        fps=int(raw.get("fps", 30)),
        assets=dict(raw.get("assets") or {}),
        character=dict(raw.get("character") or {}),
    )
