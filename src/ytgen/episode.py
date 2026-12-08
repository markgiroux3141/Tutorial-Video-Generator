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
        scenes.append(
            Scene(
                id=sid,
                narration=clean_narration(s.get("narration")),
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
    )
