"""A voice sampler: single lines, grouped by what they test (a question's rise, emphasis, mood,
hesitation, a described voice), each a clip of its own on one page.

    ytgen audition episodes/note_demo/intonation.yaml [--dry] [--only group,...]

The spec (an audition spec with `groups:` instead of `takes:`):

```yaml
seed: 0
language: English
groups:
  - id: endings
    title: Same words, three endings
    about: ...
    samples:
      - {voice: kokoro bf_emma, text: "The tube?"}
      - {voice: Aiden, text: "The tube?"}                       # a Qwen preset speaker
      - {voice: Aiden, text: "The tube?", say: "A hesitant question, the pitch rising."}
      - {voice: "A young, bright voice ...", text: "The tube?"}  # anything else: a described voice
```

Each clip is trimmed to its sound and brought to -20 LUFS. Out, in
build/audition/<spec's folder>/<spec's name>/: `<group>_<n>.wav`, `index.html`. The pitch column
is the same screen as the audition's (`audition.end_pitch`), shown for every line that ends in
"?" or "!" or is in a group with `pitch: true`.
"""

from __future__ import annotations

import html
from pathlib import Path

import soundfile as sf
import yaml

from . import audio
from .audition import CSS, JS, SR, _pace, end_pitch, log, pace, trim
from .cache import BUILD_ROOT

KOKORO = "kokoro "


def job(spec: dict, s: dict) -> dict | None:
    """A sample's Qwen job; None for a Kokoro sample."""
    from .tts import qwen

    voice = s["voice"]
    if voice.startswith(KOKORO):
        return None
    item = {"id": s["id"], "text": s["text"], "language": spec.get("language", "English"),
            "seed": int(s.get("seed", spec.get("seed", 0)))}  # fmt: skip
    if voice in qwen.SPEAKERS:
        item |= {"kind": "custom", "speaker": voice}
        if s.get("say"):
            item["instruct"] = s["say"]
    else:
        item |= {"kind": "design", "instruct": f"{voice} {s.get('say', '')}".strip()}
    return item


def load(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["path"] = path
    for g in spec["groups"]:
        for n, s in enumerate(g["samples"]):
            s["id"] = f"{g['id']}_{n + 1}"
    return spec


def run(path: Path, only: set[str] | None = None, dry: bool = False) -> Path:
    from .tts import qwen

    spec = load(path)
    out = BUILD_ROOT / "audition" / path.parent.name / path.stem
    groups = [g for g in spec["groups"] if only is None or g["id"] in only]
    samples = [s for g in groups for s in g["samples"]]
    jobs = {s["id"]: job(spec, s) for s in samples}
    todo = [j for j in jobs.values() if j and not qwen.cached(j).exists()]
    if dry:
        for s in samples:
            j = jobs[s["id"]]
            how = "kokoro" if j is None else j["kind"]
            new = "" if j is None or qwen.cached(j).exists() else " (to make)"
            log(f"{s['id']:14s} {how:7s} {s['text'][:50]!r}{new}")
        log(f"qwen: {len(todo)} clips to make, {sum(len(j['text']) for j in todo)} characters")
        return out
    out.mkdir(parents=True, exist_ok=True)
    clips = dict(zip([k for k, j in jobs.items() if j], qwen.speak([j for j in jobs.values() if j], log=log), strict=True))  # fmt: skip
    tts = None
    for g in groups:
        for s in g["samples"]:
            if s["id"] in clips:
                x, sr = sf.read(clips[s["id"]], dtype="float32", always_2d=True)
                x, m = x.mean(axis=1), qwen.meta(clips[s["id"]])
                s["made"] = f"{m.get('elapsed_s', 0):.0f} s"
            else:
                from .tts import get_tts

                tts = tts or get_tts("kokoro", seed=int(spec.get("seed", 0)))
                sp = tts.synth(s["text"], voice=s["voice"].removeprefix(KOKORO))
                x, sr = sp.audio, sp.sr
            y = audio.normalize(trim(audio.resample(x, sr, SR), SR), SR, audio.COMPARE_LUFS)
            sf.write(out / f"{s['id']}.wav", y, SR, subtype="PCM_24")
            s["seconds"] = len(y) / SR
            s["pace_cps"] = round(pace(s["text"], y), 1)
            if g.get("pitch") or s["text"].rstrip()[-1] in "?!":
                s["end_pitch_st"] = end_pitch(y, SR)
            st = s.get("end_pitch_st")
            log(f"{s['id']:14s} {s['seconds']:5.2f} s  {'' if st is None else f'{st:+.1f} st'}")
    index = page(spec, groups, out)
    log(f"listen: {index}")
    return index


def page(spec: dict, groups: list[dict], out: Path) -> Path:
    e = html.escape
    body = [f"<h1>{e(spec.get('title', 'Voice sampler'))}</h1>",
            f"<p class=about>{e(spec.get('about', ''))} Every clip is at -20 LUFS. The pitch column is "
            "a screen, not a verdict: how the pitch moves over the clip's last 0.6 s.</p>"]  # fmt: skip
    rates = [s["pace_cps"] for g in groups for s in g["samples"] if "pace_cps" in s]
    for g in groups:
        body += [f"<h2>{e(g['title'])}</h2>", f"<p class=about>{e(g.get('about', ''))}</p>",
                 "<table><tr><th>voice</th><th>line</th><th></th><th>end's pitch</th><th>pace</th></tr>"]  # fmt: skip
        for s in g["samples"]:
            if "seconds" not in s:
                continue
            st = s.get("end_pitch_st")
            pitch = "" if st is None else f"<span class={'up' if st > 0 else 'down'}>{st:+.1f} st</span>"  # fmt: skip
            voice = s["voice"] if len(s["voice"]) < 24 else "described: " + s["voice"]
            say = f"<br><span class=say>{e(s['say'])}</span>" if s.get("say") else ""
            body.append(
                f"<tr><td class=who style='max-width:15rem'>{e(voice)}</td><td>{e(s['text'])}{say}</td>"
                f"<td><audio controls preload=none src='{e(s['id'])}.wav' style='width:15rem'>"
                f"</audio></td><td>{pitch}</td><td>{_pace(rates, s)}</td></tr>"
            )
        body.append("</table>")
    doc = (f"<!doctype html><html lang=en><meta charset=utf-8><title>Voice sampler</title>"
           f"<style>{CSS}</style>{''.join(body)}<script>{JS}</script></html>\n")  # fmt: skip
    index = out / "index.html"
    index.write_text(doc, encoding="utf-8", newline="\n")
    return index
