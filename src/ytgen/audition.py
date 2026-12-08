"""Audition voices: one dialogue of an episode spoken several ways, side by side.

    ytgen audition episodes/note_demo/audition.yaml --dry            what would run
    ytgen audition episodes/note_demo/audition.yaml --only kokoro_today,kokoro_paced
    ytgen audition episodes/note_demo/audition.yaml                  every take (Qwen: the GPU)

The spec names an episode's dialogue scene, says how each line should be delivered, and lists
the takes: Kokoro as the episode is built today, Kokoro with scripted pauses, Qwen3-TTS with
preset speakers, with described voices, with those voices cloned (src/ytgen/tts/qwen.py).

Every take is laid out the same way so only the voices differ: each line trimmed to its sound,
the spec's pauses between the lines, each speaker's part at -20 LUFS, the take at -20 LUFS.
Out, in build/audition/<spec's folder>/: `<take>.wav`, `<take>.json` (what was measured) and
`index.html`, the page to listen on (every take made so far).

The measures are a screen for the ear, not a verdict: the pitch's movement over the end of
each line that ends in a question mark (the last voiced 0.6 s, first third to last third).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from . import audio
from .cache import BUILD_ROOT

SR = 48_000
ENGINES = ("kokoro", "qwen")


def log(msg: str) -> None:
    print(f"[audition] {msg}", flush=True)


# -- the spec --------------------------------------------------------------------------------
def load_spec(path: Path | str) -> dict:
    """The spec, with its episode's lines: spec["lines"] = [(speaker, text)]."""
    from .episode import load

    path = Path(path)
    if path.is_dir():
        path = path / "audition.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["path"] = path
    ep = load(path.parent / spec.get("episode", "episode.yaml"))
    scene = next((s for s in ep.scenes if s.id == spec["scene"]), None)
    if scene is None or not scene.script:
        raise ValueError(f"{path}: scene {spec['scene']!r} is not a dialogue of {ep.path}")
    spec["ep"], spec["the_scene"] = ep, scene
    spec["lines"] = [(ln.speaker, ln.text) for ln in scene.script]
    n = len(spec["lines"])
    if len(spec.get("directions", [])) != n:
        raise ValueError(f"{path}: {n} lines need {n} directions")
    if len(spec.get("gaps_s", [])) != n - 1:
        raise ValueError(f"{path}: {n} lines need {n - 1} gaps_s")
    for name, take in spec["takes"].items():
        if take.get("engine") not in ENGINES:
            raise ValueError(f"{path}: take {name!r}: engine must be one of {ENGINES}")
    return spec


def qwen_items(spec: dict, take: dict) -> tuple[list[dict], list[dict]]:
    """A Qwen take's jobs: (the reference clips to design first, one job per line)."""
    from .tts import qwen

    language = spec.get("language", "English")
    seed = 1000 * int(take.get("seed", spec.get("seed", 0)))
    kind = take["kind"]
    directed = take.get("directed", kind != "clone")
    refs, items = {}, []
    if kind == "clone":  # each speaker's voice, described once, then cloned for every line
        for who in dict.fromkeys(s for s, _ in spec["lines"]):
            refs[who] = {"id": f"ref_{who}", "kind": "design", "text": spec["references"][who],
                         "instruct": spec["voices"][who], "language": language, "seed": seed}  # fmt: skip
    for i, (who, text) in enumerate(spec["lines"]):
        item = {"id": f"{i + 1}_{who}", "kind": kind, "text": text, "language": language,
                "seed": seed + i}  # fmt: skip
        say = spec["directions"][i] if directed else ""
        if kind == "custom":
            item["speaker"] = take["speakers"][who]
            if say:
                item["instruct"] = say
        elif kind == "design":
            item["instruct"] = f"{spec['voices'][who]} {say}".strip()
        else:
            item["ref"] = str(qwen.cached(refs[who]))
            item["ref_text"] = refs[who]["text"]
        items.append(item)
    return list(refs.values()), items


# -- sound -----------------------------------------------------------------------------------
def trim(x: np.ndarray, sr: int, floor_db: float = -45.0, keep_s: float = 0.03) -> np.ndarray:
    """The clip from its first sound to its last (over `floor_db` of its peak), with `keep_s`
    of margin and a 5 ms fade at each end."""
    return audio.cut(x, sr, *audio.bounds(x, sr, floor_db, keep_s))


def _f0(seg: np.ndarray, sr: int, lo: float = 70.0, hi: float = 450.0) -> float:
    """One frame's pitch by autocorrelation; 0 if unvoiced."""
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, "full")[len(seg) - 1 :]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    a, b = int(sr / hi), int(sr / lo)
    k = a + int(np.argmax(ac[a:b]))
    return sr / k if ac[k] > 0.45 else 0.0


def end_pitch(x: np.ndarray, sr: int, last_s: float = 0.6) -> float | None:
    """How the pitch moves over a line's end, in semitones (+ rises): the voiced frames of the
    last `last_s`, the median of their first third to that of their last third. None when too
    little is voiced to say."""
    x = np.asarray(trim(x, sr, keep_s=0.0), np.float64)
    x = x[-round(last_s * sr) :]
    hop, win = round(0.010 * sr), round(0.040 * sr)
    quiet = 0.05 * np.sqrt(np.mean(x**2) + 1e-20)
    f = []
    for i in range(0, len(x) - win, hop):
        seg = x[i : i + win]
        if np.sqrt(np.mean(seg**2)) > quiet:
            f.append(_f0(seg, sr))
    f = [v for v in f if v > 0]
    if len(f) < 6:
        return None
    n = max(2, len(f) // 3)
    return float(12 * np.log2(np.median(f[-n:]) / np.median(f[:n])))


def assemble(parts: list[tuple[str, np.ndarray]], gaps_s: list[float]):
    """The lines (speaker, sound at 48 kHz) end to end with these silences between them. Each
    speaker's whole part is brought to -20 LUFS, then the take. -> (the take, [(start_s, end_s)])"""
    at, t = [], 0
    for i, (_, x) in enumerate(parts):
        if i:
            t += round(gaps_s[i - 1] * SR)
        at.append(t)
        t += len(x)
    voices: dict[str, np.ndarray] = {}
    for (who, x), a in zip(parts, at, strict=True):
        voices.setdefault(who, np.zeros(t, np.float32))[a : a + len(x)] += x
    mix = np.zeros(t, np.float32)
    for part in voices.values():
        mix += audio.normalize(part, SR, audio.COMPARE_LUFS)
    mix = audio.normalize(mix, SR, audio.COMPARE_LUFS)
    return mix, [(a / SR, (a + len(x)) / SR) for (_, x), a in zip(parts, at, strict=True)]


# -- the takes -------------------------------------------------------------------------------
def kokoro_take(spec: dict, take: dict):
    """-> (the lines' sound at 48 kHz, the gaps between them, what to note about the take)."""
    from .build import _speak
    from .character.script import VOICE as NOTE_VOICE
    from .tts import get_tts

    ep, scene = spec["ep"], spec["the_scene"]
    tts = get_tts("kokoro", seed=ep.seed)
    voice = {"narrator": take.get("narrator", ep.voice),
             "note": take.get("note", ep.character.get("voice", NOTE_VOICE))}  # fmt: skip
    parts = []
    for who, text in spec["lines"]:
        sp = _speak(tts, text, voice[who], ep.speed, phones=who == "note")
        parts.append((who, audio.resample(sp.audio, sp.sr, SR)))
    if take.get("paced"):
        return [(w, trim(x, SR)) for w, x in parts], spec["gaps_s"], {"voices": voice}
    # As the episode is built: Kokoro's clips whole (with their own silences), one gap for all.
    return parts, [scene.line_gap_s] * (len(parts) - 1), {"voices": voice}


def qwen_take(spec: dict, take: dict):
    from .tts import qwen

    refs, items = qwen_items(spec, take)
    made = qwen.speak(refs, log=log) if refs else []  # the designed voices first: clones need them
    clips = qwen.speak(items, log=log)
    parts, took, speech_s, peak = [], 0.0, 0.0, 0.0
    for (who, _), clip in zip(spec["lines"], clips, strict=True):
        x, sr = sf.read(clip, dtype="float32", always_2d=True)
        parts.append((who, trim(audio.resample(x.mean(axis=1), sr, SR), SR)))
    for clip in [*made, *clips]:
        m = qwen.meta(clip)
        took += m.get("elapsed_s", 0.0)
        speech_s += m.get("seconds", 0.0)
        peak = max(peak, m.get("gpu_peak_gb") or 0.0)
    note = {"made_in_s": round(took, 1), "speech_s": round(speech_s, 1), "gpu_peak_gb": round(peak, 2),
            "jobs": [{k: v for k, v in it.items() if k not in ("ref",)} for it in [*refs, *items]]}  # fmt: skip
    return parts, spec["gaps_s"], note


def edges(x: np.ndarray, floor_db: float = -45.0) -> tuple[float, float]:
    """The silence at a clip's start and at its end (under `floor_db` of its peak), seconds."""
    loud = np.flatnonzero(np.abs(x) > np.abs(x).max() * 10 ** (floor_db / 20))
    if not len(loud):
        return 0.0, 0.0
    return loud[0] / SR, (len(x) - 1 - loud[-1]) / SR


def pace(text: str, x: np.ndarray) -> float:
    """Letters and digits spoken per second of the clip's sound. A sampling voice that acts a
    direction out (a laugh, a drawn-out word) shows as a line far slower than its neighbours."""
    said = sum(c.isalnum() for c in text)
    return said / max(len(trim(x, SR, keep_s=0.0)) / SR, 1e-3)


def slow(rates: list[float], rate: float) -> bool:
    """Under 0.55 of the median pace of its neighbours: worth a listen for added sounds."""
    return rate < 0.55 * float(np.median(rates))


def measure(spec: dict, parts, spans) -> list[dict]:
    """Per line: where it sits, the silence heard before it (the gap plus both clips' own
    silences), and how the pitch moves over its end if it ends in a question."""
    rows = []
    for i, ((who, text), (_, x), (a, b)) in enumerate(zip(spec["lines"], parts, spans, strict=True)):  # fmt: skip
        row = {"speaker": who, "text": text, "start_s": round(a, 3), "end_s": round(b, 3),
               "pace_cps": round(pace(text, x), 1)}  # fmt: skip
        if text.rstrip().endswith("?"):
            st = end_pitch(x, SR)
            row["end_pitch_st"] = None if st is None else round(st, 1)
        if i:
            tail, head = edges(parts[i - 1][1])[1], edges(x)[0]
            row["silence_before_s"] = round(a - spans[i - 1][1] + tail + head, 2)
        rows.append(row)
    return rows


def run(spec_path: Path | str, only: set[str] | None = None, dry: bool = False) -> Path:
    spec_path = Path(spec_path)
    if spec_path.is_file() and "groups" in yaml.safe_load(spec_path.read_text(encoding="utf-8")):
        from . import sampler  # single lines by theme, not a dialogue's takes

        return sampler.run(spec_path, only=only, dry=dry)
    spec = load_spec(spec_path)
    out = BUILD_ROOT / "audition" / spec["path"].parent.name
    names = [n for n in spec["takes"] if only is None or n in only]
    unknown = (only or set()) - set(spec["takes"])
    if unknown:
        raise ValueError(f"no such takes: {sorted(unknown)}; the spec has {list(spec['takes'])}")
    if dry:
        _dry(spec, names)
        return out
    out.mkdir(parents=True, exist_ok=True)
    # Every Qwen clip of these takes in two worker runs (so each model loads once): the
    # described and preset voices, then the clones, which need the described references.
    jobs = [qwen_items(spec, spec["takes"][n]) for n in names if spec["takes"][n]["engine"] == "qwen"]  # fmt: skip
    if jobs:
        from .tts import qwen

        first = [it for refs, items in jobs for it in [*refs, *items] if it["kind"] != "clone"]
        qwen.speak(first, log=log)
        qwen.speak([it for _, items in jobs for it in items if it["kind"] == "clone"], log=log)
    for name in names:
        take = spec["takes"][name]
        log(f"take {name} ({take['engine']})")
        parts, gaps, note = (kokoro_take if take["engine"] == "kokoro" else qwen_take)(spec, take)
        mix, spans = assemble(parts, gaps)
        sf.write(out / f"{name}.wav", mix, SR, subtype="PCM_24")
        rows = measure(spec, parts, spans)
        info = {"take": name, **{k: v for k, v in take.items()}, **note,
                "duration_s": round(len(mix) / SR, 2), "lufs": round(audio.lufs(mix, SR), 1),
                "peak_db": round(audio.peak_db(mix), 1), "lines": rows}  # fmt: skip
        (out / f"{name}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")  # fmt: skip
        ends = ", ".join("?" if r["end_pitch_st"] is None else f"{r['end_pitch_st']:+.1f}"
                         for r in rows if "end_pitch_st" in r)  # fmt: skip
        log(f"  {info['duration_s']:.1f} s, {info['lufs']:.1f} LUFS; questions end {ends} st")
    index = page(spec, out)
    log(f"listen: {index}")
    return index


def _dry(spec: dict, names: list[str]) -> None:
    """What a run would do, without loading a model."""
    from .tts import qwen

    seen: set[str] = set()
    todo = chars = 0
    for name in names:
        take = spec["takes"][name]
        if take["engine"] == "kokoro":
            log(f"take {name}: kokoro (CPU, from the episode's cache)")
            continue
        refs, items = qwen_items(spec, take)
        new = [it for it in [*refs, *items] if not qwen.cached(it).exists()]
        new = [it for it in new if not (qwen.job_key(it) in seen or seen.add(qwen.job_key(it)))]
        todo += len(new)
        chars += sum(len(it["text"]) for it in new)
        log(f"take {name}: qwen {take['kind']}, {len(refs) + len(items)} clips, {len(new)} to make")
        for it in [*refs, *items]:
            how = it.get("speaker") or ("clone of " + Path(it["ref"]).stem if "ref" in it else "designed")  # fmt: skip
            log(f"    {it['id']:11s} seed {it['seed']:<5d} {how:26s} {it.get('instruct', '')[:90]}")
    log(f"qwen: {todo} clips to make, {chars} characters of text")


# -- the page --------------------------------------------------------------------------------
CSS = """
body{background:#0e1116;color:#d9dee7;font:16px/1.5 system-ui,Segoe UI,sans-serif;max-width:980px;
margin:2rem auto;padding:0 1.2rem}h1{font-size:1.5rem}h2{font-size:1.15rem;margin:2.2rem 0 .2rem}
.about{color:#9aa4b2;margin:.1rem 0 .6rem}audio{width:100%;margin:.3rem 0}
table{border-collapse:collapse;width:100%;font-size:.9rem}td,th{padding:.25rem .5rem;text-align:left;
border-bottom:1px solid #222a35;vertical-align:top}th{color:#9aa4b2;font-weight:500}
button{background:#1b2330;color:#d9dee7;border:1px solid #2c3746;border-radius:6px;padding:.15rem .6rem;
cursor:pointer}button:hover{background:#243044}.who{color:#5fd0a4}.narrator{color:#e8c27a}
.up{color:#5fd0a4}.down{color:#e07070}.say{color:#9aa4b2;font-style:italic}small{color:#9aa4b2}
"""
JS = """
const all=[...document.querySelectorAll('audio')];
all.forEach(a=>a.addEventListener('play',()=>all.forEach(b=>{if(b!==a)b.pause()})));
document.querySelectorAll('button[data-a]').forEach(b=>b.onclick=()=>{
  const au=document.getElementById(b.dataset.take);clearInterval(au._t);
  au.currentTime=+b.dataset.a;au.play();
  au._t=setInterval(()=>{if(au.currentTime>=+b.dataset.b){au.pause();clearInterval(au._t)}},20)});
"""


def _pace(rates: list[float], r: dict) -> str:
    if "pace_cps" not in r:
        return ""
    flag = " <span class=down>slow</span>" if slow(rates, r["pace_cps"]) else ""
    return f"<small>{r['pace_cps']:.0f} /s</small>{flag}"


def page(spec: dict, out: Path) -> Path:
    """index.html: the script with its directions, then every take made so far."""
    e = html.escape
    body = [f"<h1>Voice audition: {e(spec['ep'].title)}</h1>",
            "<p class=about>Every take has the same layout and loudness (-20 LUFS); only the voices "
            "and, for <i>kokoro_today</i>, the pauses differ. The columns are screens, not "
            "verdicts: how the pitch moves over the end of a line that ends in a question, and the "
            "pace in letters a second (<i>slow</i>: far under the take's median, so possibly a "
            "laugh or a drawn-out word).</p>",
            "<h2>The script and how each line should be said</h2><table>"]  # fmt: skip
    for (who, text), say in zip(spec["lines"], spec["directions"], strict=True):
        cls = "narrator" if who == "narrator" else "who"
        body.append(f"<tr><td class={cls}>{e(who)}</td><td>{e(text)}<br><span class=say>{e(say)}</span></td></tr>")  # fmt: skip
    body.append("</table>")
    for name, take in spec["takes"].items():
        side = out / f"{name}.json"
        if not side.exists() or not (out / f"{name}.wav").exists():
            continue
        info = json.loads(side.read_text(encoding="utf-8"))
        made = ""
        if "made_in_s" in info:
            made = (f" Made in {info['made_in_s']:.0f} s for {info['speech_s']:.0f} s of speech"
                    f" (peak GPU memory {info['gpu_peak_gb']:.1f} GB).")  # fmt: skip
        body += [f"<h2>{e(name)}</h2>", f"<p class=about>{e(take.get('about', ''))}{e(made)}</p>",
                 f"<audio id={e(name)} controls preload=metadata src='{e(name)}.wav'></audio>",
                 "<table><tr><th></th><th>line</th><th>silence before</th><th>end's pitch</th>"
                 "<th>pace</th></tr>"]  # fmt: skip
        rates = [r["pace_cps"] for r in info["lines"] if "pace_cps" in r]
        for i, r in enumerate(info["lines"]):
            st = r.get("end_pitch_st")
            pitch = "" if st is None else f"<span class={'up' if st > 0 else 'down'}>{st:+.1f} st</span>"  # fmt: skip
            if st is None and "end_pitch_st" in r:
                pitch = "<small>too little voiced</small>"
            gap = f"{r['silence_before_s']:.2f} s" if "silence_before_s" in r else ""
            cls = "narrator" if r["speaker"] == "narrator" else "who"
            body.append(
                f"<tr><td><button data-take={e(name)} data-a={r['start_s']} data-b={r['end_s']}>"
                f"&#9654; {i + 1}</button></td><td><span class={cls}>{e(r['speaker'])}</span> "
                f"{e(r['text'])}</td><td>{gap}</td><td>{pitch}</td><td>{_pace(rates, r)}</td></tr>"
            )
        body.append("</table>")
    doc = (f"<!doctype html><html lang=en><meta charset=utf-8><title>Voice audition</title>"
           f"<style>{CSS}</style>{''.join(body)}<script>{JS}</script></html>\n")  # fmt: skip
    index = out / "index.html"
    index.write_text(doc, encoding="utf-8", newline="\n")
    return index
