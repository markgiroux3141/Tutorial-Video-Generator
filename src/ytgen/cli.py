"""ytgen command line.

ytgen say "Text to speak" [-v bm_george] [-o out.wav]   one line of narration (+ word timings)
ytgen voices                                            the English voices wired up
ytgen build episodes/hello [--upto narrate|visuals]     build an episode
ytgen note sheets | reel [--preview]                    the character's design sheets, test reel
ytgen audition episodes/note_demo [--dry] [--only a,b]  a dialogue in several voices (Qwen: GPU)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .tts.kokoro_tts import DEFAULT_VOICE


def _say(args) -> None:
    from .tts import get_tts

    tts = get_tts("kokoro", seed=args.seed, device=args.device)
    speech = tts.synth(args.text, voice=args.voice, speed=args.speed)
    out = Path(args.out)
    speech.save(out)
    print(f"{out}  {speech.duration_s:.2f} s, {len(speech.words)} tokens")
    for w in speech.words:
        print(f"  {w.start_s:7.3f} {w.end_s:7.3f}  {w.text}")


SAMPLE_TEXT = (
    "A clarinet reed is a valve. When the pressure in the player's mouth rises, it pushes the "
    "reed shut, and the tube answers with a wave that pushes it open again."
)


def _voices(args) -> None:
    from .tts.kokoro_tts import VOICES

    if not args.sample:
        for vid, desc in VOICES.items():
            print(f"{vid:12s} {desc}")
        return
    from . import audio
    from .cache import BUILD_ROOT
    from .tts import get_tts

    tts = get_tts("kokoro", seed=0)
    for vid in args.sample:
        sp = tts.synth(args.text, voice=vid)
        sp.audio = audio.normalize(sp.audio, sp.sr, audio.COMPARE_LUFS)  # loudness-matched
        out = BUILD_ROOT / "voices" / f"{vid}.wav"
        sp.save(out)
        print(f"{out}  {sp.duration_s:.2f} s  ({VOICES.get(vid, '?')})")


def _build(args) -> None:
    from .build import build
    from .episode import load

    only = set(args.scenes.split(",")) if args.scenes else None
    build(load(args.episode), upto=args.upto, preview=args.preview, only=only)


def _note(args) -> None:
    from .cache import BUILD_ROOT

    out = BUILD_ROOT / "note"
    if args.what == "sheets":
        from .character.sheet import all_sheets

        for path in all_sheets(out):
            print(path)
    else:
        from .character.reel import reel

        size = (960, 540) if args.preview else (1920, 1080)
        print(reel(out / ("reel_preview.mp4" if args.preview else "reel.mp4"), size=size))


def _audition(args) -> None:
    from .audition import run

    only = set(args.only.split(",")) if args.only else None
    run(args.spec, only=only, dry=args.dry)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ytgen")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("say", help="speak one passage")
    s.add_argument("text")
    s.add_argument("-v", "--voice", default=DEFAULT_VOICE)
    s.add_argument("-o", "--out", default="build/say/say.wav")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--device", default=None, help="cpu (default) or cuda")
    s.set_defaults(func=_say)

    v = sub.add_parser("voices", help="list voices, or --sample some at -20 LUFS")
    v.add_argument("--sample", nargs="*", metavar="VOICE")
    v.add_argument("--text", default=SAMPLE_TEXT)
    v.set_defaults(func=_voices)

    b = sub.add_parser("build", help="build an episode")
    b.add_argument("episode")
    b.add_argument("--upto", default="assemble", choices=["narrate", "visuals", "assemble"])
    b.add_argument("--preview", action="store_true", help="half size, in build/<slug>_preview/")
    b.add_argument("--scenes", help="re-render only these scenes' clips (comma-separated ids)")
    b.set_defaults(func=_build)

    n = sub.add_parser("note", help="the character: design sheets, a motion test reel")
    n.add_argument("what", choices=["sheets", "reel"])
    n.add_argument("--preview", action="store_true", help="the reel at half size")
    n.set_defaults(func=_note)

    a = sub.add_parser("audition", help="one dialogue in several voices, side by side")
    a.add_argument("spec", help="an audition.yaml, or the episode folder that holds one")
    a.add_argument("--only", help="just these takes (comma-separated)")
    a.add_argument("--dry", action="store_true", help="list what would run; load no model")
    a.set_defaults(func=_audition)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
