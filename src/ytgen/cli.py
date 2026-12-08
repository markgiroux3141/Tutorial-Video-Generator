"""ytgen command line.

ytgen say "Text to speak" [-v bm_george] [-o out.wav]   one line of narration (+ word timings)
ytgen voices                                            the English voices wired up
ytgen build episodes/hello [--upto narrate|visuals]     build an episode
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

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
