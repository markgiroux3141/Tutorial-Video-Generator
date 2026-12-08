# CLAUDE.md

ytgen: narrated, animated YouTube tutorials about Tutti (`D:\Claude Code Projects\Tutti Physics
Based Instruments`), built as code. An episode is a YAML file (`episodes/<slug>/episode.yaml`);
`ytgen build` turns it into an MP4 with narration, captions and chapters. The plan and its
milestones: [docs/PLAN.md](docs/PLAN.md). The voice is Qwen3-TTS (the user, 2026-12-08: "Qwen is the
way to go for sure"): new episodes set `tts: qwen`. Which voices is still open (Ryan and Aiden,
its English presets, stand in). The episodes made before it (hello, reed, note_demo) are Kokoro's,
narrator `bm_george`; Kokoro stays the code's default until the voices are chosen.

## Layout

- `src/ytgen/tts/`: narration backends. `kokoro_tts.py` (Kokoro-82M, local, Apache-2.0) returns
  audio plus per-word timings; the timings drive captions and scene beats.
- `src/ytgen/tts/qwen.py` + `engines/qwen/`: Qwen3-TTS (Apache-2.0), a voice that takes a
  plain-language direction per line (Kokoro takes none): `tts: qwen` in an episode, with
  `say:` / `seed:` / `pause:` beside each line (`episode.py`'s docstring;
  `episodes/note_demo_qwen`). It pins another transformers, so it has its own environment
  (`engines/qwen/.venv`) and ytgen runs its scripts there as subprocesses, like probes:
  `worker.py` (the voice, GPU), `align.py` (each word's time by forced alignment with the
  known text, CPU), `hear.py` (Whisper: what a clip says, a screen). The lip sync's phonemes
  come from Kokoro's text-to-phoneme step, spread over each aligned word.
- `src/ytgen/audition.py`, `sampler.py`: voices side by side on one page
  (`episodes/<slug>/audition.yaml`: a dialogue in several takes; `intonation.yaml`: single
  lines by theme), with screens for the ear: a question's end pitch, the pace (a laugh or a
  drawn-out word shows as slow).
- `src/ytgen/episode.py`: the episode spec (assets, scenes, beats, sound inserts). `build.py`:
  assets -> narrate -> timeline -> soundtrack + captions + chapters -> visuals -> mux.
  `cache.py`: content-addressed cache under `build/cache/`.
- `src/ytgen/tutti.py` + `probes/`: probes are scripts run by **Tutti's** python (its `.venv`,
  never `uv run`, which could rebuild Tutti's Rust engines under another session). They import
  tutti, run its engines unchanged and write an npz; cached on probe source + args + Tutti's
  commit and diff. ytgen never imports tutti (the stacks are pinned differently).
- `src/ytgen/visuals/`: one renderer per visual `kind`, each makes a clip of an exact frame count:
  cards (matplotlib stills), `manim` (`manim_scene.BeatScene`: `self.at("beat")` waits for the
  narrator's word), data scenes (`reed_data.py`: matplotlib frames into `video.FramePipe`;
  `oboe_keys.py`: Cairo frames, the oboe playing a passage from `probes/oboe_passage.py`).
- `src/ytgen/scenes/`: Manim scene classes by topic (`reed.py`, `opening.py`).
- `src/ytgen/character/`: the note, the channel's character ([docs/CHARACTER.md](docs/CHARACTER.md)):
  a parametric rig drawn with Cairo and laid over each scene's finished clip
  (`clips/<scene>.note.mp4`), so it never makes a scene re-render. Scenes may be dialogues
  (`script:`, a second voice) and carry its cues (`{pose: curious, look: reed}` inline, or a
  `note:` list). Its look, name (Quaver, provisional) and voice (`bf_emma`, provisional) await
  the user.
- `src/ytgen/audio.py`: loudness (BS.1770 via pyloudnorm), resampling, sound inserts.
- `build/` is rebuildable and ignored. Clips are re-rendered only when their key moves (spec,
  timing, size, the visuals' code, assets).

## Commands

```sh
uv sync
uv run ytgen build episodes/reed --preview           # half size, build/reed_preview/
uv run ytgen build episodes/reed --upto visuals --scenes valve   # iterate on one scene
uv run ytgen say "Some text" -o build/say/x.wav
uv run ytgen voices [--sample bm_george af_heart]   # samples at -20 LUFS in build/voices/
uv run ytgen note sheets                     # the character's design sheets, build/note/
uv run ytgen note reel --preview             # its motion test reel (silent)
uv run ytgen build episodes/note_demo --preview      # the character in a dialogue scene
uv sync --project engines/qwen               # once: Qwen3-TTS's own environment
uv run ytgen audition episodes/note_demo --dry   # what a voice audition would run
uv run ytgen audition episodes/note_demo     # GPU for the Qwen takes: ask first
uv run ytgen audition episodes/note_demo/intonation.yaml   # single lines by theme
uv run ytgen build episodes/note_demo_qwen --preview       # the demo in Qwen's voices
uv run pytest -m "not tts"                   # fast; -m tts runs the model (~1 min, CPU)
uv run ruff check . && uv run ruff format --check .
```

- `HF_HUB_OFFLINE=1` once the model and voices are downloaded (`D:\hf-cache`).
- `YTGEN_TTS_DEVICE=cuda` / `YTGEN_TTS_THREADS=n`: defaults are cpu / 4 threads, to share the
  machine with Tutti's renders. The device is in the TTS cache key (cpu and cuda differ in the
  last bits).
- `YTGEN_TUTTI`: Tutti's checkout (default the path above).
- The shell may carry Tutti's `VIRTUAL_ENV`; uv warns and uses this repo's `.venv`. Harmless.
- Editing `pyproject.toml` makes the next `uv run` re-sync, which fails while a build holds
  `ytgen.exe`: use `uv run --no-sync` until it ends.

## Rules (inherited from Tutti)

- **Never present invented values as data.** Every claim in a script carries a source (paper,
  repo report, `web: <url>`, or `provisional: ...`); the video's description lists them. Check
  narration against the probe's data before rendering (the reed demo first said the slit "slams
  shut"; the data said it never does).
- **Schematics say so on screen** ("a sketch", "drawn 15x larger"); data scenes plot only probe
  data or Tutti's equations on the probe's constants.
- **Reproducible:** every output comes from (episode, code, seed). Kokoro's vocoder draws noise,
  so synthesis seeds torch; same inputs give identical samples (tested).
- **Loudness lies:** narration and each sound insert are matched at -20 LUFS; the finished mix is
  mastered to -14 LUFS, peaks under -1 dB (`audio.py`).
- **Compute:** Tutti renders often saturate the machine. Ask before anything heavy (full-size
  renders of long episodes, full-episode GPU TTS, Blender); previews and short checks are fine.
- **Publishing is the user's:** uploads go up private; the user publishes.
- LF line endings (`.gitattributes`); `encoding="utf-8", newline="\n"` in every write.
- Write patch scripts with the Write tool, not Bash heredocs (the shell eats `\n` and `\\`).

## Gotchas

- Every clip's key holds the probe assets' paths, and a probe's path moves with Tutti's commit
  and diff: any change to Tutti's code re-renders every clip of an episode that has a probe
  (the reed preview, ~20 min), cards included.
- `video.py`, `visuals/__init__.py` and `visuals/theme.py` are in every clip's key: editing
  them re-renders everything.
- Qwen3-TTS: the three 1.7B models are in `D:\hf-cache` (13.6 GB; the 0.6B ones ignore
  directions). The worker loads one at a time on the GPU. Its import prints that SoX and
  flash-attn are missing: neither is needed (SoX serves the 25 Hz tokenizer only). It samples
  (temperature 0.9): the worker seeds torch per clip, and a clip's key holds the seed.
- Directing Qwen: strong mood words are acted out in full ("Delighted ... playful" gave a
  five-second laugh and a voice three semitones higher): ask for less than you want. A
  described voice (VoiceDesign) is a new voice at every line; an identity is a preset
  speaker, or one described clip cloned (the audition's `designed_cloned`).
- A script in the scratchpad named like a library module (`segments.py`) shadows it when
  run from there: phonemizer imports `segments`.
- The MP4 carries no subtitle track: `<slug>.srt` sits beside it for YouTube.
