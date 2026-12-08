# CLAUDE.md

ytgen: narrated, animated YouTube tutorials about Tutti (`D:\Claude Code Projects\Tutti Physics
Based Instruments`), built as code. An episode is a YAML file (`episodes/<slug>/episode.yaml`);
`ytgen build` turns it into an MP4 with narration, captions and chapters. The plan and its
milestones: [docs/PLAN.md](docs/PLAN.md). The narrator is Kokoro's `bm_george` (the user's choice).

## Layout

- `src/ytgen/tts/`: narration backends. `kokoro_tts.py` (Kokoro-82M, local, Apache-2.0) returns
  audio plus per-word timings; the timings drive captions and scene beats.
- `src/ytgen/episode.py`: the episode spec (assets, scenes, beats, sound inserts). `build.py`:
  assets -> narrate -> timeline -> soundtrack + captions + chapters -> visuals -> mux.
  `cache.py`: content-addressed cache under `build/cache/`.
- `src/ytgen/tutti.py` + `probes/`: probes are scripts run by **Tutti's** python (its `.venv`,
  never `uv run`, which could rebuild Tutti's Rust engines under another session). They import
  tutti, run its engines unchanged and write an npz; cached on probe source + args + Tutti's
  commit and diff. ytgen never imports tutti (the stacks are pinned differently).
- `src/ytgen/visuals/`: one renderer per visual `kind`, each makes a clip of an exact frame count:
  cards (matplotlib stills), `manim` (`manim_scene.BeatScene`: `self.at("beat")` waits for the
  narrator's word), data scenes (`reed_data.py`: matplotlib frames into `video.FramePipe`).
- `src/ytgen/scenes/`: Manim scene classes by topic (`reed.py`).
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
