# ytgen plan

Goal: tutorials about Tutti's physically modelled instruments, generated from code. The visuals
play back the simulation's own state (the reed's opening, the bore's pressure, the string's
shape) in sync with what is heard, and a local TTS narrates a script that cites its sources.

## Status (2026-12-08)

**Y0, the skeleton: done.** `episodes/hello` builds end to end: Kokoro narration with word
timings (seeded, bit-identical reruns), whole-frame timeline, beats anchored to spoken phrases,
exact captions (SRT, embedded as mov_text), YouTube chapters, a -14 LUFS / -1 dB master
(ffmpeg `alimiter`), still cards (title, text, blank), concatenation and mux. Fast tests pass.

Measured on the shared CPU (4 threads, other jobs running): model load ~50 s, synthesis ~1x real
time; a cached rebuild of the 17 s smoke test ~15 s, mostly x264 encoding the stills.

**The reed demo (`episodes/reed`, 2026-12-08): Y1-Y3's first pieces.** Four kinds of visual in
one episode on how Tutti simulates the clarinet reed:
- Manim, timed to words: the valve (`ReedValve`), the equations with sourced values
  (`ReedEquations`), the bore's grid and a reflecting pulse, labelled a sketch (`BoreSketch`);
- data scenes from Tutti's own run (`probes/clarinet_note.py`: written G3, mf, through the
  clarinet's engine unchanged): the reed's characteristic with the operating point slowed 400x
  (`reed_phase`), and an oscilloscope of breath, mouthpiece pressure and slit with a reed glyph
  (`reed_scope`);
- a sound insert: the same run's radiated sound at real speed after the narration;
- cards for the title and the sources.
On the loaded CPU, matplotlib frames ~0.3 s at 960x540, Manim ~5 frames/s: a preview of the
~2.5 min episode is ~20 min of mostly single-core work.

**The oboe's keys (`episodes/oboe_keys`, 2026-12-08): a passage with the instrument's state.**
No narration; one Cairo data scene (`visuals/oboe_keys.py`) over the passage's own sound.
`probes/oboe_passage.py` plays K. 314 bars 39-47 exactly as Tutti's own script does (its sound
equals Tutti's take-2 WAV, the difference 149 dB down) and keeps the state: the 16 controls and
the 21 holes' heights (1 kHz), breath, tongue, the reed's opening, the pitch. The pressure along
the bore is not the engine's output: the probe solves the engine's tube as a linear system at
the measured pitch (checked against `oboe_design.input_impedance` to 1e-6) and carries the
mouthpiece's first three harmonics along it; the scene shows it slowed to 1.5 cycles a second.
On screen: buttons for the controls with their links to the holes, pads and fingertips at their
simulated heights, the wave in the bore, the reed's slit end on, the notes with the sounding
pitch, breath and reed lanes. A diagram where it says so: widths 2x, every hole on top, the
wall's thickness drawn, buttons instead of levers. ~35 s to build at 1080p (20 s of video).
Open, for the user's eye: the look; narration or the character over it; other passages
(`args: {passage, seed}`), other instruments (the clarinet has the same controls and holes).

What the probe can't show: the bore's pressure along its length (`air.simulate` returns only the
mouthpiece, the reed and the radiated sound). That needs a state dump in Tutti's engine: a
change in Tutti, the user's call (and `air.py` is cache-keyed: editing it re-fits).

## Milestones

- **Y1, Manim scenes.** Done for the reed: `kind: manim`, `BeatScene.at(beat)`, clips fitted to
  exact frames. Next: a shared library of parts (reed, bore, hole, bell) reused across episodes.
- **Y2, the Tutti bridge.** Done for probes that call Tutti's public functions (`tutti.py`,
  `probes/`). Open: state dumps inside the engines (bore field, string shape) for the user's
  call; renders of Tutti's phrases and pieces as inserts (same mechanism).
- **Y3, data scenes** (`FramePipe`). Done: characteristic + operating point, slowed scope,
  real-speed waveform. Next: scrolling spectrogram, sim-vs-real A/B split, slow motion with the
  audio octaves down. GPU (moderngl) only where matplotlib is too slow, CPU path as reference.
- **C, the character** (the user, 2026-12-08: friendlier, 3Blue1Brown-like; a musical note that
  learns along with the viewer). Brief: [handoffs/NOTE_CHARACTER_DESIGN.md](handoffs/NOTE_CHARACTER_DESIGN.md).
  Designed and built here the same day, not by another model: [CHARACTER.md](CHARACTER.md).
  - C1, the rig: done (`character/`). Poses as numbers on one rig, look-at, blinks, the hop, lip
    sync from Kokoro's phoneme durations, the stem and flag on springs. Drawn with Cairo, not as
    a Manim object, so that C3 works over every kind of scene.
  - C2, the script format: done but for speech bubbles. `script:` dialogues, the note's own
    voice, cues inline in the text or in a `note:` list.
  - C3, the overlay: done. Laid over each scene's finished clip; scenes name anchors (fixed
    places; anchors that move with an animation are not built).
  - C4, the reed episode in the friendly style: open. `episodes/note_demo` is its opening
    (the brief's storyboard, 30 s).
  - **Awaiting the user:** the look and the motion by eye (`ytgen note sheets`, `note reel`, the
    demo), the name (Quaver, provisional), the voice (`bf_emma`, provisional).
- **Captions:** the user found them over the diagrams. Done 2026-12-08: the MP4 carries no
  subtitle track, the .srt sits beside it (embedded, it also cut every episode at its last
  caption, losing the closing pause). Still to keep: the safe zone, the bottom ~15% of every
  scene holds nothing essential (the character stands on top of it).
- **Y4, scripts.** Claude drafts `episode.yaml` from Tutti's docs and reports; each scene has
  `sources:`; the description and on-screen citations are generated from them. The user edits
  the script before anything renders.
- **Y5, review and publish.** `--preview` (960x540, fast preset) for review; thumbnail; upload
  through the YouTube Data API as private (needs an OAuth client the user creates).
- **Y6a, a voice that can be directed** (the user, 2026-12-08: the dialogue sounds awkward,
  questions without a rise, answers without a natural pause). Measured: every question of the
  demo falls in pitch in Kokoro (all three voices tried), its sentences follow each other in
  0.04-0.11 s, and each turn waits the same ~1.1 s. Kokoro has no control for any of it.
  - Set up 2026-12-08: Qwen3-TTS (the user's pick; Apache-2.0, local) in `engines/qwen/`, and
    `ytgen audition episodes/note_demo`: the demo's five lines as Kokoro today, Kokoro with
    scripted pauses, Qwen's preset speakers with and without directions (and a re-roll), voices
    described in words, and those voices cloned. The page: `build/audition/note_demo/index.html`.
  - Heard 2026-12-08 (the user): "very very good, way better than our other tts". The preset
    speakers stay one voice across lines and seeds; a described voice is a new one each time;
    a strong direction made the narrator laugh (too much).
  - Built the same day, so the demo could be rendered with it: `tts: qwen` as a narration
    backend. Words' times by forced alignment with the known text (wav2vec 2.0,
    `engines/qwen/align.py`), the lip sync's phonemes from Kokoro's text-to-phoneme step spread
    evenly over each word, `say:` / `seed:` / `pause:` beside each line of a script.
    `episodes/note_demo_qwen` is the demo in Ryan's and Aiden's voices.
  - **Decided 2026-12-08 (the user, after the demo in its voices): Qwen is the way to go.** New
    episodes are written for it. Next: choose the voices (then make Qwen the default and
    retire `episodes/note_demo`, kept until then as the audition's Kokoro reference), and the
    reed episode in the friendly style with it (C4).
  - Open: the voices' identity (Ryan and Aiden are both men and close in pitch; a described
    voice, cloned, would be the note's own, but the clone model takes no direction), pauses
    inside a line, phoneme times finer than a word, the reed episode's long narration through
    Qwen (about 3x real time on the GPU).
- **Y6, voice.** A pronunciation lexicon (misaki takes inline phonemes: `[Helmholtz](/.../)`),
  GPU synthesis, caption line-break balancing (prefer commas; don't strand "and the").
  Optional: a cloned narrator. Check licences first (provisional: model knowledge, unverified:
  Coqui XTTS-v2 non-commercial (CPML), F5-TTS's weights CC-BY-NC, Chatterbox MIT).

## Open questions for the user

- Which real-recording references may appear in monetized videos: TinySOL is CC-BY 4.0 (credit);
  Iowa MIS, Philharmonia and URMP terms to be checked before use.
- The first real episode (suggested: the clarinet reed, Tutti's most complete instrument).
