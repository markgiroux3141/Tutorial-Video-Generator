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
  learns along with the viewer). The design is out to another model:
  [handoffs/NOTE_CHARACTER_DESIGN.md](handoffs/NOTE_CHARACTER_DESIGN.md). Then: C1 the rig in Manim
  (poses as parameters, look-at, blinks, lip sync from Kokoro's phoneme timings), C2 the script
  format (dialogue with inline cues `{look: reed.tip}{pose: confused}`, a second voice, speech
  bubbles), C3 the character as a transparent overlay over any scene, with scenes exporting named
  anchors to look at or point to, C4 the reed episode rewritten in the friendly style.
- **Captions:** the user found them over the diagrams. Don't embed a default subtitle track in the
  MP4 (YouTube gets the .srt as a separate upload, viewer-toggled), and keep a safe zone: the
  bottom ~15% of every scene holds nothing essential.
- **Y4, scripts.** Claude drafts `episode.yaml` from Tutti's docs and reports; each scene has
  `sources:`; the description and on-screen citations are generated from them. The user edits
  the script before anything renders.
- **Y5, review and publish.** `--preview` (960x540, fast preset) for review; thumbnail; upload
  through the YouTube Data API as private (needs an OAuth client the user creates).
- **Y6, voice.** A pronunciation lexicon (misaki takes inline phonemes: `[Helmholtz](/.../)`),
  GPU synthesis, caption line-break balancing (prefer commas; don't strand "and the").
  Optional: a cloned narrator. Check licences first (provisional: model knowledge, unverified:
  Coqui XTTS-v2 non-commercial (CPML), F5-TTS's weights CC-BY-NC, Chatterbox MIT).

## Open questions for the user

- Which real-recording references may appear in monetized videos: TinySOL is CC-BY 4.0 (credit);
  Iowa MIS, Philharmonia and URMP terms to be checked before use.
- The first real episode (suggested: the clarinet reed, Tutti's most complete instrument).
