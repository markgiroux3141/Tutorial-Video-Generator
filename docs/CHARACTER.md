# The character: a note that learns along with the viewer

A jade eighth note with a face. It stands in a corner over the scenes, looks at what the narrator
is talking about, asks the viewer's questions in its own voice, and hops when it gets it. The
brief it answers: [handoffs/NOTE_CHARACTER_DESIGN.md](handoffs/NOTE_CHARACTER_DESIGN.md). The
design and the build are one thing here: the rig in `src/ytgen/character/` is the design, and the
sheets are drawn from it.

```sh
uv run ytgen note sheets             # build/note/design.png, poses.png, mouths.png
uv run ytgen note reel --preview     # build/note/reel_preview.mp4: the motion, silent, 43 s
uv run ytgen build episodes/note_demo --preview    # the brief's opening, as a dialogue (30 s)
```

## Status (2026-12-08)

Built: the rig, 13 poses, 10 mouth shapes, the acting (blends, gaze, pointing, blinks, breath,
hop, walk, lip sync, follow-through), dialogue scenes with a second voice, cues in the script,
the overlay over any scene. `episodes/note_demo` plays the brief's storyboard end to end.

**Awaiting the user's eye and ear** (nothing below is settled until then):
- the look (`build/note/*.png`) and the motion (the reel, the demo);
- the name. Proposals: **Quaver** (the British word for an eighth note, and what a reed does;
  the family would be Minim, Crotchet, Semi), Croma (the Italian), Tick, Flick. The demo uses
  Quaver, provisionally;
- the voice. The demo uses Kokoro's `bf_emma`, provisionally (British, like the narrator;
  `uv run ytgen voices --sample bf_emma af_heart af_bella` to compare).

Not built: speech bubbles, the family of side characters, anchors that move with a scene's
animation (they are fixed places for now), the reed episode rewritten in this style (C4).

## The look

- **An eighth note.** The head is the body and the face: an ellipse leaning 17 degrees, as a
  printed note head does. The stem rises from its right side with the flag at the top; they are
  its antenna (perked when curious, drooping when confused, flicking on an "aha").
- **Jade** (`#5fd0a4`, shade `#2f8f6e`): the one hue the diagrams' palette leaves free, so the
  character never reads as physics. Dark ink (`#12332a`) for the brows and the mouth's line.
- **Face:** two tall white eyes, apart, with large pupils and a glint; brows that float above
  them; a mouth that goes from a line to a lens to an oval, with teeth and a tongue.
- **Limbs:** noodle arms with mitten hands (one finger comes out to point), short legs and feet,
  so it stands on the captions' band, hops, and walks.
- **Only primitives:** ellipses, strokes and a few cubic paths, flat fills, one darker tone. One
  unit is the standing height; every stroke width is a fraction of it (`rig.py`'s constants).
- It never mirrors: a note with its stem up has the stem on the right. It turns by sliding its
  face and eyes.

Every pose is the same rig with other numbers (`rig.Pose`, 35 of them), so any two blend.

## Writing it into an episode

```yaml
character: {name: Quaver, voice: bf_emma, home: [0.13, 0.835], height: 0.30}
scenes:
  - id: puzzle
    visual: {kind: manim, scene: "ytgen.scenes.opening:Opening"}
    note:                                  # on screen in this scene; cues timed by `at`
      - {at: start, enter: true, pose: listening, look: tip}
    script:                                # a dialogue instead of `narration:`
      - narrator: So where does {pose: thinking} the wobble come from?
      - note: "{pose: peer, look: reed, point: reed} The reed? It vibrates, right?"
```

- **Where it stands:** `home` is where its feet are, as fractions of the frame (x right, y
  down); `height` is its height as a fraction of the frame's. The default is the right corner,
  standing on the captions' band (the bottom 15 % of the frame).
- **When it is there:** in every scene that has a `note:` list (empty will do), a line of its
  own, or an inline cue. One performance runs through the whole episode, so it carries on across
  cuts between such scenes.
- **Inline cues** sit in braces in the spoken text, the narrator's or its own, and land on the
  word after them. **Listed cues** (`note:`) take `at`: a beat's name, seconds from the scene's
  start, `start` or `end`; `shift` moves one by seconds.
- **Its lines** are spoken by its voice; its mouth follows that voice's phonemes. Each speaker is
  matched at -20 LUFS on its own before the mix.

| Cue | What it does |
| --- | --- |
| `pose: curious` | blend to a pose (0.4 s); `with: {lean: -0.1}` adjusts it |
| `look: reed` | look at an anchor, `[x, y]`, `viewer`, or `free` (the pose's own gaze). With a pose in the same cue, the eyes go 0.1 s first |
| `point: reed` | point at an anchor or `[x, y]` with the nearer hand; `for: 1.8` seconds; `hand: l` or `r` |
| `hop: true` | a hop (or its height, in its own heights; 0.14 by default) |
| `move: 0.3` | walk to x (a frame fraction, an anchor, or `home`); `dur` seconds |
| `place: 0.3` | be there at once |
| `enter`, `leave`, `blink` | rise into the frame, sink out of it, blink now |

Poses: `neutral`, `curious`, `peer`, `confused`, `thinking`, `aha`, `happy`, `surprised`,
`point_left`, `point_right`, `shrug`, `talking`, `listening` (`character/poses.py`).

**Anchors** are named places of the picture. A scene lists them (`anchors: {reed: [0.22, 0.34]}`,
frame fractions), and a Manim scene class may declare `ANCHORS = {"reed": (x, y)}` in Manim's
units, next to the geometry they name (`scenes/opening.py`).

## The motion (30 fps)

- **Pose change:** 12 frames, ease in-out. The eyes arrive first: 6 frames, ease-out.
- **Eyes:** the pupils travel 80 % of the way to the eye's rim toward the target; the face slides
  the same way (a small turn of the head) and the head tilts 2 degrees.
- **Blink:** 2 frames closing, 1 shut, 3 opening; every 2.2 to 5.5 s, drawn from the episode's
  seed, sometimes double, and on any large jump of the eyes.
- **Idle:** a 1 % squash and stretch every 3.6 s; the hands and the flag drift a little.
- **Hop:** 4 frames of crouch, 2 of push, 11 in the air, a landing squash that rings out.
- **Follow-through:** the stem (3.1 Hz, damping 0.26) and the flag (2.3 Hz, 0.20) are springs
  driven by the head's accelerations, aiming at the pose's own angles: they lag every move,
  overshoot every pose change, and the flag flicks on a hop.
- **Lip sync:** each phoneme of the voice maps to one of six mouth shapes plus a half-open one
  (`lipsync.py`; diphthongs glide through two); the mouth leads the sound by 35 ms and takes
  85 ms to change, so fast consonants undershoot as real mouths do. The phonemes' times are
  Kokoro's own predicted durations (`tts/kokoro_tts.py`), the same numbers its word timings
  come from.

These values are `design: by eye`; none is a measurement.

## How it is drawn

`rig.build(pose)` returns vector shapes; `draw.py` paints them with Cairo, the rasterizer Manim
itself uses. The character is not a Manim object: `build.py` lays it over each scene's finished
clip (`clips/<scene>.note.mp4`), so it works the same over Manim scenes, matplotlib data scenes
and cards, never forces a scene to re-render, and is cheap (the 1290-frame reel at 960x540 takes
17 s, drawing and encoding, on the shared CPU). Only the box it
touches in a scene is drawn and composited. An overlay is redone when its poses or the drawing
code change (`render.stills_key`).

| File | Holds |
| --- | --- |
| `character/rig.py` | proportions, colours, `Pose`, `build(pose)`, `reach` (pointing) |
| `character/poses.py` | the named poses and mouth shapes |
| `character/motion.py` | `Performance`: cues on a clock to one pose a frame |
| `character/lipsync.py` | phonemes to mouth shapes |
| `character/script.py` | an episode's cues and anchors to a `Performance` |
| `character/render.py` | frames over a clip (ffmpeg), or alone |
| `character/sheet.py`, `reel.py` | the design sheets and the test reel |
