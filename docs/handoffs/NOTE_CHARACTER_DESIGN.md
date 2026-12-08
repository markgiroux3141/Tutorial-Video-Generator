# Handoff: a musical-note character for an explainer channel

Paste everything below the line into the design model. It is self-contained.

---

## Who you're designing for

We make narrated, animated YouTube explainers about **Tutti**, a project that simulates orchestral
instruments from their physics (a clarinet's reed and air column, a violin's bowed string, a
harp's plucked strings) and plays them with modelled players. Every video is generated from code:
a script becomes narration (a local text-to-speech voice), diagrams and data plots are animated
in **Manim Community Edition** (Python, vector graphics) and **matplotlib**, and ffmpeg assembles
the result.

Our first demo works, but it feels like reading a textbook. We want the warmth of channels like
3Blue1Brown: a narrator who opens with a puzzle and builds intuition, and a small **character on
screen who learns along with the viewer**. The character stands in a corner, looks at the diagrams,
tilts its head, asks the questions the viewer is thinking ("wait, why doesn't the reed just stay
shut?"), and lights up when it gets it.

**The character is a musical note.** Please design it.

## The brief

- **Base shape:** an eighth note. The note head is the body and face (a tilted oval); the stem
  rises from it and the flag sits at the top. The stem and flag are the character's most
  expressive "antenna": they can perk up when curious, droop when confused, wave or flick on an
  "aha", and lag behind the body's moves (follow-through) to make motion feel alive.
- **Face:** on the note head. Big, readable eyes with pupils that can look anywhere (eye-tracking
  objects on screen is the character's main way to show curiosity). Simple brows (optional but
  helpful). A mouth that can lip-sync.
- **Limbs:** simple stick arms with hands that can clearly **point** at a spot on screen, touch the
  chin (thinking), and shrug. Legs or feet are your call (it may hop, stand, or float), as long as
  it can stand in a corner and do a small hop on an "aha".
- **Personality:** curious, a bit cheeky, never silly to the point of undercutting the physics. The
  viewer's stand-in: it asks good questions and is delighted by the answers.
- **Original:** it must not resemble 3Blue1Brown's "Pi creatures" or any existing mascot. Take the
  principle (a minimal shape with expressive eyes), not the look.
- **A family, later (optional idea):** other notes and symbols could become side characters, for
  example a half note (hollow head), a sixteenth note (two flags), a rest. Design the main character
  so the family would be easy.
- **A name:** suggest a few.

## Constraints (these come from how we will build it)

- **Rebuildable from primitives.** We will rebuild your design in Manim code: circles, ellipses,
  rounded rectangles, lines and a few cubic Bézier paths, flat fills with strokes. No textures, no
  painterly shading, no raster effects. At most a simple two-tone (fill + a slightly darker shade).
- **Parametric.** Every pose and expression should be a set of numbers on one rig (head tilt,
  squash/stretch, pupil offset, eyelid openness, brow angles, mouth shape, stem bend, flag angle,
  each arm's hand target, body offset), so we can blend between poses smoothly. No pose should need
  a separately drawn character.
- **Readable small.** It lives in a corner at about 260 to 400 px tall in a 1920x1080 frame, and must
  still read clearly at half that size (our previews are 960x540).
- **Dark background.** The frame's background is `#0e1116`. Our palette:
  - foreground `#e8e6e1`, muted `#8a8f98`
  - brass / highlight `#e0a458`, air / pressure `#5fa8d3`, reed / lips `#c96b6b`,
    lay `#b39ddb`, cane `#d9b56b`
  Pick the character's own colors so it stands apart from the diagrams (which use the accents
  above for physics) while belonging to the same world.
- **Stays out of the way.** The bottom ~15% of the frame is reserved for YouTube's captions and
  progress bar; the character stands just above that band, in a left or right corner, and must not
  cover the diagrams. It may move across the frame on occasion (to point at something), then return.
- **Calm motion.** Animation is "nothing too crazy": an idle breathing bob, natural blinks, eyes that
  track, smooth pose changes, a little squash and stretch, the stem and flag following through.
  No frame-by-frame acting.

## What we need from you

1. **A design sheet:** the character in its neutral pose, with its construction shown (the
   primitives, proportions, colors as hex, stroke widths relative to its height).
2. **Expressions and poses** on the same rig: neutral, curious (head tilt, one brow up, stem perked),
   confused (brows knit, stem droops), thinking (hand to chin, eyes up), "aha" (eyes wide, small
   hop, flag flick), pointing (left and right), shrug, talking, listening.
3. **Six mouth shapes for lip sync** (we time them from the voice's phonemes): closed (M, B, P),
   open (A), wide (E, I), round (O), small round (U, W), teeth on lip (F, V). Plus a smile and a
   small "o" of surprise.
4. **Eyes:** how the pupils move when looking at a target (how far they travel, whether the head
   turns too), and the blink (timing, shape).
5. **Motion notes:** idle loop, blink rhythm, how a pose change should be timed and eased, how the
   stem and flag follow through, the "aha" hop. Short and concrete (frames at 30 fps, easing curves).
6. **A storyboard** (6 to 8 frames) of this opening, with the character's pose in each frame:

   > **Narrator:** Blow into a clarinet and you get a note. But your breath is steady. Nothing in it
   > wobbles a hundred and seventy-five times a second. So where does the wobble come from?
   > **Note** *(peering at the mouthpiece)*: The reed? It vibrates, right?
   > **Narrator:** It does. But the reed's own resonance sits far higher, around sixteen hundred
   > hertz. Something else is setting the beat.
   > **Note** *(slowly turns to look down the tube)*: ...the tube?
   > **Narrator:** The tube. Let's watch the two of them argue.

   The diagram on screen is a clarinet mouthpiece in side view (reed below, mouthpiece above, the
   slit at the tip on the left) with the tube running off to the right.

**Format.** Best for us: **one self-contained HTML file with inline SVG** that draws the character
from a parameter object and animates it: buttons for each pose and expression, the eyes following
the mouse pointer, blinking, a "talk" demo cycling the mouth shapes, the idle loop. Put the rig's
parameters and each pose's values in one clearly labelled JavaScript object so we can port it to
Manim. Alongside it, the design sheet and storyboard as images, and the motion notes as text. If
you can only make images, give us the design sheet, poses, mouth shapes and storyboard as images
plus a written spec with the numbers.
