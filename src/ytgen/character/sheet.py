"""The character's design sheets, drawn from the rig itself (so they can't drift from it).

    ytgen note sheets          -> build/note/{design,poses,mouths}.png

- design: the neutral pose with its construction (the parts pulled out, proportions, colours,
  stroke widths) and the same character at its working sizes;
- poses: every named pose;
- mouths: the lip-sync shapes and the two mouth expressions.
"""

from __future__ import annotations

import math
from pathlib import Path

import cairo

from ..visuals import theme
from . import draw, poses, rig


def text(ctx, s: str, x: float, y: float, size: float, color: str = theme.FG, bold=False, anchor="l"):  # fmt: skip
    ctx.select_font_face(
        theme.font_family(),
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if anchor == "c":
        x -= ext.width / 2 + ext.x_bearing
    elif anchor == "r":
        x -= ext.width + ext.x_bearing
    ctx.set_source_rgb(*draw.rgb(color))
    ctx.move_to(x, y)
    ctx.show_text(s)


def line(ctx, x0, y0, x1, y1, color=theme.MUTED, width=1.5, dash=None):
    ctx.save()
    ctx.set_source_rgb(*draw.rgb(color))
    ctx.set_line_width(width)
    if dash:
        ctx.set_dash(dash)
    ctx.move_to(x0, y0)
    ctx.line_to(x1, y1)
    ctx.stroke()
    ctx.restore()


def grid(names: list[tuple[str, rig.Pose]], cols: int, cell=(500, 500), title="") -> cairo.ImageSurface:  # fmt: skip
    rows = -(-len(names) // cols)
    w, h = cols * cell[0] + 40, rows * cell[1] + (110 if title else 40)
    surf, ctx = draw.surface((w, h), theme.BG)
    top = 90 if title else 20
    if title:
        text(ctx, title, 40, 62, 40, theme.FG, bold=True)
    scale = cell[1] * 0.66
    for i, (name, pose) in enumerate(names):
        cx = 20 + (i % cols + 0.5) * cell[0]
        ground = top + (i // cols + 1) * cell[1] - 70
        line(ctx, cx - 0.42 * cell[0], ground + 2, cx + 0.42 * cell[0], ground + 2, "#262b34", 2)
        draw.paint(ctx, rig.build(pose), cx - 0.02 * scale, ground, scale)
        text(ctx, name, cx, ground + 44, 26, theme.MUTED, anchor="c")
    return surf


def pose_sheet(out: Path) -> Path:
    names = [(n, poses.pose(n)) for n in poses.POSES]
    return _save(grid(names, 4, title="Poses and expressions: one rig, one set of numbers each"), out)  # fmt: skip


def mouth_sheet(out: Path) -> Path:
    labels = {
        "closed": "closed  (M, B, P)", "open": "open  (A)", "wide": "wide  (E, I)",
        "round": "round  (O)", "small": "small round  (U, W)", "fv": "teeth on lip  (F, V)",
        "smile": "smile", "oh": "surprise", "rest": "at rest", "mid": "half open  (t, d, n, s, the schwa)",
    }  # fmt: skip
    cols, cell = 5, (330, 300)
    w, h = cols * cell[0] + 40, 2 * cell[1] + 110
    surf, ctx = draw.surface((w, h), theme.BG)
    text(ctx, "Mouth shapes: six for lip sync, two expressions, two helpers", 40, 62, 40, bold=True)
    scale = 560
    for i, name in enumerate(poses.MOUTHS):
        cx = 20 + (i % cols + 0.5) * cell[0]
        cy = 90 + (i // cols) * cell[1] + 130
        # The head only, cropped to the cell: clip, then paint the whole character behind it.
        ctx.save()
        ctx.rectangle(cx - cell[0] / 2 + 8, cy - 125, cell[0] - 16, 235)
        ctx.clip()
        pose = poses.NEUTRAL.but(**poses.mouth(name))
        centre = rig.frame(pose).centre
        draw.paint(
            ctx, rig.build(pose), cx - centre[0] * scale, cy + (centre[1] - 0.03) * scale, scale
        )
        ctx.restore()
        text(ctx, labels[name], cx, cy + 142, 23, theme.MUTED, anchor="c")
    return _save(surf, out)


def design_sheet(out: Path) -> Path:
    w, h = 1920, 1530
    surf, ctx = draw.surface((w, h), theme.BG)
    text(ctx, "The note: construction", 60, 80, 44, bold=True)
    text(ctx, "an eighth note: the head is the body and the face, the stem and flag are its antenna",
         60, 122, 24, theme.MUTED)  # fmt: skip
    s, x0, ground = 600, 400, 860
    pose = poses.NEUTRAL
    shapes = rig.build(pose)
    draw.paint(ctx, shapes, x0, ground, s)
    f = rig.frame(pose)

    def at(p):  # character space -> the sheet
        return x0 + p[0] * s, ground - p[1] * s

    # Height marks: 1.0 is the ground to the top of the stem.
    top = f.stem_tip[1] + rig.STEM_W / 2
    for y in (ground, ground - top * s):
        line(ctx, 70, y, 740, y, theme.MUTED, 1.5, [6, 6])
    line(ctx, 84, ground, 84, ground - top * s, theme.MUTED, 1.5)
    text(ctx, "1.00", 96, ground - 0.5 * top * s, 24, theme.MUTED)
    slant = round(math.degrees(rig.HEAD_SLANT))
    notes = [
        (f.stem_tip + (0.13, -0.10), "flag: one closed path of two cubics; it swings about the stem's tip"),
        (f.stem_base + (0.01, 0.36), f"stem: an arc of constant curl, {rig.STEM_W:.3f} wide, {rig.STEM_LEN:.3f} long"),
        (f.centre + (0.22, 0.13), f"head: an ellipse {2 * rig.HEAD_A:.2f} x {2 * rig.HEAD_B:.2f}, leaning {slant} deg, a darker underside"),
        (f.eye_r + (0.06, 0.0), f"eyes: ellipses {2 * rig.EYE_RX:.2f} x {2 * rig.EYE_RY:.2f}, pupil r {rig.PUPIL_R:.3f}; the lids are clipped to the eye"),
        (rig.apply(f.face, (0.05, rig.MOUTH_Y)), "mouth: four cubics, from a lens to an oval; teeth and tongue clipped inside"),
        (f.shoulder_r + (0.09, -0.11), f"arms: two bones {rig.ARM[0]:.3f} + {rig.ARM[1]:.3f} drawn as one curve; mitten r {rig.HAND_R:.3f}"),
        (rig.apply(f.head, rig.HIP_R) + (0.03, -0.08), f"legs {rig.LEG:.3f} long; feet ellipses {2 * rig.FOOT[0]:.2f} x {2 * rig.FOOT[1]:.2f}"),
    ]  # fmt: skip
    for i, (src, note) in enumerate(notes):
        ax, ay = at(src)
        bx, by = 880, 250 + 66 * i
        line(ctx, ax, ay, bx - 12, by - 8, theme.MUTED, 1.5)
        text(ctx, note, bx, by, 23)
    # Colours and strokes.
    x, y = 880, 760
    text(ctx, "Colours", x, y, 28, bold=True)
    swatches = [("body", rig.BODY), ("shade, outlines", rig.SHADE), ("ink: brows, lines", rig.INK),
                ("eyes, teeth", rig.EYE), ("pupils", rig.PUPIL), ("mouth", rig.MOUTH), ("tongue", rig.TONGUE)]  # fmt: skip
    for i, (name, color) in enumerate(swatches):
        sx, sy = x + (i % 4) * 250, y + 26 + (i // 4) * 78
        ctx.rectangle(sx, sy, 44, 44)
        ctx.set_source_rgb(*draw.rgb(color))
        ctx.fill_preserve()
        ctx.set_source_rgb(*draw.rgb(theme.MUTED))
        ctx.set_line_width(1)
        ctx.stroke()
        text(ctx, color, sx + 56, sy + 20, 20)
        text(ctx, name, sx + 56, sy + 42, 18, theme.MUTED)
    text(ctx, f"Strokes, as fractions of the height: outline {rig.OUTLINE:.3f}, limbs {rig.LIMB_W:.3f}, "
         f"brows {rig.BROW_W:.3f}, mouth 0.017", x, y + 200, 20, theme.MUTED)  # fmt: skip
    # Working sizes.
    line(ctx, 60, 1010, w - 60, 1010, "#262b34", 2)
    text(
        ctx, "At its working sizes, on the frame's background (#0e1116)", 60, 1052, 24, theme.MUTED
    )
    bx = 520
    for px in (400, 300, 260, 200, 130):
        draw.paint(ctx, shapes, bx, 1478, px)
        text(ctx, f"{px} px", bx, 1510, 18, theme.MUTED, anchor="c")
        bx += px * 0.62 + 150
    return _save(surf, out)


def _save(surf: cairo.ImageSurface, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    surf.write_to_png(str(out))
    return out


def all_sheets(out_dir: Path) -> list[Path]:
    return [
        design_sheet(out_dir / "design.png"),
        pose_sheet(out_dir / "poses.png"),
        mouth_sheet(out_dir / "mouths.png"),
    ]
