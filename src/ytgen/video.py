"""ffmpeg: clips, the frame pipe, concatenation and the final mux.

Clips are encoded fast and near-lossless; the final mux encodes the whole once. Scene lengths
are whole frames (the timeline quantizes them), so audio and picture never drift.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

# Clips: fast and near-lossless (re-encoded once at the end). Delivery: YouTube-friendly.
VIDEO_ARGS = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-pix_fmt", "yuv420p"]
FINAL_ARGS = [
    "-c:v",
    "libx264",
    "-preset",
    "medium",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv420p",
    "-g",
    "60",
    "-bf",
    "2",
]
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "320k", "-ar", "48000"]


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg is not on PATH")
    return exe


def _run(args: list[str]) -> None:
    proc = subprocess.run(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{proc.stderr}")


def still_clip(png: Path, n_frames: int, fps: int, out: Path) -> Path:
    """A clip showing one image for exactly `n_frames` frames."""
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(png),
            "-frames:v",
            str(n_frames),
            *VIDEO_ARGS,
            "-r",
            str(fps),
            str(out),
        ]
    )
    return out


def fit_clip(src: Path, n_frames: int, fps: int, out: Path) -> Path:
    """Re-encode `src` to exactly `n_frames` at `fps`: cut, or hold its last frame."""
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},tpad=stop_mode=clone:stop_duration={n_frames / fps + 1:.3f}"
    _run(["-i", str(src), "-vf", vf, "-frames:v", str(n_frames), "-an", *VIDEO_ARGS,
          "-r", str(fps), str(out)])  # fmt: skip
    return out


class FramePipe:
    """Stream RGB frames (H x W x 3 uint8 arrays) into an encoded clip.

    with FramePipe(out, (1920, 1080), 30) as pipe:
        for frame in frames:
            pipe.write(frame)
    """

    def __init__(self, out: Path, size: tuple[int, int], fps: int):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.size, self.out = size, out
        w, h = size
        self.proc = subprocess.Popen(
            [
                ffmpeg(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                *VIDEO_ARGS,
                "-r",
                str(fps),
                str(out),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        w, h = self.size
        if frame.shape != (h, w, 3) or frame.dtype != np.uint8:
            raise ValueError(f"frame must be ({h}, {w}, 3) uint8, got {frame.shape} {frame.dtype}")
        self.proc.stdin.write(frame.tobytes())

    def __enter__(self) -> FramePipe:
        return self

    def __exit__(self, *exc) -> None:
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg frame pipe failed for {self.out}:\n{err}")


def concat_and_mux(clips: list[Path], audio_wav: Path, out: Path, srt: Path | None = None) -> Path:
    """Join the clips (same size and rate), encode once for delivery, lay the soundtrack under
    them, embed soft subtitles."""
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".concat.txt")
    listing.write_text(
        "".join(f"file '{c.resolve().as_posix()}'\n" for c in clips),
        encoding="utf-8",
        newline="\n",
    )
    args = ["-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(audio_wav)]
    maps = ["-map", "0:v", "-map", "1:a"]
    if srt is not None:
        args += ["-i", str(srt)]
        maps += ["-map", "2:s", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"]
    _run(
        [
            *args,
            *maps,
            *FINAL_ARGS,
            *AUDIO_ARGS,
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    listing.unlink()
    return out
