"""The oboe scene: its layout helpers, and a frame drawn from a small made-up take."""

import json

import numpy as np

from ytgen.visuals import oboe_keys


def fake_take(path, seconds=1.0):
    """A take in the probe's format: a 0.6 m cone with three holes, two controls, one note."""
    fs, fs_ctl, fs_wave = 9600, 1000, 60
    n_ctl, n_wave, n_node = int(seconds * fs_ctl), int(seconds * fs_wave), 40
    node_x = np.linspace(0, 0.6, n_node)
    t = np.arange(int(seconds * fs)) / fs
    wave = np.zeros((3, n_wave, n_node), np.complex64)
    wave[0] = 1000.0 * np.cos(np.pi * node_x / 0.6)[None, :]
    meta = {
        "controls": ["L1", "HH", "Bb"],
        "holes": ["1", "16", "16p"],
        "standing": ["O", "O", "P"],
        "links": [["Bb"], ["L1", "HH"], ["L1", "HH"]],
        "kind": {"1": "cap", "16": "cap-hole", "16p": "perforation"},
        "upper_joint_x_m": 0.075,
        "bell_x_m": 0.5,
    }
    pressed = np.zeros((n_ctl, 3), np.float32)
    pressed[:, 0] = 1.0
    np.savez(
        path,
        meta=json.dumps(meta),
        fs=fs,
        fs_ctl=fs_ctl,
        fs_wave=fs_wave,
        seconds=seconds,
        pressed=pressed,
        hole_h_m=np.tile(np.array([3e-3, 0.0, 0.0], np.float32), (n_ctl, 1)),
        hole_open=np.tile(np.array([1.0, 0.0, 0.0], np.float32), (n_ctl, 1)),
        mouth_pa=np.full(n_ctl, 4000.0, np.float32),
        tongue=np.zeros(n_ctl, np.float32),
        reed=(1e-6 * (1 + np.sin(2 * np.pi * 440 * t))).astype(np.float32),
        f0_hz=np.full(n_wave, 440.0, np.float32),
        node_x_m=node_x,
        wave=wave,
        note_t_s=np.array([0.1]),
        note_dur_s=np.array([0.8]),
        note_midi=np.array([69]),
        note_slurred=np.array([False]),
        bar_t_s=np.array([0.0]),
        bar_no=np.array([1]),
        profile_x_m=np.linspace(0.0, 0.6, 61),
        profile_r_m=np.linspace(1e-3, 9e-3, 61),
        hole_x_m=np.array([0.5, 0.2, 0.2]),
        hole_b_m=np.array([5e-3, 1e-3, 0.25e-3]),
        hole_t_m=np.array([6e-3, 6e-3, 2e-3]),
    )
    return path


def test_spread_keeps_the_order_and_the_gap():
    out = oboe_keys.spread([100.0, 102.0, 300.0, 104.0], 50.0)
    assert np.argsort(out).tolist() == [0, 1, 3, 2]
    assert np.diff(np.sort(out)).min() >= 50.0 - 1e-6
    assert out[2] == 300.0  # one that had room stays where it was
    assert oboe_keys.spread([10.0, 500.0], 50.0) == [10.0, 500.0]


def test_note_names():
    assert [oboe_keys.note_name(m) for m in (60, 61, 69, 82)] == ["C4", "C#4", "A4", "A#5"]


def test_the_slowed_wave_runs_at_the_strobe(tmp_path):
    take = oboe_keys.Take(fake_take(tmp_path / "take.npz"))
    period = 1 / oboe_keys.STROBE_HZ
    a, half = take.field(0.4), take.field(0.4 + period / 2)  # 0.4 s: not a zero crossing
    assert np.abs(a).max() > 500
    np.testing.assert_allclose(half, -a, atol=1e-6 * np.abs(a).max())
    assert not take.field(-0.2).any()  # nothing before the passage
    assert take.note_at(0.5) == 0 and take.note_at(0.95) is None


def test_a_frame_shows_the_pressed_button_and_the_wave(tmp_path):
    asset = fake_take(tmp_path / "take.npz")
    import cairo

    png = oboe_keys.still(asset, 0.4, tmp_path / "frame.png", size=(960, 540), spec={"title": "T"})
    px = np.frombuffer(cairo.ImageSurface.create_from_png(str(png)).get_data(), np.uint8)
    px = px.reshape(540, -1, 4)[:, :960, 2::-1].astype(int)
    scene = oboe_keys.Scene(oboe_keys.Take(asset), {})

    def at(x, y):
        return px[round(y / 2), round(x / 2)]

    accent = np.array([0xE0, 0xA4, 0x58])
    x, y = scene.at["L1"]  # pressed all the way: the accent, 5 px lower
    assert np.abs(at(x - 18, y + 5) - accent).max() < 12
    x, y = scene.at["Bb"]  # up: dark
    assert at(x - 28, y).sum() < 150
    # the bore is coloured by the wave: opposite signs at the two ends of the fake cone
    reed_end, bell_end = at(oboe_keys.X0 + 200, oboe_keys.CY), at(oboe_keys.X1 - 60, oboe_keys.CY)
    assert (reed_end[0] > reed_end[2]) != (bell_end[0] > bell_end[2])
