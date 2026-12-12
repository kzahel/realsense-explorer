from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from tracking.clip import ClipPlayer, load_clip, save_clip
from tracking.protocol import CameraIntrinsics, FramePacket


def test_roundtrip_clip(tmp_path):
    depth_intr = CameraIntrinsics(8, 6, 10, 10, 4, 3)
    color_intr = CameraIntrinsics(4, 3, 5, 5, 2, 1.5)
    frames = [
        FramePacket(
            i / 30, i, np.full((6, 8), i + 1, np.uint16),
            color=np.full((3, 4, 3), i + 2, np.uint8),
            aligned_depth=np.full((3, 4), i + 3, np.uint16),
            ir1=np.full((6, 8), i + 4, np.uint8),
            ir2=np.full((6, 8), i + 5, np.uint8),
        )
        for i in range(3)
    ]
    path = tmp_path / "roundtrip.npz"
    rot, shift = np.eye(3), np.array([-0.015, 0.0, 0.0])
    save_clip(path, frames, depth_scale=0.002, depth_intr=depth_intr, color_intr=color_intr.to_array(),
              d2c_rot=rot, d2c_trans=shift)
    with np.load(path, allow_pickle=False) as npz:
        assert set(npz.files) == {
            "depth", "color", "aligned_depth", "ir1", "ir2", "depth_intr",
            "color_intr", "depth_scale", "d2c_rot", "d2c_trans",
        }
    clip = load_clip(path)
    assert len(clip) == 3
    assert (clip.depth_intr, clip.color_intr) == (depth_intr, color_intr)
    np.testing.assert_array_equal(clip.d2c_rot, rot)
    np.testing.assert_array_equal(clip.d2c_trans, shift)
    packets = list(islice(ClipPlayer(clip, fps=60, loop=True), 8))
    assert [p.frame_id for p in packets] == list(range(8))
    assert [p.timestamp_s for p in packets] == pytest.approx([i / 60 for i in range(8)])
    for i, actual in enumerate(packets):
        assert (actual.depth_scale, actual.depth_intr, actual.color_intr) == (0.002, depth_intr, color_intr)
        for stream in ("depth", "color", "aligned_depth", "ir1", "ir2"):
            np.testing.assert_array_equal(getattr(actual, stream), getattr(frames[i % 3], stream))


def test_optional_streams(tmp_path):
    path = tmp_path / "depth_only.npz"
    frames = [FramePacket(0.0, 0, np.ones((2, 2), np.uint16))]
    save_clip(path, frames, depth_intr=[2, 2, 1, 1, 1, 1], depth_scale=0.001)
    packet, = ClipPlayer(load_clip(path))
    assert packet.depth.shape == (2, 2)
    assert packet.color is packet.aligned_depth is packet.ir1 is packet.ir2 is None


def test_d435_fixture():
    path = Path("/tmp/d435_fixture.npz")
    if not path.is_file():
        pytest.skip("D435 fixture is unavailable")

    clip = load_clip(path)
    packets = list(ClipPlayer(clip))
    assert len(packets) == len(clip) > 0
    assert all(packet.depth.dtype == np.uint16 for packet in packets)
    first = packets[0]
    assert first.depth_scale == pytest.approx(0.001)
    assert first.depth.shape == (first.depth_intr.height, first.depth_intr.width)
    assert first.color.shape == (first.color_intr.height, first.color_intr.width, 3)
    assert first.aligned_depth.shape == first.color.shape[:2]
    assert first.ir1.shape == first.ir2.shape == first.depth.shape
    assert clip.d2c_rot.shape == (3, 3)
    assert clip.d2c_trans.shape == (3,)
