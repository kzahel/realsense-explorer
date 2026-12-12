from math import dist
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pytest

from tracking.clip import ClipPlayer, load_clip
from tracking.depth_tip import DepthTipTracker
from tracking.filters import WorkspaceConfig
from tracking.protocol import CameraIntrinsics, FramePacket


INTR = CameraIntrinsics(640, 480, 420, 421, 319, 238)


def pointing_hand(dx, dy, dz, seed):
    depth = np.zeros((480, 640), np.uint16)
    cv2.rectangle(depth, (168 + dx, 222 + dy), (305 + dx, 258 + dy), 740 + dz, -1)
    cv2.ellipse(depth, (320 + dx, 240 + dy), (38, 29), 0, 0, 360, 625 + dz, -1)
    finger = np.zeros(depth.shape, np.uint8)
    cv2.line(finger, (341 + dx, 230 + dy), (406 + dx, 230 + dy), 1, 14)
    rows, cols = finger.nonzero()
    depth[rows, cols] = 500 + dz + (413 + dx - cols) // 2

    rng = np.random.default_rng(seed)
    # Flying-pixel holes and shallow outliers at the finger boundary.
    edge = np.flatnonzero((cols > 388 + dx) & (abs(rows - (230 + dy)) >= 4))
    damage = rng.choice(edge, 65, replace=False)
    depth[rows[damage], cols[damage]] = rng.choice([0, 255, 825], len(damage))
    # A sparse close return on the wrist must not win the front-depth vote.
    depth[239 + dy, 170 + dx] = depth[240 + dy, 172 + dx] = 310
    ys = rng.integers(0, 480, 160)
    xs = rng.integers(0, 640, 160)
    depth[ys, xs] = 400
    return depth


@pytest.mark.parametrize("step", [1, 2])
def test_pointing_hand_tracks_through_edge_noise(step):
    tracker = DepthTipTracker()
    tracker.set_params({"downsample": step})
    workspace = WorkspaceConfig()
    for frame in range(9):
        dx, dy, dz = 6 * frame - 24, 3 * frame - 12, 2 * frame
        packet = FramePacket(frame / 90, frame, pointing_hand(dx, dy, dz, frame), depth_intr=INTR)
        expected = INTR.deproject(413 + dx, 230 + dy, (500 + dz) / 1000)
        base = INTR.deproject(393 + dx, 230 + dy, (510 + dz) / 1000)
        expected_direction = (np.array(expected) - base) / dist(expected, base)

        result = tracker.process(packet, workspace)
        hand, = result.hands
        assert result.frame_id == frame
        assert result.timestamp_ms == pytest.approx(frame / 90 * 1000)
        assert hand.side == "unknown"
        assert hand.tip.source_stream == "depth"
        assert dist(hand.tip.position, expected) < 0.015
        assert hand.tip.position[2] == pytest.approx(expected[2], abs=0.006)
        assert INTR.project(*hand.tip.position) == pytest.approx(hand.tip.pixel)
        assert np.linalg.norm(hand.tip.direction) == pytest.approx(1)
        assert np.dot(hand.tip.direction, expected_direction) > 0.94
        assert 0 < hand.tip.confidence == hand.confidence <= 1
        assert result.debug["fg_pixels"] >= result.debug["blob_area_px"] > 100
        assert result.debug["patch_valid_px"] > 0
        assert result.debug["raw_z_m"] == hand.tip.position[2]
        assert result.debug["tip_mode"] == "farthest_from_centroid"


def test_closest_depth_mode_and_blob_selection():
    tracker = DepthTipTracker()
    workspace = WorkspaceConfig()
    depth = pointing_hand(0, 0, 0, 27)
    depth[320:455, 120:455] = 800  # A larger, more distant foreground region.
    packet = FramePacket(0, 0, depth, depth_intr=INTR)
    tracker.set_params({"tip_mode": "closest_z"})
    closest = tracker.process(packet, workspace)
    assert closest.debug["tip_mode"] == "closest_z"
    hand, = closest.hands
    assert dist(hand.tip.position, INTR.deproject(413, 230, 0.5)) < 0.015
    tracker.set_params({"blob_select": "largest"})
    hand, = tracker.process(packet, workspace).hands
    assert hand.tip.position[2] == pytest.approx(0.8)


def test_depth_ignores_invalid_and_out_of_workspace_pixels():
    tracker = DepthTipTracker()
    workspace = WorkspaceConfig(min_x=-0.05, max_x=0.05, min_y=-0.05, max_y=0.05)
    depth = np.zeros((480, 640), dtype=np.uint16)
    packet = FramePacket(0, 0, depth, depth_intr=INTR)
    assert tracker.process(packet, workspace).hands == []
    assert tracker.process(FramePacket(0, 0, None), workspace).hands == []

    depth[200:270, 120:245] = depth[200:270, 395:520] = 500
    depth[110:175, 280:365] = depth[305:380, 280:365] = 500
    depth[200:235, 285:350] = 160
    depth[238:270, 285:350] = 900
    result = tracker.process(packet, workspace)
    assert result.hands == []
    assert result.debug["fg_pixels"] == 0
    assert tracker.process(packet, WorkspaceConfig()).hands


@pytest.mark.parametrize("invalid", [
    {"tip_mode": "nearest"}, {"blob_select": []}, {"min_area_px": 0},
    {"patch_radius_px": 1.5}, {"tip_depth_margin_m": 0}, {"tip_depth_margin_m": float("inf")},
    {"downsample": True}, {"downsample": 3}, {"unknown": 1},
])
def test_depth_params_are_validated_atomically(invalid):
    tracker = DepthTipTracker()
    defaults = tracker.get_params()
    with pytest.raises(ValueError):
        tracker.set_params({"patch_radius_px": 5} | invalid)
    assert tracker.get_params() == defaults


def test_depth_d435_fixture_timing(capsys):
    path = Path("/tmp/d435_fixture.npz")
    if not path.is_file():
        pytest.skip("D435 fixture is unavailable")
    tracker = DepthTipTracker()
    workspace = WorkspaceConfig()
    packets = list(ClipPlayer(load_clip(path), fps=90))
    assert len(packets) == 10
    results = [tracker.process(packet, workspace) for packet in packets]
    for result in results:
        assert all(workspace.contains(hand.tip.position) for hand in result.hands)
    timing = median(result.compute_ms for result in results)
    with capsys.disabled():
        print(f"\nDepthTipTracker D435 640×480 median: {timing:.3f} ms/frame")
    assert timing < 5
