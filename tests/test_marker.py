from math import acos, degrees, dist
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pytest

from tracking.clip import ClipPlayer, load_clip
from tracking.filters import WorkspaceConfig
from tracking.marker import MarkerStylusTracker
from tracking.protocol import CameraIntrinsics, FramePacket


INTR = CameraIntrinsics(640, 480, 420, 420, 319, 239)


def test_ir_rejects_projector_dots_and_tracks_bead():
    tracker = MarkerStylusTracker()
    workspace = WorkspaceConfig()
    depth = np.full((480, 640), 450, np.uint16)
    ir = np.full(depth.shape, 48, np.uint8)
    for y in range(5, 480 - 1, 13):
        for x in range(5, 640 - 1, 13):
            ir[y:y + 2, x:x + 2] = 255
    cv2.rectangle(ir, (150, 230), (190, 234), 255, -1)  # An elongated reflection.
    packet = FramePacket(0.022, 2, depth, depth_intr=INTR, ir1=ir)
    assert tracker.process(packet, workspace).hands == []
    tracker.set_params({"ir_open": False})
    assert tracker.process(packet, workspace).hands == []
    tracker.set_params({"ir_open": True})

    center = (350, 208)
    cv2.circle(ir, center, 12, 250, -1)
    cv2.circle(depth, center, 12, 600, -1)
    depth[204:207, 346:349] = 0
    depth[209:213, 352:355] = 290
    result = tracker.process(packet, workspace)
    hand, = result.hands
    assert result.frame_id == 2
    assert result.timestamp_ms == pytest.approx(22)
    assert result.debug == {"marker_count": 1, "tail_pixel": None}
    assert hand.tip.source_stream == "ir1"
    assert hand.tip.direction is None
    assert dist(hand.tip.position, INTR.deproject(*center, 0.6)) < 0.005
    assert 0 < hand.confidence == hand.tip.confidence <= 1

    assert tracker.process(packet, WorkspaceConfig(max_x=0)).hands == []
    depth[196:221, 338:363] = 0
    assert tracker.process(packet, workspace).hands == []


@pytest.mark.parametrize("smaller", [False, True])
def test_two_markers_recover_tip_and_shaft_direction(smaller):
    tracker = MarkerStylusTracker()
    tracker.set_params({"two_marker": True, "tip_is_smaller": smaller})
    depth = np.zeros((480, 640), np.uint16)
    ir = np.full(depth.shape, 30, np.uint8)
    near_px, far_px, distractor_px = (344, 217), (283, 250), (615, 390)
    for pixel, radius, z in [(near_px, 12, 530), (far_px, 8, 610), (distractor_px, 9, 330)]:
        cv2.circle(ir, pixel, radius, 250, -1)
        cv2.circle(depth, pixel, radius, z, -1)
    packet = FramePacket(0, 0, depth, depth_intr=INTR, ir1=ir)
    workspace = WorkspaceConfig()
    result = tracker.process(packet, workspace)
    hand, = result.hands
    tip_px, tip_z = (far_px, 0.61) if smaller else (near_px, 0.53)
    tail_px, tail_z = (near_px, 0.53) if smaller else (far_px, 0.61)
    expected_tip = INTR.deproject(*tip_px, tip_z)
    expected_tail = INTR.deproject(*tail_px, tail_z)
    direction = (np.array(expected_tip) - expected_tail) / dist(expected_tip, expected_tail)
    assert dist(hand.tip.position, expected_tip) < 0.005
    assert hand.tip.pixel == pytest.approx(tip_px)
    assert result.debug["tail_pixel"] == pytest.approx(tail_px)
    assert result.debug["marker_count"] == 3
    assert np.linalg.norm(hand.tip.direction) == pytest.approx(1)
    assert degrees(acos(np.clip(np.dot(hand.tip.direction, direction), -1, 1))) < 3

    tracker.set_params({"min_pair_dist_m": 0.01, "max_pair_dist_m": 0.02})
    fallback = tracker.process(packet, workspace)
    hand, = fallback.hands
    assert hand.tip.pixel == pytest.approx(distractor_px)
    assert hand.tip.direction is None
    assert fallback.debug["tail_pixel"] is None


@pytest.mark.parametrize("split_red", [False, True])
def test_color_hsv_uses_aligned_depth_and_rgb(split_red):
    tracker = MarkerStylusTracker()
    params = {"channel": "color"}
    if split_red:
        params.update(hsv_lower=[170, 180, 220], hsv_upper=[8, 255, 255])
    tracker.set_params(params)
    assert tracker.needs_color and tracker.needs_aligned_depth and not tracker.needs_ir
    assert tracker.preferred_config["color"] is not None and not tracker.preferred_config["ir"]
    color_intr = CameraIntrinsics(640, 480, 605, 598, 310, 244)
    center = (390, 183)
    hsv = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(hsv, center, 11, (2 if split_red else 60, 255, 255), -1)
    if split_red:
        left_half = hsv[:, :center[0], :]
        left_half[..., 0][left_half[..., 1] > 0] = 176
    cv2.circle(hsv, (234, 291), 13, (110, 255, 255), -1)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    raw = np.full(hsv.shape[:2], 770, np.uint16)
    aligned = np.full_like(raw, 590)
    packet = FramePacket(0, 0, raw, depth_intr=INTR, color=rgb,
                         color_intr=color_intr, aligned_depth=aligned)
    result = tracker.process(packet, WorkspaceConfig())
    hand, = result.hands
    assert result.debug["marker_count"] == 1
    assert hand.tip.source_stream == "color"
    assert hand.tip.pixel == pytest.approx(center)
    assert hand.tip.position == pytest.approx(color_intr.deproject(*center, 0.59))
    assert hand.tip.direction is None

    packet.aligned_depth = None
    assert tracker.process(packet, WorkspaceConfig()).hands == []
    packet.color_intr = INTR
    hand, = tracker.process(packet, WorkspaceConfig()).hands
    assert hand.tip.position == pytest.approx(INTR.deproject(*center, 0.77))
    tracker.set_params({"channel": "ir"})
    assert not tracker.needs_color and not tracker.needs_aligned_depth and tracker.needs_ir
    assert tracker.preferred_config["color"] is None and tracker.preferred_config["ir"]
    assert tracker.process(packet, WorkspaceConfig()).hands == []


@pytest.mark.parametrize("invalid", [
    {"channel": "green"}, {"ir_threshold": 256}, {"ir_threshold": 20.5},
    {"min_area_px": 0}, {"max_area_px": 10}, {"min_pair_dist_m": -0.1},
    {"max_pair_dist_m": float("nan")}, {"min_pair_dist_m": 0.3}, {"two_marker": 1},
    {"tip_is_smaller": "true"}, {"ir_open": 0}, {"hsv_lower": [50, 80]},
    {"hsv_upper": [180, 255, 255]}, {"hsv_upper": [75, 20, 255]}, {"unknown": None},
])
def test_marker_params_are_validated_atomically(invalid):
    tracker = MarkerStylusTracker()
    defaults = tracker.get_params()
    with pytest.raises(ValueError):
        tracker.set_params({"channel": "color", "two_marker": True} | invalid)
    assert tracker.get_params() == defaults
    assert not tracker.needs_color and not tracker.needs_aligned_depth and tracker.needs_ir
    assert tracker.preferred_config["color"] is None and tracker.preferred_config["ir"]


def test_hsv_params_do_not_alias_mutable_lists():
    tracker = MarkerStylusTracker()
    lower = [40, 100, 100]
    returned = tracker.set_params({"hsv_lower": lower})
    lower[0] = 13
    returned["hsv_lower"][0] = 14
    assert tracker.get_params()["hsv_lower"] == [40, 100, 100]


def test_marker_d435_fixture_timing(capsys):
    path = Path("/tmp/d435_fixture.npz")
    if not path.is_file():
        pytest.skip("D435 fixture is unavailable")
    tracker = MarkerStylusTracker()
    workspace = WorkspaceConfig()
    packets = list(ClipPlayer(load_clip(path), fps=90))
    assert len(packets) == 10
    results = [tracker.process(packet, workspace) for packet in packets]
    for result in results:
        assert all(workspace.contains(hand.tip.position) for hand in result.hands)
    timing = median(result.compute_ms for result in results)
    with capsys.disabled():
        print(f"\nMarkerStylusTracker D435 640×480 median: {timing:.3f} ms/frame")
    assert timing < 5
