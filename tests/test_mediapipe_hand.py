"""Slice S3: MediaPipe hand tracker, depth lift and OpenXR mapping."""

import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

import tracking.mediapipe_hand as mph
from tracking.base import TrackerManager, TrackerRegistry
from tracking.clip import ClipPlayer, load_clip
from tracking.filters import WorkspaceConfig
from tracking.mediapipe_hand import (
    MEDIAPIPE_HAND_CONNECTIONS, PALM_ANCHORS, MediaPipeHandTracker, compute_joint_orientations,
    ensure_model, extract_detections, handedness_to_side, lift_landmarks_to_3d, map_mediapipe_to_openxr,
    mediapipe_to_openxr_joints, pinch_from_joints,
)
from tracking.protocol import OPENXR_JOINT_NAMES, CameraIntrinsics, FramePacket

INTR = CameraIntrinsics(640, 480, 607.32, 607.46, 310.91, 247.47)
TIPS = (4, 8, 12, 16, 20)
FIXTURE = Path("/tmp/d435_fixture.npz")
MODEL = Path.home() / ".cache" / "realsense-explorer" / "hand_landmarker.task"

# Right hand, palm facing the camera, fingers up (optical -Y), curling toward the
# camera (-Z). On a right hand seen palm-on, the thumb is on optical +X.
_LOCAL = np.array([
    (0.000, 0.070, 0.000),                                                  # wrist
    (0.025, 0.050, -0.010), (0.045, 0.030, -0.020), (0.060, 0.010, -0.030), (0.070, -0.010, -0.035),
    (0.025, -0.020, 0.000), (0.028, -0.060, -0.005), (0.030, -0.085, -0.010), (0.031, -0.105, -0.015),
    (0.005, -0.025, 0.000), (0.005, -0.068, -0.005), (0.005, -0.095, -0.010), (0.005, -0.118, -0.015),
    (-0.015, -0.020, 0.002), (-0.016, -0.058, -0.003), (-0.017, -0.082, -0.008), (-0.018, -0.100, -0.012),
    (-0.033, -0.012, 0.004), (-0.037, -0.042, 0.000), (-0.040, -0.060, -0.004), (-0.042, -0.076, -0.008),
])


def synthetic_hand(center=(0.0, 0.03, 0.5), mirror=False):
    local = _LOCAL * (-1, 1, 1) if mirror else _LOCAL
    return local + np.asarray(center)


def mediapipe_inputs(points, intr=INTR):
    """Normalized landmarks (with MediaPipe-style relative z) and metric world landmarks."""
    u = intr.fx * points[:, 0] / points[:, 2] + intr.ppx
    v = intr.fy * points[:, 1] / points[:, 2] + intr.ppy
    z_ref = np.median(points[list(PALM_ANCHORS), 2])
    rel_z = (points[:, 2] - points[0, 2]) * intr.fx / (z_ref * intr.width)
    landmarks = np.column_stack((u / intr.width, v / intr.height, rel_z))
    world = points - points.mean(axis=0)
    return landmarks, world


def render_depth(points, *, background_mm=1500, radius=4, intr=INTR, overrides=None, shape=None):
    """Depth map (uint16 mm) with a flat patch of true depth around each landmark."""
    h, w = shape or (intr.height, intr.width)
    depth = np.full((h, w), background_mm, dtype=np.uint16)
    landmarks, _ = mediapipe_inputs(points, intr)
    overrides = overrides or {}
    for i, (nx, ny, _) in enumerate(landmarks):
        c, r = int(nx * w), int(ny * h)
        value = overrides.get(i, round(points[i, 2] * 1000))
        depth[max(r - radius, 0):r + radius + 1, max(c - radius, 0):c + radius + 1] = value
    return depth


def test_synthetic_landmark_patches_do_not_overlap():
    landmarks, _ = mediapipe_inputs(synthetic_hand())
    px = landmarks[:, :2] * (INTR.width, INTR.height)
    gaps = np.linalg.norm(px[:, None] - px[None], axis=-1) + np.eye(21) * 1e9
    assert gaps.min() > 2 * 4 + 1


# -- lift_landmarks_to_3d -----------------------------------------------------


def test_lift_clean_depth_matches_ground_truth():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    lifted = lift_landmarks_to_3d(landmarks, render_depth(truth), 0.001, INTR, world)
    assert lifted is not None
    assert lifted.sources == ("depth",) * 21
    assert lifted.hole_fallbacks == lifted.outlier_fallbacks == 0
    assert lifted.anchor_count == len(PALM_ANCHORS)
    assert np.abs(lifted.points - truth).max() < 0.002
    assert lifted.z_palm == pytest.approx(np.median(truth[list(PALM_ANCHORS), 2]), abs=0.001)


def test_lift_fingertip_holes_fall_back_to_world_z():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    depth = render_depth(truth, overrides={i: 0 for i in TIPS}, background_mm=0)
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world)
    assert lifted is not None
    assert lifted.hole_fallbacks == len(TIPS)
    assert lifted.outlier_fallbacks == 0
    assert all(lifted.sources[i] == "hole" for i in TIPS)
    assert np.isfinite(lifted.points).all()
    assert np.abs(lifted.points[list(TIPS)] - truth[list(TIPS)]).max() < 0.002


def test_lift_background_bleed_is_rejected_as_outlier():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    depth = render_depth(truth, overrides={i: 3000 for i in TIPS})
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world, max_z=4.0)
    assert lifted is not None
    assert lifted.outlier_fallbacks == len(TIPS)
    assert all(lifted.sources[i] == "outlier" for i in TIPS)
    assert np.abs(lifted.points - truth).max() < 0.002

    # With the default range the 3 m wall is not a plausible hand depth at all.
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world)
    assert lifted.hole_fallbacks == len(TIPS)
    assert np.abs(lifted.points - truth).max() < 0.002


def test_lift_rejects_nearby_surface_against_world_model():
    # A desk 8 cm behind the fingertip is within max_joint_offset_m of the palm,
    # but disagrees with MediaPipe's metric hand model.
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    depth = render_depth(truth, overrides={8: round(truth[8, 2] * 1000) + 80})
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world)
    assert lifted.sources[8] == "outlier"
    assert np.linalg.norm(lifted.points[8] - truth[8]) < 0.002
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world, max_model_offset_m=0)
    assert lifted.sources[8] == "depth"


def test_lift_without_world_landmarks_scales_relative_z():
    truth = synthetic_hand()
    landmarks, _ = mediapipe_inputs(truth)
    depth = render_depth(truth, overrides={i: 0 for i in TIPS}, background_mm=0)
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR)
    assert lifted is not None and not lifted.used_world_z
    assert lifted.hole_fallbacks == len(TIPS)
    assert np.abs(lifted.points - truth).max() < 0.003


def test_lift_palm_anchor_survives_background_under_one_knuckle():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    depth = render_depth(truth, overrides={17: 1200, 4: 0})
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world)
    assert lifted.anchor_count == len(PALM_ANCHORS) - 1
    assert lifted.sources[17] == "outlier" and lifted.sources[4] == "hole"
    assert np.abs(lifted.points - truth).max() < 0.002


def test_lift_samples_decimated_depth_and_rejects_empty_depth():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    half = render_depth(truth, shape=(240, 320), radius=2)
    lifted = lift_landmarks_to_3d(landmarks, half, 0.001, INTR, world, depth_patch_px=1)
    assert np.abs(lifted.points - truth).max() < 0.002
    assert lift_landmarks_to_3d(landmarks, np.zeros((480, 640), np.uint16), 0.001, INTR, world) is None
    with pytest.raises(ValueError):
        lift_landmarks_to_3d(landmarks[:20], half, 0.001, INTR)


def test_lift_rejects_palm_anchors_that_all_disagree_with_the_fit():
    # Only two palm anchors have depth, 0.50 m and 1.00 m. Their median fit sits at
    # 0.75 m, 0.25 m from both, so no sample supports it: the hand's depth is
    # ambiguous and the lift is rejected instead of synthesizing a hand at 0.75 m.
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    overrides = {i: 0 for i in range(21)} | {0: 500, 5: 1000}
    depth = render_depth(truth, overrides=overrides, background_mm=0)
    for world_z in (world, None):
        diagnostics = {}
        assert lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world_z, diagnostics=diagnostics) is None
        assert diagnostics["reason"] == "anchor_disagreement"
        assert diagnostics["anchor_landmarks"] == [0, 5]
        assert diagnostics["anchor_depth_m"] == pytest.approx([0.5, 1.0])

    # Within max_joint_offset_m of each other the same two samples are a valid fit.
    depth = render_depth(truth, overrides=overrides | {5: 600}, background_mm=0)
    lifted = lift_landmarks_to_3d(landmarks, depth, 0.001, INTR, world)
    assert lifted is not None and lifted.anchor_count == 2

    diagnostics = {}
    assert lift_landmarks_to_3d(
        landmarks, np.zeros((480, 640), np.uint16), 0.001, INTR, world, diagnostics=diagnostics,
    ) is None
    assert diagnostics == {"reason": "no_depth"}


def test_tracker_drops_hand_with_disagreeing_anchors_and_reports_why():
    truth = synthetic_hand()
    tracker, _ = fake_tracker(fake_result(truth))
    frame = packet(truth)
    frame.aligned_depth = render_depth(
        truth, overrides={i: 0 for i in range(21)} | {0: 500, 5: 1000}, background_mm=0,
    )
    result = tracker.process(frame, WorkspaceConfig())
    assert result.hands == []
    assert result.debug["status"] == "no_valid_depth"
    assert result.debug["hands_anchor_rejected"] == 1
    assert result.debug["lift_rejections"][0]["reason"] == "anchor_disagreement"
    assert result.debug["palm_depth_m"] == [None]
    json.dumps(result.debug, allow_nan=False)


def test_lift_handles_landmarks_outside_image():
    truth = synthetic_hand()
    landmarks, world = mediapipe_inputs(truth)
    landmarks[12, :2] = (0.5, -0.05)  # MediaPipe extrapolates off-frame fingertips
    lifted = lift_landmarks_to_3d(landmarks, render_depth(truth), 0.001, INTR, world)
    assert lifted.sources[12] == "hole"
    assert np.isfinite(lifted.points).all()


# -- map_mediapipe_to_openxr ----------------------------------------------------


def rotate(q, v):
    x, y, z, w = q
    u = np.array((x, y, z))
    v = np.asarray(v, dtype=float)
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def test_map_produces_26_finite_joints_and_unit_quaternions():
    truth = synthetic_hand()
    landmarks, _ = mediapipe_inputs(truth)
    pixels = landmarks[:, :2] * (INTR.width, INTR.height)
    hand = map_mediapipe_to_openxr(truth, INTR, side="right", confidence=0.9, source_stream="color")
    assert list(hand.joints) == list(OPENXR_JOINT_NAMES)
    assert all(np.isfinite(xyz).all() for xyz in hand.joints.values())
    assert set(hand.joint_orientations) == set(OPENXR_JOINT_NAMES)
    for q in hand.joint_orientations.values():
        assert np.isfinite(q).all()
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-9)

    j = {name: np.asarray(xyz) for name, xyz in hand.joints.items()}
    assert np.allclose(j["palm"], (truth[0] + truth[9]) / 2)
    assert np.allclose(j["index_metacarpal"], truth[0] + 0.35 * (truth[5] - truth[0]))
    assert np.allclose(j["little_tip"], truth[20])
    assert np.allclose(j["thumb_metacarpal"], truth[1])
    assert np.allclose(hand.tip.position, truth[8])
    assert np.allclose(hand.tip.direction, (truth[8] - truth[7]) / np.linalg.norm(truth[8] - truth[7]))
    assert hand.tip.pixel == pytest.approx(tuple(pixels[8]))
    assert hand.tip.source_stream == "color"
    assert hand.tip.confidence == hand.confidence == 0.9
    assert len(MEDIAPIPE_HAND_CONNECTIONS) == 21

    # landmarks_2d follows the wire contract: 26 joints in OPENXR_JOINT_NAMES order.
    assert len(hand.landmarks_2d) == len(OPENXR_JOINT_NAMES) == 26
    assert OPENXR_JOINT_NAMES[10] == "index_tip"
    assert hand.landmarks_2d[10] == hand.tip.pixel
    for slot, name in enumerate(OPENXR_JOINT_NAMES):
        assert hand.landmarks_2d[slot] == pytest.approx(INTR.project(*hand.joints[name]))
    # Joints lifted from MediaPipe landmarks land back on MediaPipe's pixels.
    for name, index in (("wrist", 0), ("thumb_tip", 4), ("index_tip", 8), ("little_tip", 20)):
        assert hand.landmarks_2d[OPENXR_JOINT_NAMES.index(name)] == pytest.approx(tuple(pixels[index]))
    assert map_mediapipe_to_openxr(truth).landmarks_2d is None


@pytest.mark.parametrize("side,mirror", [("right", False), ("left", True)])
def test_orientations_follow_openxr_axes(side, mirror):
    truth = synthetic_hand(mirror=mirror)
    joints = mediapipe_to_openxr_joints(truth)
    q = compute_joint_orientations(joints, side)
    j = {name: np.asarray(xyz) for name, xyz in joints.items()}
    toward_middle = j["middle_proximal"] - j["wrist"]
    assert np.allclose(rotate(q["palm"], (0, 0, -1)), toward_middle / np.linalg.norm(toward_middle))
    # The back of a palm-on hand faces away from the camera (optical +Z).
    assert rotate(q["palm"], (0, 1, 0))[2] > 0.9
    bone = j["index_tip"] - j["index_distal"]
    assert np.allclose(rotate(q["index_tip"], (0, 0, -1)), bone / np.linalg.norm(bone))
    assert np.allclose(rotate(q["index_distal"], (0, 0, -1)), bone / np.linalg.norm(bone))
    bone = j["thumb_tip"] - j["thumb_distal"]
    assert np.allclose(rotate(q["thumb_tip"], (0, 0, -1)), bone / np.linalg.norm(bone))
    for name, quat in q.items():
        y = rotate(quat, (0, 1, 0))
        assert y[2] > 0, name  # every finger joint's +Y is dorsal for this pose


def _curl_index(points, degrees):
    """Rigidly rotate the index finger about its MCP knuckle toward the palm side."""
    joints = mediapipe_to_openxr_joints(points)
    j = {name: np.asarray(xyz) for name, xyz in joints.items()}
    dorsal = np.cross(j["little_proximal"] - j["wrist"], j["index_proximal"] - j["wrist"])
    ventral = -dorsal / np.linalg.norm(dorsal)
    mcp = points[5]
    forward = points[8] - mcp
    forward -= np.dot(forward, ventral) * ventral
    forward /= np.linalg.norm(forward)
    theta = np.radians(degrees)
    out = points.copy()
    for i in (6, 7, 8):
        rel = points[i] - mcp
        a, b = np.dot(rel, forward), np.dot(rel, ventral)
        rest = rel - a * forward - b * ventral
        out[i] = mcp + rest + (a * np.cos(theta) - b * np.sin(theta)) * forward \
            + (a * np.sin(theta) + b * np.cos(theta)) * ventral
    return out


@pytest.mark.parametrize("side,mirror", [("right", False), ("left", True)])
def test_finger_roll_is_continuous_through_a_full_curl(side, mirror):
    # Sweep the index finger from straight to 150 degrees, through 90 degrees
    # where its bones are parallel to the palm normal and past it. Each joint
    # should turn by about the 15 degree step, with no 180 degree roll flip.
    truth = synthetic_hand(mirror=mirror)
    names = ("index_proximal", "index_intermediate", "index_distal", "index_tip")
    sweep = []
    for degrees in range(0, 151, 15):
        q = compute_joint_orientations(mediapipe_to_openxr_joints(_curl_index(truth, degrees)), side)
        assert set(names) <= set(q)
        sweep.append({name: np.asarray(q[name]) for name in names})
    for before, after in zip(sweep, sweep[1:]):
        for name in names:
            # q and -q are the same rotation; compare rotations, not representations.
            dot = abs(float(np.dot(before[name], after[name])))
            step_deg = np.degrees(2 * np.arccos(min(dot, 1.0)))
            assert 10 < step_deg < 20, (name, step_deg)
            y0, y1 = rotate(before[name], (0, 1, 0)), rotate(after[name], (0, 1, 0))
            assert np.dot(y0, y1) > np.cos(np.radians(20)), name
            # The joint's X stays on the palm's lateral axis while the finger flexes.
            x0, x1 = rotate(sweep[0][name], (1, 0, 0)), rotate(after[name], (1, 0, 0))
            assert np.dot(x0, x1) > 0.95, name
    # Straight, the finger's back faces away from the camera like the palm's; curled
    # 150 degrees toward the camera, it has turned with the finger to face the camera.
    assert rotate(sweep[0]["index_proximal"], (0, 1, 0))[2] > 0.9
    assert rotate(sweep[-1]["index_proximal"], (0, 1, 0))[2] < -0.5


def test_orientation_stays_finite_when_bone_is_parallel_to_palm_normal():
    truth = synthetic_hand()
    truth[8] = truth[7] + (0, 0, -0.02)  # fingertip pointing straight at the camera
    q = compute_joint_orientations(mediapipe_to_openxr_joints(truth), "right")
    assert np.linalg.norm(q["index_tip"]) == pytest.approx(1.0)
    assert np.allclose(rotate(q["index_tip"], (0, 0, -1)), (0, 0, -1))


def test_pinch_strength_transitions_from_open_to_closed():
    truth = synthetic_hand()

    def pinch(d):
        points = truth.copy()
        points[4] = points[8] + (d, 0, 0)
        hand = map_mediapipe_to_openxr(points)
        return hand.pinch_strength, hand.pinching

    assert pinch(0.08) == (0.0, False)
    assert pinch(0.056) == (0.0, False)
    assert pinch(0.055)[0] == pytest.approx(0.0)
    assert pinch(0.035)[0] == pytest.approx(0.5)
    assert pinch(0.025) == (pytest.approx(0.75), True)
    assert pinch(0.015) == (pytest.approx(1.0), True)
    assert pinch(0.0) == (1.0, True)
    strengths = [pinch(d)[0] for d in np.linspace(0.07, 0.0, 30)]
    assert all(b >= a for a, b in zip(strengths, strengths[1:]))
    s, pinching, d = pinch_from_joints(mediapipe_to_openxr_joints(truth), pinch_threshold=0.0)
    assert d == pytest.approx(np.linalg.norm(truth[4] - truth[8])) and pinching


def test_handedness_mapping_keeps_tasks_labels_for_unmirrored_frames():
    # The Tasks HandLandmarker labels unmirrored hands anatomically ("Right" for
    # MediaPipe's right_hands.jpg sample), so D435 frames keep the label.
    assert MediaPipeHandTracker().get_params()["flip_handedness"] is False
    assert handedness_to_side("Right") == "right"
    assert handedness_to_side("Left") == "left"
    # Horizontally mirrored input (a selfie webcam) opts into the flip.
    assert handedness_to_side("Right", flip_handedness=True) == "left"
    assert handedness_to_side("Left", flip_handedness=True) == "right"
    assert handedness_to_side("") == "unknown"
    assert handedness_to_side("", flip_handedness=True) == "unknown"


# -- MediaPipe result adapter and tracker -------------------------------------


def fake_result(points, label="Right", score=0.93, intr=INTR):
    landmarks, world = mediapipe_inputs(points, intr)
    as_pts = lambda arr: [SimpleNamespace(x=x, y=y, z=z) for x, y, z in arr]  # noqa: E731
    return SimpleNamespace(
        hand_landmarks=[as_pts(landmarks)],
        hand_world_landmarks=[as_pts(world)],
        handedness=[[SimpleNamespace(category_name=label, display_name=label, score=score, index=0)]],
    )


class FakeLandmarker:
    def __init__(self, result):
        self.result = result
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, image, ts_ms):
        assert image.dtype == np.uint8 and image.shape[-1] == 3
        if self.timestamps and ts_ms <= self.timestamps[-1]:
            raise ValueError("timestamps must be monotonically increasing")
        self.timestamps.append(ts_ms)
        return self.result

    def close(self):
        self.closed = True


def fake_tracker(result, **params):
    tracker = MediaPipeHandTracker()
    tracker.set_params(params)
    fake = FakeLandmarker(result)
    tracker._landmarker = fake
    tracker._make_image = lambda rgb: rgb
    return tracker, fake


def packet(points, frame_id=0, t=0.0, *, aligned=True, ir=False):
    depth = render_depth(points)
    return FramePacket(
        timestamp_s=t, frame_id=frame_id, depth=depth, depth_intr=INTR,
        color=np.zeros((480, 640, 3), np.uint8), color_intr=INTR,
        aligned_depth=depth if aligned else None,
        ir1=np.zeros((480, 640), np.uint8) if ir else None,
    )


def test_extract_detections_reads_handedness_and_world_landmarks():
    truth = synthetic_hand()
    (det,) = extract_detections(fake_result(truth, "Right", 0.8))
    assert det.side == "right" and det.mediapipe_label == "Right" and det.score == 0.8
    assert det.landmarks.shape == det.world_landmarks.shape == (21, 3)
    assert extract_detections(fake_result(truth, "Right"), flip_handedness=True)[0].side == "left"
    tracker, _ = fake_tracker(fake_result(truth, "Right"), flip_handedness=True)
    assert tracker.process(packet(truth), WorkspaceConfig()).hands[0].side == "left"
    assert extract_detections(SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])) == []


def test_tracker_process_emits_lifted_openxr_hand():
    truth = synthetic_hand()
    tracker, fake = fake_tracker(fake_result(truth))
    result = tracker.process(packet(truth, t=0.5), WorkspaceConfig())
    assert result.mode == "mediapipe_hand"
    assert result.debug["status"] == "ok"
    assert result.debug["landmarks_2d_layout"] == "openxr_26"
    assert result.debug["hands_detected"] == result.debug["hands_emitted"] == 1
    assert result.debug["hole_fallbacks"] == 0
    assert result.debug["lift_rejections"] == [None] and result.debug["hands_anchor_rejected"] == 0
    (hand,) = result.hands
    assert hand.side == "right"
    assert hand.tip.source_stream == "color"
    assert np.abs(np.asarray(hand.tip.position) - truth[8]).max() < 0.002
    assert len(hand.landmarks_2d) == 26
    assert hand.landmarks_2d[10] == hand.tip.pixel
    (raw,) = result.debug["mediapipe_landmarks_2d"]
    assert len(raw) == 21
    assert hand.tip.pixel == pytest.approx(raw[8], abs=1e-6)
    assert fake.timestamps == [500]


def test_tracker_waits_for_aligned_depth_without_raising():
    truth = synthetic_hand()
    tracker, fake = fake_tracker(fake_result(truth))
    result = tracker.process(packet(truth, aligned=False), WorkspaceConfig())
    assert result.hands == []
    assert result.debug["status"] == "waiting_for_aligned_depth"
    assert result.debug["hands_detected"] == 1 and len(result.debug["mediapipe_landmarks_2d"][0]) == 21
    no_color = packet(truth)
    no_color.color = None
    assert tracker.process(no_color, WorkspaceConfig()).debug["status"] == "waiting_for_color"


def test_tracker_ir1_mode_uses_raw_depth_and_depth_intrinsics():
    truth = synthetic_hand()
    tracker, fake = fake_tracker(fake_result(truth), image_source="ir1")
    frame = packet(truth, ir=True, aligned=False)
    frame.color = frame.color_intr = None
    result = tracker.process(frame, WorkspaceConfig())
    assert result.debug["status"] == "ok"
    assert result.hands[0].tip.source_stream == "ir1"
    assert np.abs(np.asarray(result.hands[0].tip.position) - truth[8]).max() < 0.002
    hand = result.hands[0]
    assert len(hand.landmarks_2d) == 26 and hand.landmarks_2d[10] == hand.tip.pixel
    frame.ir1 = None
    assert tracker.process(frame, WorkspaceConfig()).debug["status"] == "waiting_for_ir1"


def test_tracker_workspace_filter():
    truth = synthetic_hand()
    tracker, _ = fake_tracker(fake_result(truth))
    result = tracker.process(packet(truth), WorkspaceConfig(min_z=0.6, max_z=0.9))
    assert result.hands == []
    assert result.debug["status"] == "outside_workspace"
    assert result.debug["hands_outside_workspace"] == 1


def test_tracker_through_manager_produces_wire_message():
    truth = synthetic_hand()
    tracker, _ = fake_tracker(fake_result(truth))
    registry = TrackerRegistry(include_defaults=False)
    registry.register(tracker)
    manager = TrackerManager(registry)
    state = manager.update_config({"mode": "mediapipe_hand", "mount": {"preset": "raw_camera"}})
    assert state["modes"]["mediapipe_hand"]["needs_aligned_depth"] is True
    assert state["params"]["image_source"] == "color"
    tracker._landmarker = FakeLandmarker(fake_result(truth))  # mode switch reset the landmarker
    message = manager.process_frame(packet(truth, t=1.0))
    json.dumps(message, allow_nan=False)
    (hand,) = message["hands"]
    assert list(hand["joints"]) == list(OPENXR_JOINT_NAMES)
    assert message["debug"]["landmarks_2d_layout"] == "openxr_26"
    assert len(hand["landmarks_2d"]) == 26
    assert hand["landmarks_2d"][10] == hand["tip"]["pixel"]


COLOR_CONFIG = {"depth": "640x480@60", "color": "640x480@60", "ir": False, "imu": False}
IR1_CONFIG = {"depth": "640x480@60", "color": None, "ir": True, "imu": False}


def test_stream_metadata_follows_image_source():
    tracker, _ = fake_tracker(fake_result(synthetic_hand()))
    registry = TrackerRegistry(include_defaults=False)
    registry.register(tracker)

    def described():
        d = registry.describe()["mediapipe_hand"]
        return d["needs_color"], d["needs_aligned_depth"], d["needs_ir"], d["preferred_config"]

    assert described() == (True, True, False, COLOR_CONFIG)
    tracker.set_params({"image_source": "ir1"})
    assert (tracker.needs_color, tracker.needs_aligned_depth, tracker.needs_ir) == (False, False, True)
    assert described() == (False, False, True, IR1_CONFIG)
    with pytest.raises(ValueError):
        tracker.set_params({"image_source": "color", "num_hands": 0})  # rejected update keeps ir1
    assert described() == (False, False, True, IR1_CONFIG)
    tracker.set_params({"image_source": "color"})
    assert described() == (True, True, False, COLOR_CONFIG)

    # Instances never share or mutate the class-level defaults.
    tracker.preferred_config["color"] = "mutated"
    assert MediaPipeHandTracker.preferred_config == COLOR_CONFIG
    assert MediaPipeHandTracker().preferred_config == COLOR_CONFIG


def test_manager_state_advertises_streams_for_image_source():
    tracker, _ = fake_tracker(fake_result(synthetic_hand()))
    registry = TrackerRegistry(include_defaults=False)
    registry.register(tracker)
    manager = TrackerManager(registry)
    state = manager.update_config({"mode": "mediapipe_hand", "params": {"image_source": "ir1"}})
    mode = state["modes"]["mediapipe_hand"]
    assert (mode["needs_color"], mode["needs_aligned_depth"], mode["needs_ir"]) == (False, False, True)
    assert mode["preferred_config"] == IR1_CONFIG
    state = manager.update_config({"params": {"image_source": "color"}})
    mode = state["modes"]["mediapipe_hand"]
    assert (mode["needs_color"], mode["needs_aligned_depth"], mode["needs_ir"]) == (True, True, False)
    assert mode["preferred_config"] == COLOR_CONFIG


def test_timestamps_strictly_increase_across_loops_and_duplicates():
    tracker = MediaPipeHandTracker()
    stamps = [tracker._next_timestamp_ms(t) for t in (0.0, 0.0, 0.0166, 0.0333, 0.0333, 0.0, 0.0166, float("nan"))]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))
    assert stamps[6] - stamps[5] == 17  # spacing preserved after the clip loops back to t=0


def test_set_params_validates_atomically_and_rebuilds_landmarker():
    truth = synthetic_hand()
    tracker, fake = fake_tracker(fake_result(truth))
    before = tracker.get_params()
    for bad in (
        {"num_hands": 0}, {"num_hands": 1.5}, {"num_hands": True}, {"image_source": "ir2"},
        {"min_detection_confidence": 1.2}, {"pinch_threshold": "high"}, {"flip_handedness": 1},
        {"min_depth_m": 2.0, "max_depth_m": 1.0}, {"pinch_closed_m": 0.06}, {"depth_patch_px": -1},
        {"max_joint_offset_m": 0}, {"max_model_offset_m": -0.1}, {"model_path": "/etc/passwd"},
        {"num_hands": 1, "bogus": 3}, {"num_hands": 1, "min_tracking_confidence": float("nan")},
    ):
        with pytest.raises(ValueError):
            tracker.set_params(bad)
        assert tracker.get_params() == before
    assert tracker._landmarker is fake

    tracker.set_params({"pinch_threshold": 0.5, "depth_patch_px": 2.0})
    assert tracker._landmarker is fake  # geometry-only parameters keep MediaPipe's tracking state
    assert tracker.get_params()["depth_patch_px"] == 2
    tracker.set_params({"num_hands": 1})
    assert fake.closed and tracker._landmarker is None
    tracker._landmarker = fake2 = FakeLandmarker(None)
    tracker.reset()
    assert fake2.closed and tracker._landmarker is None


def test_ensure_model_does_not_download_custom_or_disabled(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        ensure_model(tmp_path / "missing.task")
    monkeypatch.setattr(mph, "DEFAULT_MODEL_PATH", tmp_path / "default.task")
    with pytest.raises(FileNotFoundError):
        ensure_model(download=False)
    (tmp_path / "custom.task").write_bytes(b"x")
    assert ensure_model(tmp_path / "custom.task") == tmp_path / "custom.task"


def test_missing_model_raises_cleanly_and_throttles_retries(tmp_path):
    tracker = MediaPipeHandTracker(tmp_path / "missing.task")
    frame = packet(synthetic_hand())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="unavailable"):
            tracker.process(frame, WorkspaceConfig())
    assert isinstance(tracker._init_error, FileNotFoundError)


# -- live HandLandmarker on the recorded D435 clip ------------------------------

live = pytest.mark.skipif(
    not (MODEL.is_file() and FIXTURE.is_file()), reason="needs cached model and /tmp/d435_fixture.npz",
)


@live
@pytest.mark.parametrize("source", ["color", "ir1"])
def test_live_landmarker_on_d435_fixture(source):
    clip = load_clip(FIXTURE)
    tracker = MediaPipeHandTracker(MODEL, auto_download=False)
    tracker.set_params({"image_source": source})
    player = iter(ClipPlayer(clip, fps=60, loop=True))
    frames = [next(player) for _ in range(len(clip) * 2)]  # loop the clip twice
    frames.insert(3, frames[3])                             # duplicate timestamp
    frames[0].aligned_depth = None                          # first frame after a mode switch
    frames[len(clip)].timestamp_s = 0.0                     # clock restart
    stamps, times, statuses = [], [], []
    try:
        for frame in frames:
            started = perf_counter()
            result = tracker.process(frame, WorkspaceConfig())
            times.append((perf_counter() - started) * 1000)
            stamps.append(result.debug["mp_timestamp_ms"])
            statuses.append(result.debug["status"])
            assert result.mode == "mediapipe_hand"
            json.dumps(result.debug, allow_nan=False)
    finally:
        tracker.close()
    assert all(b > a for a, b in zip(stamps, stamps[1:]))
    if source == "color":
        assert statuses[0] == "waiting_for_aligned_depth"
    assert set(statuses[1:]) <= {"ok", "no_hands", "outside_workspace", "no_valid_depth"}
    steady = times[1:]
    print(f"\nMediaPipe {source}: first frame {times[0]:.1f} ms (model load), "
          f"steady {np.mean(steady):.1f} ms/frame mean, {np.median(steady):.1f} median, "
          f"{max(steady):.1f} max over {len(steady)} frames")
    assert np.median(steady) < 200
