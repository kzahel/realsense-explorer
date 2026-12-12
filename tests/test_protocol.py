import json
from types import SimpleNamespace

import numpy as np
import pytest

from tracking.protocol import (
    OPENXR_JOINT_NAMES, PROTOCOL_VERSION, CameraIntrinsics, TrackedHand, TrackedTip,
    TrackerResult, build_wire_message,
)


def test_openxr_joint_order():
    assert OPENXR_JOINT_NAMES == (
        "palm", "wrist",
        "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip",
        "index_metacarpal", "index_proximal", "index_intermediate", "index_distal", "index_tip",
        "middle_metacarpal", "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
        "ring_metacarpal", "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
        "little_metacarpal", "little_proximal", "little_intermediate", "little_distal", "little_tip",
    )


def test_pinhole_projection():
    intr = CameraIntrinsics.from_array([640, 480, 400, 410, 312, 252])
    assert CameraIntrinsics.from_rs(SimpleNamespace(**vars(intr))) == intr
    xyz = intr.deproject(320, 240, 0.55)
    assert xyz == pytest.approx((0.011, -0.01609756, 0.55))
    assert intr.project(*xyz) == pytest.approx((320, 240))
    assert intr.project(1, 1, 0) is None
    assert intr.project(1, 1, -0.5) is None
    assert intr.project(1, 1, float("inf")) is None


def test_wire_schema_and_numpy_sanitization():
    tip = TrackedTip(
        (np.float32(0.125), np.float64(np.nan), np.float64(np.inf)),
        direction=(0.0, 0.0, 1.0), pixel=(np.int16(300), np.int16(240)),
    )
    hand = TrackedHand(
        tip=tip, side="right", pinch_strength=np.float64(0.5), pinching=np.bool_(True),
        landmarks_2d=[(12.0, 34.0)], joints={"index_tip": tip.position},
        joint_orientations={"index_tip": (0.0, 0.0, 0.0, 1.0)},
    )
    result = TrackerResult("sim", np.uint64(42), np.float64(20.5), 0.1, [hand], {
        "array": np.array([[1, -np.inf]]),
        "zero_dimensional": np.array(np.nan),
        "longdouble": np.longdouble(0.5),
    })
    wire = build_wire_message(result, workspace={"min_z": np.float32(0.25)}, mount={}, metrics={})
    assert json.loads(json.dumps(wire, allow_nan=False)) == wire
    assert wire == {
        "protocol": PROTOCOL_VERSION,
        "type": "hand_frame",
        "mode": "sim",
        "frame_id": 42,
        "timestamp_ms": 20.5,
        "compute_ms": 0.1,
        "workspace": {"min_z": 0.25},
        "mount": {},
        "metrics": {},
        "hands": [{
            "side": "right",
            "tip": {
                "position": [0.125, None, None],
                "direction": [0.0, 0.0, 1.0],
                "pixel": [300, 240],
                "source_stream": "depth",
                "confidence": 1.0,
            },
            "pinch_strength": 0.5,
            "pinching": True,
            "joints": {"index_tip": [0.125, None, None]},
            "joint_orientations": {"index_tip": [0.0, 0.0, 0.0, 1.0]},
            "landmarks_2d": [[12.0, 34.0]],
            "confidence": 1.0,
        }],
        "debug": {"array": [[1.0, None]], "zero_dimensional": None, "longdouble": 0.5},
    }
