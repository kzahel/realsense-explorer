"""Camera-space tracking data and its JSON representation."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

PROTOCOL_VERSION = "realsim-hand-v1"
OPENXR_JOINT_NAMES = (
    "palm", "wrist",
    "thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip",
    "index_metacarpal", "index_proximal", "index_intermediate", "index_distal", "index_tip",
    "middle_metacarpal", "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
    "ring_metacarpal", "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
    "little_metacarpal", "little_proximal", "little_intermediate", "little_distal", "little_tip",
)

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]  # OpenXR order (x, y, z, w)


class _IntrinsicsLike(Protocol):
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics in pixels, with optical coordinates in meters."""

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float

    def deproject(self, u: float, v: float, z_m: float) -> Vec3:
        return ((u - self.ppx) * z_m / self.fx, (v - self.ppy) * z_m / self.fy, z_m)

    def project(self, x: float, y: float, z: float) -> Vec2 | None:
        if z <= 0 or not all(map(isfinite, (x, y, z))):
            return None
        u, v = self.fx * (x / z) + self.ppx, self.fy * (y / z) + self.ppy
        return (u, v) if isfinite(u) and isfinite(v) else None

    @classmethod
    def from_array(cls, arr: ArrayLike) -> "CameraIntrinsics":
        w, h, fx, fy, ppx, ppy = map(float, np.asarray(arr).reshape(6))
        if not all(map(isfinite, (w, h, fx, fy, ppx, ppy))):
            raise ValueError("intrinsics must be finite")
        if w <= 0 or h <= 0 or not (w.is_integer() and h.is_integer()) or fx <= 0 or fy <= 0:
            raise ValueError("intrinsics require positive image dimensions and focal lengths")
        return cls(int(w), int(h), fx, fy, ppx, ppy)

    @classmethod
    def from_rs(cls, intr: _IntrinsicsLike) -> "CameraIntrinsics":
        return cls(intr.width, intr.height, intr.fx, intr.fy, intr.ppx, intr.ppy)

    def to_array(self) -> NDArray[np.float64]:
        return np.array((self.width, self.height, self.fx, self.fy, self.ppx, self.ppy), dtype=np.float64)


@dataclass
class FramePacket:
    timestamp_s: float
    frame_id: int
    depth: NDArray[Any] | None
    depth_scale: float = 0.001
    depth_intr: CameraIntrinsics | None = None
    color: NDArray[Any] | None = None
    color_intr: CameraIntrinsics | None = None
    aligned_depth: NDArray[Any] | None = None
    ir1: NDArray[Any] | None = None
    ir2: NDArray[Any] | None = None


@dataclass
class TrackedTip:
    position: Vec3
    direction: Vec3 | None = None
    pixel: Vec2 | None = None
    source_stream: str = "depth"
    confidence: float = 1.0


@dataclass
class TrackedHand:
    tip: TrackedTip
    side: str = "unknown"
    pinch_strength: float = 0.0
    pinching: bool = False
    joints: dict[str, Vec3] | None = None
    joint_orientations: dict[str, Quaternion] | None = None
    landmarks_2d: list[Vec2] | None = None
    confidence: float = 1.0


@dataclass
class TrackerResult:
    mode: str
    frame_id: int
    timestamp_ms: float
    compute_ms: float
    hands: list[TrackedHand]
    debug: dict[str, Any]


def json_value(value: Any) -> Any:
    """Convert arrays and scalars recursively, using null for non-finite floats."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if isfinite(number) else None
    if isinstance(value, np.generic):
        primitive = value.item()
        if not isinstance(primitive, np.generic):
            return json_value(primitive)
    if isinstance(value, (TrackedHand, TrackedTip)):
        return {field.name: json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("wire object keys must be strings")
            output[str(key)] = json_value(item)
        return output
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    raise TypeError(f"unsupported wire value {type(value).__name__}")


def build_wire_message(
    result: TrackerResult,
    *,
    workspace: Mapping[str, Any],
    mount: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    return json_value({
        "protocol": PROTOCOL_VERSION,
        "type": "hand_frame",
        "mode": result.mode,
        "frame_id": result.frame_id,
        "timestamp_ms": result.timestamp_ms,
        "compute_ms": result.compute_ms,
        "workspace": workspace,
        "mount": mount,
        "metrics": metrics,
        "hands": result.hands,
        "debug": result.debug,
    })
