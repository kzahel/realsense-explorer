"""MediaPipe HandLandmarker lifted onto RealSense depth and mapped to OpenXR joints.

The module is split into pure geometry, which is unit-tested without a model or
a camera, and a thin MediaPipe adapter:

- ``lift_landmarks_to_3d`` samples depth under the 21 landmarks, anchors the
  hand on the palm, and replaces depth holes and background bleed with the
  palm depth plus MediaPipe's metric (world landmark) Z offsets.
- ``map_mediapipe_to_openxr`` turns 21 optical-frame points into a
  ``TrackedHand`` with all 26 OpenXR joints, joint orientations and pinch.
- ``MediaPipeHandTracker`` runs ``mediapipe.tasks.python.vision.HandLandmarker``
  in VIDEO mode on the color (or IR1) image and feeds the functions above.

All 3D output is in RealSense optical coordinates: +X right, +Y down, +Z
forward, meters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from threading import RLock
from time import monotonic, perf_counter
from typing import Any
import urllib.request

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import BaseTracker
from .filters import WorkspaceConfig, finite_number
from .protocol import (
    OPENXR_JOINT_NAMES, CameraIntrinsics, FramePacket, Quaternion, TrackedHand, TrackedTip,
    TrackerResult, Vec2, Vec3,
)

log = logging.getLogger("realsense-tracking")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path.home() / ".cache" / "realsense-explorer" / "hand_landmarker.task"

# MediaPipe hand landmark indices.
WRIST = 0
THUMB = (1, 2, 3, 4)            # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)            # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
PALM_ANCHORS = (WRIST, 5, 9, 13, 17)  # wrist + MCPs: rigid, broad, rarely over holes
NUM_LANDMARKS = 21

# The 21 bones of MediaPipe's hand drawing (see HandLandmarksConnections).
MEDIAPIPE_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# OpenXR has a metacarpal joint at the base of each finger's metacarpal bone,
# which MediaPipe does not report. Place it this fraction of the way from the
# wrist toward the finger's MCP knuckle.
METACARPAL_FRACTION = 0.35

_FINGERS = (("index", INDEX), ("middle", MIDDLE), ("ring", RING), ("little", PINKY))
_INDEX_TIP_SLOT = OPENXR_JOINT_NAMES.index("index_tip")


# --------------------------------------------------------------------------
# Depth lift
# --------------------------------------------------------------------------


@dataclass
class LiftedLandmarks:
    """21 landmarks deprojected into optical 3D coordinates."""

    points: NDArray[np.float64]       # (21, 3) meters, optical frame
    pixels: NDArray[np.float64]       # (21, 2) pixel coordinates in the intrinsics' image
    sampled_z: NDArray[np.float64]    # (21,) patch-median depth, NaN where no valid sample
    z_palm: float                     # robust palm anchor depth (meters)
    sources: tuple[str, ...]          # per landmark: "depth", "hole" or "outlier"
    anchor_count: int                 # landmarks that defined the depth anchor
    used_world_z: bool                # Z fallback came from metric world landmarks

    @property
    def hole_fallbacks(self) -> int:
        return self.sources.count("hole")

    @property
    def outlier_fallbacks(self) -> int:
        return self.sources.count("outlier")


def _sample_patch_depth(
    depth: NDArray[Any], depth_scale: float, col: float, row: float,
    radius: int, min_z: float, max_z: float,
) -> float:
    """Median of valid depth in a square patch, or NaN when the patch has none."""
    h, w = depth.shape[:2]
    if not (0 <= col < w and 0 <= row < h):
        return float("nan")
    c, r = int(col), int(row)
    patch = depth[max(r - radius, 0):r + radius + 1, max(c - radius, 0):c + radius + 1]
    z = patch.astype(np.float64, copy=False).ravel() * depth_scale
    z = z[(z >= min_z) & (z <= max_z)]
    return float(np.median(z)) if z.size else float("nan")


def lift_landmarks_to_3d(
    landmarks: ArrayLike,
    depth: NDArray[Any],
    depth_scale: float,
    intr: CameraIntrinsics,
    world_landmarks: ArrayLike | None = None,
    *,
    depth_patch_px: int = 3,
    min_z: float = 0.1,
    max_z: float = 2.0,
    max_joint_offset_m: float = 0.18,
    max_model_offset_m: float = 0.06,
    diagnostics: dict[str, Any] | None = None,
) -> LiftedLandmarks | None:
    """Lift MediaPipe's normalized landmarks onto a depth map.

    ``landmarks`` is (21, 3): normalized image x and y in [0, 1] and MediaPipe's
    relative z (wrist-relative, roughly the scale of normalized x, smaller is
    nearer). ``depth`` holds raw depth units (multiplied by ``depth_scale``)
    registered to the image MediaPipe saw; ``intr`` describes that image. A
    depth map of a different resolution but the same field of view (for
    example after decimation) is sampled at the scaled pixel.

    ``world_landmarks`` is MediaPipe's (21, 3) metric hand model in meters,
    camera-axis aligned with +Z away from the camera, like optical +Z.

    Each landmark takes the median of valid depth (``min_z``..``max_z``) within
    ``depth_patch_px`` pixels. The anchor is fit on the palm (wrist and the four
    MCPs): ``offset = median(sample - model_z)`` over anchors with depth, with a
    second pass dropping anchors farther than ``max_joint_offset_m`` from that
    fit. ``model_z`` is world landmark Z when available, otherwise MediaPipe's
    relative z scaled to meters by ``width * z_palm / fx`` (the size of one
    normalized x unit at the palm's depth).

    A landmark falls back to ``model_z + offset`` when its patch has no valid
    depth ("hole"), or when its sample is farther than ``max_joint_offset_m``
    from the palm depth or, with world landmarks, farther than
    ``max_model_offset_m`` (0 disables) from the model estimate ("outlier",
    typically background seen past a thin finger).

    Returns ``None`` when no landmark has valid depth, or when no anchor sample
    lies within ``max_joint_offset_m`` of the fit (for example two anchors at
    0.5 m and 1.0 m, whose median fit at 0.75 m agrees with neither): the hand's
    depth is then ambiguous, so it is dropped rather than synthesized at a depth
    nothing measured. When ``diagnostics`` is a dict, a rejection stores its
    ``"reason"`` (``"no_depth"`` or ``"anchor_disagreement"``) there, with the
    anchor samples for the latter.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    if lm.shape != (NUM_LANDMARKS, 3) or not np.isfinite(lm).all():
        raise ValueError("landmarks must be a finite (21, 3) array")
    world = None
    if world_landmarks is not None:
        world = np.asarray(world_landmarks, dtype=np.float64)
        if world.shape != (NUM_LANDMARKS, 3) or not np.isfinite(world).all():
            raise ValueError("world_landmarks must be a finite (21, 3) array")
    if depth is None or depth.ndim != 2:
        raise ValueError("depth must be a 2D array")

    u = lm[:, 0] * intr.width
    v = lm[:, 1] * intr.height
    dh, dw = depth.shape
    radius = max(int(depth_patch_px), 0)
    sampled = np.array([
        _sample_patch_depth(depth, depth_scale, lm[i, 0] * dw, lm[i, 1] * dh, radius, min_z, max_z)
        for i in range(NUM_LANDMARKS)
    ])
    valid = np.isfinite(sampled)
    if not valid.any():
        if diagnostics is not None:
            diagnostics["reason"] = "no_depth"
        return None

    anchors = np.array([i for i in PALM_ANCHORS if valid[i]], dtype=int)
    if anchors.size == 0:
        anchors = np.flatnonzero(valid)
    z_palm = float(np.median(sampled[anchors]))

    if world is not None:
        model_z = world[:, 2]
    else:
        model_z = lm[:, 2] * (intr.width * z_palm / intr.fx)

    offset = float(np.median(sampled[anchors] - model_z[anchors]))
    inliers = anchors[np.abs(sampled[anchors] - (model_z[anchors] + offset)) <= max_joint_offset_m]
    if inliers.size == 0:
        if diagnostics is not None:
            diagnostics["reason"] = "anchor_disagreement"
            diagnostics["anchor_landmarks"] = [int(i) for i in anchors]
            diagnostics["anchor_depth_m"] = [float(sampled[i]) for i in anchors]
        return None
    if inliers.size != anchors.size:
        anchors = inliers
        z_palm = float(np.median(sampled[anchors]))
        if world is None:
            model_z = lm[:, 2] * (intr.width * z_palm / intr.fx)
        offset = float(np.median(sampled[anchors] - model_z[anchors]))
    estimate = np.maximum(model_z + offset, 1e-3)

    z = np.empty(NUM_LANDMARKS)
    sources = []
    for i in range(NUM_LANDMARKS):
        s = sampled[i]
        if not np.isfinite(s):
            z[i] = estimate[i]
            sources.append("hole")
        elif abs(s - z_palm) > max_joint_offset_m or (
            world is not None and max_model_offset_m > 0 and abs(s - estimate[i]) > max_model_offset_m
        ):
            z[i] = estimate[i]
            sources.append("outlier")
        else:
            z[i] = s
            sources.append("depth")

    points = np.column_stack(((u - intr.ppx) * z / intr.fx, (v - intr.ppy) * z / intr.fy, z))
    return LiftedLandmarks(
        points=points, pixels=np.column_stack((u, v)), sampled_z=sampled, z_palm=z_palm,
        sources=tuple(sources), anchor_count=int(anchors.size), used_world_z=world is not None,
    )


# --------------------------------------------------------------------------
# OpenXR mapping
# --------------------------------------------------------------------------


def _normalize(v: NDArray[np.float64]) -> NDArray[np.float64] | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 and np.isfinite(n) else None


def _vec3(p: NDArray[np.float64]) -> Vec3:
    return (float(p[0]), float(p[1]), float(p[2]))


def mediapipe_to_openxr_joints(points: ArrayLike) -> dict[str, Vec3]:
    """Map 21 MediaPipe points to the 26 OpenXR joints, in OPENXR_JOINT_NAMES order."""
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (NUM_LANDMARKS, 3):
        raise ValueError("points must be a (21, 3) array")
    wrist = p[WRIST]
    out: dict[str, NDArray[np.float64]] = {
        "palm": (wrist + p[MIDDLE[0]]) / 2,
        "wrist": wrist,
        "thumb_metacarpal": p[THUMB[0]],
        "thumb_proximal": p[THUMB[1]],
        "thumb_distal": p[THUMB[2]],
        "thumb_tip": p[THUMB[3]],
    }
    for finger, (mcp, pip, dip, tip) in _FINGERS:
        out[f"{finger}_metacarpal"] = wrist + METACARPAL_FRACTION * (p[mcp] - wrist)
        out[f"{finger}_proximal"] = p[mcp]
        out[f"{finger}_intermediate"] = p[pip]
        out[f"{finger}_distal"] = p[dip]
        out[f"{finger}_tip"] = p[tip]
    return {name: _vec3(out[name]) for name in OPENXR_JOINT_NAMES}


def _matrix_to_quaternion(m: NDArray[np.float64]) -> Quaternion:
    """Rotation matrix (columns are the joint's X, Y, Z axes) to (x, y, z, w)."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        w, x, y, z = s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4
    q = np.array((x, y, z, w))
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _frame_from_x(z: NDArray[np.float64], lateral: NDArray[np.float64]) -> NDArray[np.float64] | None:
    x = _normalize(lateral - np.dot(lateral, z) * z)
    if x is None:
        return None
    y = np.cross(z, x)
    return np.column_stack((np.cross(y, z), y, z))


def _frame_from_y(z: NDArray[np.float64], dorsal: NDArray[np.float64]) -> NDArray[np.float64] | None:
    y = _normalize(dorsal - np.dot(dorsal, z) * z)
    if y is None:
        return None
    return np.column_stack((np.cross(y, z), y, z))


def _joint_frame(
    forward: NDArray[np.float64], dorsal: NDArray[np.float64], lateral: NDArray[np.float64],
    *, roll_from_lateral: bool,
) -> Quaternion | None:
    """OpenXR joint frame: -Z along the bone toward the fingertip, +Y out of the back of the hand.

    The roll comes from whichever palm axis stays perpendicular to the bone's
    flexion plane, so it rotates continuously as the joint bends:

    - Fingers flex in the plane of the palm's forward axis and its normal, so
      the palm normal swings through the bone during a curl (projecting it
      would flip the roll 180 degrees once the finger passes 90 degrees). The
      palm's lateral axis stays perpendicular to that plane: it becomes the
      joint's X and +Y = Z x X follows the finger's back through the curl.
    - The thumb flexes across the palm, roughly within the palm plane, where the
      lateral axis is the one that swings through the bone; its roll comes from
      the palm normal (``roll_from_lateral=False``), as do palm and wrist.

    The other axis is a fallback for a bone parallel to the primary one.
    """
    z = _normalize(-forward)
    if z is None:
        return None
    if roll_from_lateral:
        m = _frame_from_x(z, lateral)
        if m is None:
            m = _frame_from_y(z, dorsal)
    else:
        m = _frame_from_y(z, dorsal)
        if m is None:
            m = _frame_from_x(z, lateral)
    return None if m is None else _matrix_to_quaternion(m)


def compute_joint_orientations(joints: Mapping[str, Vec3], side: str = "right") -> dict[str, Quaternion]:
    """Quaternions (x, y, z, w) in the optical frame for every joint whose bone is non-degenerate.

    Follows XR_EXT_hand_tracking: each joint's -Z points along its bone toward
    the fingertip (tips reuse the distal bone, palm and wrist point toward the
    middle finger's knuckle) and +Y points out of the back of the hand. Finger
    joints take their X from the palm's lateral (index-to-little) axis so the
    roll stays continuous through a full curl; palm, wrist and thumb take +Y
    from the palm normal (see ``_joint_frame``). ``side`` decides which way the
    palm normal and lateral axis face; ``"unknown"`` is treated as right.
    """
    p = {name: np.asarray(xyz, dtype=np.float64) for name, xyz in joints.items()}
    wrist = p["wrist"]
    to_index = p["index_proximal"] - wrist
    to_little = p["little_proximal"] - wrist
    dorsal = _normalize(np.cross(to_little, to_index))
    lateral = _normalize(p["little_proximal"] - p["index_proximal"])
    if dorsal is None or lateral is None:
        return {}
    if side == "left":
        dorsal, lateral = -dorsal, -lateral
    # Joint X points toward the little finger on a right hand and toward the
    # thumb on a left hand (X = Y x Z), matching the lateral axis above.

    bones: dict[str, tuple[str, str]] = {
        "palm": ("wrist", "middle_proximal"),
        "wrist": ("wrist", "middle_proximal"),
        "thumb_metacarpal": ("thumb_metacarpal", "thumb_proximal"),
        "thumb_proximal": ("thumb_proximal", "thumb_distal"),
        "thumb_distal": ("thumb_distal", "thumb_tip"),
        "thumb_tip": ("thumb_distal", "thumb_tip"),
    }
    for finger, _ in _FINGERS:
        chain = ("metacarpal", "proximal", "intermediate", "distal", "tip")
        for a, b in zip(chain, chain[1:]):
            bones[f"{finger}_{a}"] = (f"{finger}_{a}", f"{finger}_{b}")
        bones[f"{finger}_tip"] = (f"{finger}_distal", f"{finger}_tip")

    out = {}
    for name in OPENXR_JOINT_NAMES:
        start, end = bones[name]
        q = _joint_frame(
            p[end] - p[start], dorsal, lateral, roll_from_lateral=not name.startswith(("palm", "wrist", "thumb")),
        )
        if q is not None and all(np.isfinite(q)):
            out[name] = q
    return out


def pinch_from_joints(
    joints: Mapping[str, Vec3], *, pinch_closed_m: float = 0.015, pinch_open_m: float = 0.055,
    pinch_threshold: float = 0.75,
) -> tuple[float, bool, float]:
    """Return (strength, pinching, thumb-index distance in meters).

    Strength is 1 at or below ``pinch_closed_m``, 0 at or above
    ``pinch_open_m`` and linear between (Realsim's xr-hands contract).
    """
    d = float(np.linalg.norm(np.subtract(joints["thumb_tip"], joints["index_tip"])))
    strength = float(np.clip((pinch_open_m - d) / (pinch_open_m - pinch_closed_m), 0.0, 1.0))
    return strength, strength >= pinch_threshold, d


def map_mediapipe_to_openxr(
    points: ArrayLike,
    intr: CameraIntrinsics | None = None,
    *,
    side: str = "unknown",
    confidence: float = 1.0,
    source_stream: str = "color",
    pinch_closed_m: float = 0.015,
    pinch_open_m: float = 0.055,
    pinch_threshold: float = 0.75,
) -> TrackedHand:
    """Build a ``TrackedHand`` from 21 optical-frame MediaPipe points.

    ``intr`` describes ``source_stream``'s image. Every one of the 26 OpenXR
    joints is projected into it for ``landmarks_2d``, in ``OPENXR_JOINT_NAMES``
    order like every tracker on the wire, so ``landmarks_2d[10]`` is the index
    tip and equals ``tip.pixel``. For landmarks lifted from that image the
    projection reproduces MediaPipe's pixel; the synthesized metacarpals land
    on their 3D position. Without ``intr`` (or when a joint cannot be
    projected) both are ``None``.
    """
    joints = mediapipe_to_openxr_joints(points)
    orientations = compute_joint_orientations(joints, side)
    strength, pinching, _ = pinch_from_joints(
        joints, pinch_closed_m=pinch_closed_m, pinch_open_m=pinch_open_m, pinch_threshold=pinch_threshold,
    )
    tip = np.asarray(joints["index_tip"])
    direction = _normalize(tip - np.asarray(joints["index_distal"]))
    landmarks_2d: list[Vec2] | None = None
    if intr is not None:
        projected = [intr.project(*joints[name]) for name in OPENXR_JOINT_NAMES]
        if all(pt is not None for pt in projected):
            landmarks_2d = [(float(u), float(v)) for u, v in projected]  # type: ignore[misc]
    return TrackedHand(
        tip=TrackedTip(
            position=joints["index_tip"],
            direction=_vec3(direction) if direction is not None else None,
            pixel=landmarks_2d[_INDEX_TIP_SLOT] if landmarks_2d else None,
            source_stream=source_stream,
            confidence=float(confidence),
        ),
        side=side,
        pinch_strength=strength,
        pinching=pinching,
        joints=joints,
        joint_orientations=orientations,
        landmarks_2d=landmarks_2d,
        confidence=float(confidence),
    )


# --------------------------------------------------------------------------
# MediaPipe adapter
# --------------------------------------------------------------------------


@dataclass
class HandDetection:
    landmarks: NDArray[np.float64]              # (21, 3) normalized x, y, relative z
    world_landmarks: NDArray[np.float64] | None  # (21, 3) meters
    side: str                                    # "left", "right" or "unknown"
    score: float
    mediapipe_label: str


def handedness_to_side(label: str, flip_handedness: bool = False) -> str:
    """Map MediaPipe's "Left"/"Right" to "left"/"right".

    The MediaPipe Tasks ``hand_landmarker.task`` model labels the anatomical
    hand in an unmirrored image (it calls the unmirrored hands of MediaPipe's
    ``right_hands.jpg`` sample "Right"), unlike the legacy ``mp.solutions``
    graph, which assumed a mirrored selfie view. RealSense frames are not
    mirrored, so the label is kept as is by default. Pass
    ``flip_handedness=True`` for horizontally mirrored input (a selfie webcam).
    """
    side = label.strip().lower()
    if side not in ("left", "right"):
        return "unknown"
    if flip_handedness:
        side = "right" if side == "left" else "left"
    return side


def extract_detections(result: Any, flip_handedness: bool = False) -> list[HandDetection]:
    """Convert a ``HandLandmarkerResult`` into arrays."""
    hands = getattr(result, "hand_landmarks", None) or []
    worlds = getattr(result, "hand_world_landmarks", None) or []
    handedness = getattr(result, "handedness", None) or []
    detections = []
    for i, hand in enumerate(hands):
        if len(hand) != NUM_LANDMARKS:
            continue
        lm = np.array([(p.x, p.y, p.z) for p in hand], dtype=np.float64)
        if not np.isfinite(lm).all():
            continue
        world = None
        if i < len(worlds) and len(worlds[i]) == NUM_LANDMARKS:
            world = np.array([(p.x, p.y, p.z) for p in worlds[i]], dtype=np.float64)
            if not np.isfinite(world).all():
                world = None
        label, score = "", 1.0
        if i < len(handedness) and handedness[i]:
            category = handedness[i][0]
            label = category.category_name or category.display_name or ""
            score = float(category.score) if category.score is not None else 1.0
        detections.append(HandDetection(lm, world, handedness_to_side(label, flip_handedness), score, label))
    return detections


def ensure_model(model_path: str | os.PathLike[str] | None = None, *, download: bool = True) -> Path:
    """Return a local HandLandmarker model, downloading the default one if needed."""
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"hand landmarker model not found: {path}")
        return path
    path = DEFAULT_MODEL_PATH
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(f"hand landmarker model not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".part{os.getpid()}")
    log.info("downloading %s to %s", MODEL_URL, path)
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 16):
                out.write(chunk)
        if partial.stat().st_size < 1 << 20:
            raise RuntimeError("downloaded hand landmarker model is truncated")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


_LANDMARKER_PARAMS = frozenset({
    "num_hands", "min_detection_confidence", "min_presence_confidence", "min_tracking_confidence", "image_source",
})


class MediaPipeHandTracker(BaseTracker):
    name = "mediapipe_hand"
    label = "MediaPipe hand (60 Hz)"
    description = (
        "21-landmark MediaPipe HandLandmarker lifted onto aligned RealSense depth, mapped to 26 OpenXR joints."
    )
    needs_color = True
    needs_aligned_depth = True
    needs_ir = False
    preferred_config = {"depth": "640x480@60", "color": "640x480@60", "ir": False, "imu": False}

    IMAGE_SOURCES = ("color", "ir1")
    INIT_RETRY_S = 5.0
    # Streams each image source needs; the instance attributes follow image_source.
    STREAM_REQUIREMENTS: dict[str, dict[str, Any]] = {
        "color": {
            "needs_color": True, "needs_aligned_depth": True, "needs_ir": False,
            "preferred_config": {"depth": "640x480@60", "color": "640x480@60", "ir": False, "imu": False},
        },
        "ir1": {
            "needs_color": False, "needs_aligned_depth": False, "needs_ir": True,
            "preferred_config": {"depth": "640x480@60", "color": None, "ir": True, "imu": False},
        },
    }

    def __init__(self, model_path: str | os.PathLike[str] | None = None, *, auto_download: bool = True) -> None:
        self.model_path = model_path
        self.auto_download = auto_download
        self._params: dict[str, Any] = {
            "image_source": "color",
            "num_hands": 2,
            "min_detection_confidence": 0.5,
            "min_presence_confidence": 0.5,
            "min_tracking_confidence": 0.5,
            "flip_handedness": False,
            "depth_patch_px": 3,
            "min_depth_m": 0.1,
            "max_depth_m": 2.0,
            "max_joint_offset_m": 0.18,
            "max_model_offset_m": 0.06,
            "pinch_closed_m": 0.015,
            "pinch_open_m": 0.055,
            "pinch_threshold": 0.75,
        }
        self._lock = RLock()
        self._landmarker: Any = None
        self._mp: Any = None
        self._init_error: Exception | None = None
        self._init_failed_at = 0.0
        self._last_ts_ms: int | None = None
        self._ts_offset_ms = 0
        self._apply_stream_requirements()

    def _apply_stream_requirements(self) -> None:
        """Advertise the streams the current image source needs (read by TrackerRegistry.describe)."""
        spec = self.STREAM_REQUIREMENTS[self._params["image_source"]]
        self.needs_color = spec["needs_color"]
        self.needs_aligned_depth = spec["needs_aligned_depth"]
        self.needs_ir = spec["needs_ir"]
        self.preferred_config = dict(spec["preferred_config"])

    # -- parameters ---------------------------------------------------------

    def get_params(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._params)

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, Mapping):
            raise ValueError("params must be an object")
        with self._lock:
            unknown = params.keys() - self._params.keys()
            if unknown:
                raise ValueError(f"unknown {self.name} parameter(s): {', '.join(sorted(map(str, unknown)))}")
            candidate = dict(self._params)
            for key, value in params.items():
                candidate[key] = self._validate(key, value)
            if candidate["min_depth_m"] >= candidate["max_depth_m"]:
                raise ValueError("min_depth_m must be less than max_depth_m")
            if candidate["pinch_closed_m"] >= candidate["pinch_open_m"]:
                raise ValueError("pinch_closed_m must be less than pinch_open_m")
            if any(candidate[key] != self._params[key] for key in _LANDMARKER_PARAMS):
                self._close_landmarker()
            self._params = candidate
            self._apply_stream_requirements()
            return dict(self._params)

    @classmethod
    def _validate(cls, key: str, value: Any) -> Any:
        if key == "image_source":
            if value not in cls.IMAGE_SOURCES:
                raise ValueError(f"image_source must be one of {', '.join(cls.IMAGE_SOURCES)}")
            return value
        if key == "flip_handedness":
            if not isinstance(value, bool):
                raise ValueError("flip_handedness must be a boolean")
            return value
        if key in ("num_hands", "depth_patch_px"):
            number = finite_number(key, value)
            if not number.is_integer():
                raise ValueError(f"{key} must be an integer")
            lo, hi = (1, 4) if key == "num_hands" else (0, 15)
            if not lo <= number <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
            return int(number)
        number = finite_number(key, value)
        if key in ("min_detection_confidence", "min_presence_confidence", "min_tracking_confidence", "pinch_threshold"):
            if not 0 <= number <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        elif key == "max_model_offset_m":
            if number < 0:
                raise ValueError(f"{key} must be nonnegative")
        elif number <= 0:
            raise ValueError(f"{key} must be positive")
        return number

    # -- lifecycle ----------------------------------------------------------

    def reset(self) -> None:
        """Drop MediaPipe's tracking state; the landmarker is rebuilt on the next frame."""
        with self._lock:
            self._close_landmarker()
            self._init_error = None

    def close(self) -> None:
        self.reset()

    def _close_landmarker(self) -> None:
        landmarker, self._landmarker = self._landmarker, None
        self._last_ts_ms, self._ts_offset_ms = None, 0
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:  # pragma: no cover - best effort
                log.exception("closing HandLandmarker failed")

    def _ensure_landmarker(self) -> Any:
        if self._landmarker is not None:
            return self._landmarker
        if self._init_error is not None and monotonic() - self._init_failed_at < self.INIT_RETRY_S:
            raise RuntimeError(f"MediaPipe HandLandmarker unavailable: {self._init_error}")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            path = ensure_model(self.model_path, download=self.auto_download)
            p = self._params
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=p["num_hands"],
                min_hand_detection_confidence=p["min_detection_confidence"],
                min_hand_presence_confidence=p["min_presence_confidence"],
                min_tracking_confidence=p["min_tracking_confidence"],
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            self._init_error, self._init_failed_at = exc, monotonic()
            raise RuntimeError(f"MediaPipe HandLandmarker unavailable: {exc}") from exc
        self._mp = mp
        self._init_error = None
        self._last_ts_ms, self._ts_offset_ms = None, 0
        return self._landmarker

    def _next_timestamp_ms(self, timestamp_s: float) -> int:
        """Strictly increasing integer milliseconds, preserving spacing after clock jumps."""
        raw = int(round(timestamp_s * 1000)) if np.isfinite(timestamp_s) else 0
        ts = raw + self._ts_offset_ms
        if self._last_ts_ms is not None and ts <= self._last_ts_ms:
            self._ts_offset_ms += self._last_ts_ms + 1 - ts
            ts = self._last_ts_ms + 1
        self._last_ts_ms = ts
        return ts

    def _make_image(self, rgb: NDArray[np.uint8]) -> Any:
        return self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    # -- inference ----------------------------------------------------------

    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        with self._lock:
            return self._process(packet, workspace)

    def _process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        started = perf_counter()
        p = dict(self._params)
        source = p["image_source"]
        debug: dict[str, Any] = {
            "status": "ok",
            "image_source": source,
            "landmarks_2d_layout": "openxr_26",
            "hands_detected": 0,
            "hands_emitted": 0,
            "hole_fallbacks": 0,
            "outlier_fallbacks": 0,
        }
        result = TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000, 0.0, [], debug)

        if source == "color":
            image, depth, intr = packet.color, packet.aligned_depth, packet.color_intr
            depth_status = "waiting_for_aligned_depth"
            if image is None:
                debug["status"] = "waiting_for_color"
                return self._finish(result, started)
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError("color must be an RGB uint8 (height, width, 3) image")
            rgb = image
        else:
            image, depth, intr = packet.ir1, packet.depth, packet.depth_intr
            depth_status = "waiting_for_depth"
            if image is None:
                debug["status"] = "waiting_for_ir1"
                return self._finish(result, started)
            if image.ndim != 2 or image.dtype != np.uint8:
                raise ValueError("ir1 must be a uint8 (height, width) image")
            rgb = np.repeat(image[..., None], 3, axis=-1)
        img_h, img_w = image.shape[:2]

        landmarker = self._ensure_landmarker()
        ts_ms = self._next_timestamp_ms(packet.timestamp_s)
        debug["mp_timestamp_ms"] = ts_ms
        infer_started = perf_counter()
        mp_result = landmarker.detect_for_video(self._make_image(rgb), ts_ms)
        debug["inference_ms"] = (perf_counter() - infer_started) * 1000
        detections = extract_detections(mp_result, p["flip_handedness"])
        debug["hands_detected"] = len(detections)
        # Raw MediaPipe landmarks in its 21-point order (MEDIAPIPE_HAND_CONNECTIONS),
        # per detection; emitted hands carry OpenXR-ordered landmarks_2d instead.
        debug["mediapipe_landmarks_2d"] = [
            [(float(x * img_w), float(y * img_h)) for x, y in d.landmarks[:, :2]] for d in detections
        ]
        debug["handedness"] = [
            {"side": d.side, "mediapipe_label": d.mediapipe_label, "score": d.score} for d in detections
        ]
        # Inference still runs without depth (e.g. the first frames after a mode
        # switch, before alignment starts) so MediaPipe's tracking stays warm.
        if depth is None:
            debug["status"] = depth_status
            return self._finish(result, started)
        if intr is None:
            debug["status"] = "waiting_for_intrinsics"
            return self._finish(result, started)
        if not detections:
            debug["status"] = "no_hands"
            return self._finish(result, started)
        if depth.ndim != 2:
            raise ValueError("depth must be a (height, width) array")

        palm_depths: list[float | None] = []
        lift_rejections: list[dict[str, Any] | None] = []
        outside = without_depth = 0
        for d in detections:
            diagnostics: dict[str, Any] = {}
            lifted = lift_landmarks_to_3d(
                d.landmarks, depth, packet.depth_scale, intr, d.world_landmarks,
                depth_patch_px=p["depth_patch_px"], min_z=p["min_depth_m"], max_z=p["max_depth_m"],
                max_joint_offset_m=p["max_joint_offset_m"], max_model_offset_m=p["max_model_offset_m"],
                diagnostics=diagnostics,
            )
            if lifted is None:
                without_depth += 1
                palm_depths.append(None)
                lift_rejections.append(diagnostics)
                continue
            palm_depths.append(lifted.z_palm)
            lift_rejections.append(None)
            debug["hole_fallbacks"] += lifted.hole_fallbacks
            debug["outlier_fallbacks"] += lifted.outlier_fallbacks
            hand = map_mediapipe_to_openxr(
                lifted.points, intr, side=d.side, confidence=d.score, source_stream=source,
                pinch_closed_m=p["pinch_closed_m"], pinch_open_m=p["pinch_open_m"],
                pinch_threshold=p["pinch_threshold"],
            )
            joints = hand.joints or {}
            if not (workspace.contains(joints["index_tip"]) or workspace.contains(joints["palm"])):
                outside += 1
                continue
            result.hands.append(hand)

        debug["palm_depth_m"] = palm_depths
        debug["lift_rejections"] = lift_rejections
        debug["hands_anchor_rejected"] = sum(
            1 for r in lift_rejections if r and r.get("reason") == "anchor_disagreement"
        )
        debug["hands_outside_workspace"] = outside
        debug["hands_without_depth"] = without_depth
        debug["hands_emitted"] = len(result.hands)
        if not result.hands:
            debug["status"] = "no_valid_depth" if without_depth == len(detections) else "outside_workspace"
        return self._finish(result, started)

    @staticmethod
    def _finish(result: TrackerResult, started: float) -> TrackerResult:
        result.compute_ms = (perf_counter() - started) * 1000
        return result


__all__: Sequence[str] = (
    "MODEL_URL", "DEFAULT_MODEL_PATH", "MEDIAPIPE_HAND_CONNECTIONS", "PALM_ANCHORS", "HandDetection",
    "LiftedLandmarks", "MediaPipeHandTracker", "compute_joint_orientations", "ensure_model",
    "extract_detections", "handedness_to_side", "lift_landmarks_to_3d", "map_mediapipe_to_openxr",
    "mediapipe_to_openxr_joints", "pinch_from_joints",
)
