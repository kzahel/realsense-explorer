"""Tracker extension points, two built-in modes, and the frame manager."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
import logging
from math import cos, dist, isfinite, pi, sin
from threading import Lock, RLock
from time import perf_counter
from typing import Any

log = logging.getLogger("realsense-tracking")

from .filters import MountConfig, OneEuroFilter3D, TrackingMetrics, WorkspaceConfig, finite_number
from .protocol import (
    OPENXR_JOINT_NAMES, PROTOCOL_VERSION, CameraIntrinsics, FramePacket, TrackedHand,
    TrackedTip, TrackerResult, Vec3, build_wire_message, json_value,
)


class BaseTracker(ABC):
    """Consume frame data synchronously and return positions in optical coordinates."""

    name: str
    label: str
    description: str
    needs_color: bool = False
    needs_aligned_depth: bool = False
    needs_ir: bool = False
    preferred_config: dict[str, Any] | None = None

    @abstractmethod
    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        """Run inference in camera coordinates. Stream arrays are borrowed for this call.

        ``TrackerManager`` serializes ``process``, ``set_params`` and ``reset``, but
        ``get_params`` may run concurrently with ``process``.
        """

    def get_params(self) -> dict[str, Any]:
        return {}

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply a partial update atomically, then return current params."""
        if params:
            raise ValueError(f"{self.name} has no tracker parameters")
        return self.get_params()

    def reset(self) -> None:
        """Clear per-session tracking history while retaining configuration."""


class OffTracker(BaseTracker):
    name = "off"
    label = "Off"
    description = "Hand tracking disabled."

    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000, 0.0, [], {})


class SimHandTracker(BaseTracker):
    name = "sim"
    label = "Simulated hand"
    description = "A moving right hand with a repeating thumb-index pinch."

    _intrinsics = CameraIntrinsics(640, 480, 420, 420, 320, 240)
    # Base X, base Y, finger fan (radians), and phalanx lengths in meters.
    _fingers = (
        ("index", -0.028, -0.031, -0.12, (0.039, 0.024, 0.018)),
        ("middle", -0.009, -0.038, -0.02, (0.044, 0.027, 0.019)),
        ("ring", 0.011, -0.034, 0.10, (0.041, 0.025, 0.017)),
        ("little", 0.030, -0.026, 0.24, (0.029, 0.019, 0.015)),
    )

    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        t = packet.timestamp_s
        strength = (1 - cos(2 * pi * t / 3)) / 2
        local: dict[str, Vec3] = {"palm": (0.0, 0.0, 0.0), "wrist": (0.0, 0.042, 0.0)}
        for finger, x, y, fan, lengths in self._fingers:
            local[f"{finger}_metacarpal"] = (x * 0.65, 0.029, 0.003)
            z = 0.0
            local[f"{finger}_proximal"] = (x, y, z)
            curl = 0.17 + 0.10 * sin(2 * t + fan) + (0.78 * strength if finger == "index" else 0.0)
            for i, (joint, length) in enumerate(zip(("intermediate", "distal", "tip"), lengths)):
                bend = curl * (1 + 0.55 * i)
                reach = length * cos(bend)
                x += reach * sin(fan)
                y -= reach * cos(fan)
                z -= length * sin(bend)
                local[f"{finger}_{joint}"] = (x, y, z)

        ix, iy, iz = local["index_tip"]
        local["thumb_metacarpal"] = (-0.023, 0.020, -0.006)
        local["thumb_proximal"] = (-0.049, -0.002, -0.011 - 0.017 * strength)
        local["thumb_distal"] = (-0.064 + 0.016 * strength, -0.026, -0.014 - 0.036 * strength)
        local["thumb_tip"] = (
            -0.074 * (1 - strength) + (ix - 0.003) * strength,
            -0.043 * (1 - strength) + iy * strength,
            -0.019 * (1 - strength) + iz * strength,
        )
        roll = 0.25 * sin(1.3 * t)
        c, s = cos(roll), sin(roll)
        cx, cy, cz = 0.10 * sin(1.7 * t), 0.055 + 0.03 * sin(1.1 * t), 0.52 + 0.055 * cos(1.4 * t)
        joints = {}
        for name in OPENXR_JOINT_NAMES:
            x, y, z = local[name]
            joints[name] = (cx + c * x - s * y, cy + s * x + c * y, cz + z)
        tip = joints["index_tip"]
        result = TrackerResult(self.name, packet.frame_id, t * 1000, 0.0, [], {})
        if not workspace.contains(tip):
            return result
        intr = packet.depth_intr or self._intrinsics
        landmarks = [intr.project(*joints[name]) for name in OPENXR_JOINT_NAMES]
        points = [point for point in landmarks if point is not None]
        distal = joints["index_distal"]
        length = dist(tip, distal)
        direction = ((tip[0] - distal[0]) / length, (tip[1] - distal[1]) / length, (tip[2] - distal[2]) / length)
        result.hands.append(TrackedHand(
            side="right",
            tip=TrackedTip(tip, direction=direction, pixel=landmarks[10]),
            joints=joints,
            landmarks_2d=points if len(points) == len(OPENXR_JOINT_NAMES) else None,
            pinch_strength=strength,
            pinching=strength >= 0.8,
        ))
        return result


class TrackerRegistry:
    def __init__(self, *, include_defaults: bool = True) -> None:
        self._trackers: dict[str, BaseTracker] = {}
        self.register(OffTracker())
        if include_defaults:
            from .depth_tip import DepthTipTracker
            from .marker import MarkerStylusTracker
            from .mediapipe_hand import MediaPipeHandTracker
            self.register(DepthTipTracker())
            self.register(MediaPipeHandTracker())
            self.register(MarkerStylusTracker())
        self.register(SimHandTracker())

    def register(self, tracker: BaseTracker) -> None:
        if tracker.name in self._trackers:
            raise ValueError(f"tracker {tracker.name!r} is already registered")
        self._trackers[tracker.name] = tracker

    def get(self, name: str) -> BaseTracker:
        try:
            return self._trackers[name]
        except KeyError as exc:
            raise ValueError(f"unknown tracking mode {name!r}") from exc

    def describe(self) -> dict[str, Any]:
        return {
            name: {
                "label": tracker.label,
                "description": tracker.description,
                "needs_color": tracker.needs_color,
                "needs_aligned_depth": tracker.needs_aligned_depth,
                "needs_ir": tracker.needs_ir,
                "preferred_config": tracker.preferred_config,
            }
            for name, tracker in self._trackers.items()
        }


class PendingFrame:
    """A tracker result (or error) awaiting publication by ``TrackerManager.commit_frame``."""

    __slots__ = ("packet", "generation", "started", "result", "error")

    def __init__(
        self, packet: FramePacket, generation: int, started: float, *,
        result: TrackerResult | None = None, error: Exception | None = None,
    ) -> None:
        self.packet, self.generation, self.started = packet, generation, started
        self.result, self.error = result, error


HandKey = tuple[str, int]
FilterKey = tuple[HandKey, str]


class TrackerManager:
    """Synchronize runtime configuration, inference, and publication."""

    def __init__(self, registry: TrackerRegistry | None = None) -> None:
        self.registry = registry if registry is not None else TrackerRegistry()
        self._lock = RLock()
        self._tracker = self.registry.get("off")
        self._workspace = WorkspaceConfig()
        self._mount = MountConfig()
        self._filter_enabled = True
        self._filter_params = {"min_cutoff": 1.0, "beta": 0.5, "d_cutoff": 1.0}
        self._filters: dict[FilterKey, OneEuroFilter3D] = {}
        self._metrics = TrackingMetrics()
        self._metric_hand: HandKey | None = None
        self._latest: dict[str, Any] | None = None
        self._seq = 0
        self._revision = 0
        # Lock order: _tracker_lock, then _lock. _tracker_lock serializes every call into the
        # tracker (process, set_params, reset), so trackers need no internal locking; _lock
        # guards configuration, metrics and the latest frame and is never held during
        # inference, so get_state() and poll() never wait on a slow tracker. _generation
        # discards results (and errors) computed under a superseded configuration.
        self._tracker_lock = Lock()
        self._generation = 0

    @property
    def mode(self) -> str:
        return self._tracker.name

    @property
    def needs_aligned_depth(self) -> bool:
        return self._tracker.needs_aligned_depth

    @property
    def needs_color(self) -> bool:
        return self._tracker.needs_color

    @property
    def needs_ir(self) -> bool:
        return self._tracker.needs_ir

    def _transform_hand(
        self, hand: TrackedHand, key: HandKey, timestamp_s: float,
        filters: dict[FilterKey, OneEuroFilter3D],
    ) -> TrackedHand:
        def position(name: str, xyz: Vec3) -> Vec3:
            mounted = self._mount.transform_point(xyz)
            if not self._filter_enabled or not all(map(isfinite, mounted)):
                return mounted
            filter_key = (key, name)
            f = self._filters.get(filter_key)
            if f is None:
                f = OneEuroFilter3D(**self._filter_params)
            filters[filter_key] = f
            return f.filter(mounted, timestamp_s)

        tip = hand.tip
        joints = hand.joints
        orientations = hand.joint_orientations
        return replace(
            hand,
            tip=replace(
                tip, position=position("", tip.position),
                direction=self._mount.transform_direction(tip.direction) if tip.direction is not None else None,
            ),
            joints={name: position(name, xyz) for name, xyz in joints.items()} if joints is not None else None,
            joint_orientations={
                name: self._mount.transform_orientation(q) for name, q in orientations.items()
            } if orientations is not None else None,
        )

    def publish_frame(self, packet: FramePacket) -> dict[str, Any] | None:
        """Run the active tracker on a capture and publish its result or error.

        Tracker exceptions are logged and published as an error frame. Returns the
        published wire message, or None if tracking is off or the configuration
        changed while the frame was being processed.
        """
        return self.commit_frame(self.infer_frame(packet))

    def infer_frame(self, packet: FramePacket) -> "PendingFrame | None":
        """Run inference without publishing. Returns None if tracking is off.

        Tracker exceptions are captured in the pending frame rather than raised.
        """
        with self._tracker_lock:
            with self._lock:
                tracker, workspace, generation = self._tracker, replace(self._workspace), self._generation
            if tracker.name == "off":
                return None
            started = perf_counter()
            try:
                return PendingFrame(packet, generation, started, result=tracker.process(packet, workspace))
            except Exception as exc:
                log.exception("tracker %s failed on frame %s", tracker.name, packet.frame_id)
                return PendingFrame(packet, generation, started, error=exc)

    def commit_frame(self, pending: "PendingFrame | None") -> dict[str, Any] | None:
        """Publish an inferred frame unless its configuration generation is stale."""
        if pending is None:
            return None
        with self._lock:
            if pending.generation != self._generation or self.mode == "off":
                return None  # the tracker was reconfigured or replaced after inference began
            if pending.error is None:
                return self._commit(pending.packet, pending.result, pending.started)
            packet = pending.packet
            result = TrackerResult(
                self.mode, packet.frame_id, packet.timestamp_s * 1000, 0.0, [], {"error": str(pending.error)},
            )
            self._metrics.update(packet.timestamp_s, 0.0, False, None, same_hand=False)
            self._metric_hand = None
            self._latest = build_wire_message(
                result, workspace=self._workspace.to_dict(), mount=self._mount.to_dict(),
                metrics=self._metrics.to_dict(),
            )
            self._seq += 1
            return deepcopy(self._latest)

    def process_frame(self, packet: FramePacket) -> dict[str, Any] | None:
        """Run the active tracker and publish its frame, raising tracker exceptions.

        Returns the wire message, or None if tracking is off or the configuration
        changed during inference.
        """
        pending = self.infer_frame(packet)
        if pending is not None and pending.error is not None:
            with self._lock:
                stale = pending.generation != self._generation
            if stale:
                return None
            raise pending.error
        return self.commit_frame(pending)

    def _commit(self, packet: FramePacket, result: TrackerResult, started: float) -> dict[str, Any]:
        with self._lock:
            sides: Counter[str] = Counter()
            hands = []
            metric_hand, metric_position = None, None
            for hand in result.hands:
                key = (hand.side, sides[hand.side])
                sides[hand.side] += 1
                hands.append(self._transform_hand(hand, key, packet.timestamp_s, self._filters))
                if metric_hand is None and all(map(isfinite, hand.tip.position)):
                    metric_hand = key
                    metric_position = self._mount.transform_point(hand.tip.position)
            compute_ms = (perf_counter() - started) * 1000
            result = replace(result, hands=hands, compute_ms=compute_ms)
            self._metrics.update(
                packet.timestamp_s, compute_ms, bool(hands), metric_position,
                same_hand=metric_hand == self._metric_hand,
            )
            self._metric_hand = metric_hand
            message = build_wire_message(
                result, workspace=self._workspace.to_dict(), mount=self._mount.to_dict(),
                metrics=self._metrics.to_dict(),
            )
            self._seq += 1
            self._latest = message
            return deepcopy(message)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return json_value({
                "protocol": PROTOCOL_VERSION,
                "type": "tracking_state",
                "mode": self.mode,
                "modes": self.registry.describe(),
                "filter": {"enabled": self._filter_enabled, **self._filter_params},
                "workspace": self._workspace.to_dict(),
                "mount": self._mount.to_dict(),
                "params": self._tracker.get_params(),
                "metrics": self._metrics.to_dict(),
                "seq": self._seq,
                "revision": self._revision,
            })

    def poll(
        self, revision: int, seq: int,
    ) -> tuple[int, int, dict[str, Any] | None, dict[str, Any] | None]:
        """Return configuration and frame messages newer than a client's cursors."""
        with self._lock:
            state = self.get_state() if revision != self._revision else None
            frame = deepcopy(self._latest) if seq != self._seq else None
            return self._revision, self._seq, state, frame

    def update_config(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ValueError("tracking config must be an object")
        if body.keys() - {"mode", "filter", "workspace", "mount", "params"}:
            raise ValueError("unknown tracking config field")
        for key in body.keys() - {"mode"}:
            if not isinstance(body[key], dict):
                raise ValueError(f"{key} must be an object")

        # Wait for any in-flight inference so set_params/reset never overlap process();
        # polls only take _lock, so they keep running meanwhile.
        with self._tracker_lock, self._lock:
            mode = body.get("mode", self.mode)
            if not isinstance(mode, str):
                raise ValueError("mode must be a string")
            tracker = self.registry.get(mode)
            workspace = replace(self._workspace)
            workspace.update(body.get("workspace", {}))
            mount_body = body.get("mount", {})
            if mount_body.keys() - {"preset", "tilt_deg"}:
                raise ValueError("unknown mount setting")
            mount = replace(self._mount, **mount_body)
            filter_body = body.get("filter", {})
            if filter_body.keys() - ({"enabled"} | self._filter_params.keys()):
                raise ValueError("unknown filter setting")
            enabled = filter_body.get("enabled", self._filter_enabled)
            if not isinstance(enabled, bool):
                raise ValueError("filter enabled must be a boolean")
            params = self._filter_params | {
                key: finite_number(key, filter_body[key]) for key in self._filter_params.keys() & filter_body.keys()
            }
            if params["min_cutoff"] <= 0 or params["d_cutoff"] <= 0 or params["beta"] < 0:
                raise ValueError("filter cutoffs must be positive and beta nonnegative")

            params_changed = False
            if "params" in body:
                before = json_value(tracker.get_params())
                params_changed = json_value(tracker.set_params(body["params"])) != before
            if tracker is not self._tracker:
                self._tracker.reset()
                tracker.reset()
                self._metrics.reset()
            if (
                tracker is not self._tracker or params_changed or workspace != self._workspace
                or mount != self._mount or enabled != self._filter_enabled or params != self._filter_params
            ):
                self._tracker, self._workspace, self._mount = tracker, workspace, mount
                self._filter_enabled, self._filter_params = enabled, params
                self._filters.clear()
                self._metric_hand = None
                self._latest = None
                self._generation += 1
            self._revision += 1
            return self.get_state()
