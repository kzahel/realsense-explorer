"""Temporal filtering, camera pose, workspace bounds, and tracking metrics."""

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from math import cos, dist, isfinite, pi, radians, sin, sqrt
from typing import Any, ClassVar

from .protocol import Quaternion, Vec3


def finite_number(name: str, value: Any) -> float:
    if isinstance(value, (bool, str)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


class OneEuroFilter:
    """Casiez et al. (2012), with timing taken from the input samples."""

    def __init__(
        self, min_cutoff: float = 1.0, beta: float = 0.0,
        d_cutoff: float = 1.0, max_gap_s: float = 0.35,
    ) -> None:
        self.min_cutoff = finite_number("min_cutoff", min_cutoff)
        self.beta = finite_number("beta", beta)
        self.d_cutoff = finite_number("d_cutoff", d_cutoff)
        self.max_gap_s = finite_number("max_gap_s", max_gap_s)
        if min(self.min_cutoff, self.d_cutoff, self.max_gap_s) <= 0 or self.beta < 0:
            raise ValueError("cutoffs and max_gap_s must be positive and beta nonnegative")
        self.reset()

    def reset(self) -> None:
        self._timestamp: float | None = None
        self._raw = self._value = self._derivative = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1 / (1 + (1 / (2 * pi * dt)) / cutoff)

    def filter(self, value: float, timestamp_s: float) -> float:
        dt = timestamp_s - self._timestamp if self._timestamp is not None else 0.0
        if 0 < dt <= self.max_gap_s:
            velocity = (value - self._raw) / dt
            alpha_d = self._alpha(self.d_cutoff, dt)
            self._derivative += alpha_d * (velocity - self._derivative)
            cutoff = self.min_cutoff + self.beta * abs(self._derivative)
            self._value += self._alpha(cutoff, dt) * (value - self._value)
        else:
            self._value, self._derivative = value, 0.0
        self._raw, self._timestamp = value, timestamp_s
        return self._value


class OneEuroFilter3D:
    """Apply a One-Euro filter independently along the three axes."""

    def __init__(
        self, min_cutoff: float = 1.0, beta: float = 0.0,
        d_cutoff: float = 1.0, max_gap_s: float = 0.35,
    ) -> None:
        self._x = OneEuroFilter(min_cutoff, beta, d_cutoff, max_gap_s)
        self._y = OneEuroFilter(min_cutoff, beta, d_cutoff, max_gap_s)
        self._z = OneEuroFilter(min_cutoff, beta, d_cutoff, max_gap_s)

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()
        self._z.reset()

    def filter(self, value: Vec3, timestamp_s: float) -> Vec3:
        x, y, z = value
        return (
            self._x.filter(x, timestamp_s),
            self._y.filter(y, timestamp_s),
            self._z.filter(z, timestamp_s),
        )


@dataclass
class WorkspaceConfig:
    min_x: float = -0.35
    max_x: float = 0.35
    min_y: float = -0.25
    max_y: float = 0.25
    min_z: float = 0.20
    max_z: float = 0.85

    def contains(self, xyz: Vec3) -> bool:
        x, y, z = xyz
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y and self.min_z <= z <= self.max_z

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def update(self, d: Mapping[str, Any]) -> None:
        if d.keys() - self.to_dict().keys():
            raise ValueError("unknown workspace bound")
        candidate = replace(self, **{key: finite_number(key, value) for key, value in d.items()})
        if candidate.min_x > candidate.max_x or candidate.min_y > candidate.max_y or candidate.min_z > candidate.max_z:
            raise ValueError("workspace minimums must be less than or equal to maximums")
        self.__dict__.update(candidate.to_dict())


@dataclass(frozen=True)
class MountConfig:
    """Convert optical coordinates (+X right, +Y down, +Z forward).

    The desk preset first rotates about +X by the right-hand rule:
    y' = y*cos(tilt) - z*sin(tilt), z' = y*sin(tilt) + z*cos(tilt).
    Positive tilt moves optical +Z toward optical -Y. Both mounted presets
    then rotate 180 degrees around +Z, so +X is user-right and +Y is up.
    """

    PRESETS: ClassVar[frozenset[str]] = frozenset({"front_mirrored", "desk_angled", "raw_camera"})
    preset: str = "front_mirrored"
    tilt_deg: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or self.preset not in self.PRESETS:
            raise ValueError(f"unknown mount preset {self.preset!r}")
        object.__setattr__(self, "tilt_deg", finite_number("tilt_deg", self.tilt_deg))

    def to_dict(self) -> dict[str, Any]:
        return {"preset": self.preset, "tilt_deg": self.tilt_deg}

    def transform_point(self, xyz: Vec3) -> Vec3:
        if self.preset == "raw_camera":
            return xyz
        x, y, z = xyz
        if self.preset == "desk_angled":
            angle = radians(self.tilt_deg)
            c, s = cos(angle), sin(angle)
            y, z = c * y - s * z, s * y + c * z
        return (-x, -y, z)

    def transform_direction(self, d: Vec3) -> Vec3:
        return self.transform_point(d)

    def transform_orientation(self, orientation: Quaternion) -> Quaternion:
        if self.preset == "raw_camera":
            return orientation
        half_tilt = radians(self.tilt_deg) / 2 if self.preset == "desk_angled" else 0.0
        # Left-multiply by the mount quaternion Rz(pi) * Rx(tilt).
        b, c = sin(half_tilt), cos(half_tilt)
        x, y, z, w = orientation
        return (b * z - c * y, b * w + c * x, c * w - b * x, -b * y - c * z)


class TrackingMetrics:
    """EMA timing plus high-frequency noise measured before smoothing."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tracker_fps = self.compute_ms = 0.0
        self.frames_total = self.frames_tracked = 0
        self.dropout_count = self.reacquire_count = 0
        self._last_timestamp: float | None = None
        self._tracked: bool | None = None
        self._positions: deque[tuple[float, Vec3]] = deque(maxlen=3)
        self._noise_sq: deque[float] = deque(maxlen=60)

    @property
    def active_ratio(self) -> float:
        return self.frames_tracked / self.frames_total if self.frames_total else 0.0

    @property
    def jitter_rms_mm(self) -> float:
        return sqrt(sum(self._noise_sq) / len(self._noise_sq)) * 1000 if self._noise_sq else 0.0

    def update(
        self, timestamp_s: float, compute_ms: float, tracked: bool,
        position: Vec3 | None = None, *, same_hand: bool = True,
    ) -> None:
        dt = timestamp_s - self._last_timestamp if self._last_timestamp is not None else 0.0
        if isfinite(dt) and dt > 0:
            fps = 1 / dt
            self.tracker_fps = 0.9 * self.tracker_fps + 0.1 * fps if self.tracker_fps else fps
        self.compute_ms = 0.9 * self.compute_ms + 0.1 * compute_ms if self.frames_total else compute_ms
        self.frames_total += 1
        self.frames_tracked += int(tracked)
        if self._tracked is True and not tracked:
            self.dropout_count += 1
        if self._tracked is False and tracked:
            self.reacquire_count += 1
        self._tracked = tracked
        self._last_timestamp = timestamp_s

        if not same_hand or not 0 < dt <= 0.35:
            self._positions.clear()
            self._noise_sq.clear()
        if not tracked or position is None or not all(map(isfinite, position)):
            self._positions.clear()
            self._noise_sq.clear()
            return
        self._positions.append((timestamp_s, position))
        if len(self._positions) < 3:
            return
        (t0, a), (t1, b), (t2, c) = self._positions
        if dist(a, c) / (t2 - t0) > 0.20:
            self._noise_sq.clear()
            return
        # Interpolate across the middle sample to cancel constant velocity.
        # Normalize the squared residual to estimate the original noise power.
        w = (t1 - t0) / (t2 - t0)
        residual_sq = sum((middle - ((1 - w) * first + w * last)) ** 2 for first, middle, last in zip(a, b, c))
        self._noise_sq.append(residual_sq / (1 + (1 - w) ** 2 + w ** 2))

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tracker_fps": self.tracker_fps,
            "compute_ms": self.compute_ms,
            "frames_total": self.frames_total,
            "frames_tracked": self.frames_tracked,
            "active_ratio": self.active_ratio,
            "dropout_count": self.dropout_count,
            "reacquire_count": self.reacquire_count,
            "jitter_rms_mm": self.jitter_rms_mm,
        }
