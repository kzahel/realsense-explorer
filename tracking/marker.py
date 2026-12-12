"""Track bright IR or colored stylus markers with synchronized depth."""

from dataclasses import dataclass
from itertools import combinations
from math import dist, isfinite
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from .base import BaseTracker
from .filters import WorkspaceConfig, finite_number
from .protocol import FramePacket, TrackedHand, TrackedTip, TrackerResult, Vec2, Vec3


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


@dataclass(frozen=True)
class _Marker:
    pixel: Vec2
    position: Vec3
    area: int
    confidence: float


class MarkerStylusTracker(BaseTracker):
    name = "marker"
    label = "Marker stylus (90 Hz)"
    description = "Retroreflective/IR-bright or colored pen/stylus tracker (1-marker 3-DOF or 2-marker 6-DOF)."
    needs_color = False
    needs_aligned_depth = False
    needs_ir = True
    _IR_CONFIG = {"depth": "640x480@90", "color": None, "ir": True, "imu": False}
    _COLOR_CONFIG = {"depth": "640x480@60", "color": "640x480@60", "ir": False, "imu": False}
    preferred_config = dict(_IR_CONFIG)

    def __init__(self) -> None:
        self._params = {
            "channel": "ir",
            "ir_threshold": 235,
            # The area floor plus opening reject the D435's small projector dots.
            "min_area_px": 20,
            "max_area_px": 2000,
            "ir_open": True,
            "two_marker": False,
            "tip_is_smaller": False,
            "min_pair_dist_m": 0.03,
            "max_pair_dist_m": 0.22,
            "hsv_lower": (35, 100, 120),
            "hsv_upper": (85, 255, 255),
        }

    def get_params(self) -> dict[str, Any]:
        return {**self._params, "hsv_lower": list(self._params["hsv_lower"]),
                "hsv_upper": list(self._params["hsv_upper"])}

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict) or params.keys() - self._params.keys():
            raise ValueError("unknown marker parameter")
        candidate = self._params | params
        if not isinstance(candidate["channel"], str) or candidate["channel"] not in ("ir", "color"):
            raise ValueError("channel must be ir or color")
        for key in ("two_marker", "tip_is_smaller", "ir_open"):
            if type(candidate[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
        for key in ("ir_threshold", "min_area_px", "max_area_px"):
            if type(candidate[key]) is not int:
                raise ValueError(f"{key} must be an integer")
        if not 0 <= candidate["ir_threshold"] <= 255:
            raise ValueError("ir_threshold must be between 0 and 255")
        if not 1 <= candidate["min_area_px"] <= candidate["max_area_px"]:
            raise ValueError("marker areas must be positive and ordered")
        for key in ("min_pair_dist_m", "max_pair_dist_m"):
            candidate[key] = finite_number(key, candidate[key])
        if not 0 < candidate["min_pair_dist_m"] <= candidate["max_pair_dist_m"]:
            raise ValueError("pair distances must be positive and ordered")
        for key in ("hsv_lower", "hsv_upper"):
            value = candidate[key]
            if (not isinstance(value, (tuple, list)) or len(value) != 3
                    or any(type(v) is not int or not 0 <= v <= limit for v, limit in zip(value, (179, 255, 255)))):
                raise ValueError(f"{key} must contain three integers in OpenCV HSV ranges")
            candidate[key] = tuple(value)
        if any(lo > hi for lo, hi in zip(candidate["hsv_lower"][1:], candidate["hsv_upper"][1:])):
            raise ValueError("saturation and value ranges must be ordered")

        self._params = candidate
        is_color = candidate["channel"] == "color"
        self.needs_color = self.needs_aligned_depth = is_color
        self.needs_ir = not is_color
        self.preferred_config = dict(self._COLOR_CONFIG if is_color else self._IR_CONFIG)
        return self.get_params()

    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        started = perf_counter()
        params = self._params
        markers = self._find_markers(packet, workspace, params)
        debug = {"marker_count": len(markers), "tail_pixel": None}
        hands = []
        if markers:
            markers.sort(key=lambda marker: (marker.position[2], -marker.area))
            tip = markers[0]
            direction = None
            confidence = tip.confidence
            if params["two_marker"]:
                for a, b in combinations(markers, 2):
                    length = dist(a.position, b.position)
                    if params["min_pair_dist_m"] <= length <= params["max_pair_dist_m"]:
                        tip, tail = (b, a) if params["tip_is_smaller"] and b.area < a.area else (a, b)
                        direction = tuple((p - q) / length for p, q in zip(tip.position, tail.position))
                        confidence = min(tip.confidence, tail.confidence)
                        debug["tail_pixel"] = tail.pixel
                        break
            stream = "ir1" if params["channel"] == "ir" else "color"
            tracked = TrackedTip(tip.position, direction=direction, pixel=tip.pixel,
                                 source_stream=stream, confidence=confidence)
            hands.append(TrackedHand(tip=tracked, confidence=confidence))
        return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000,
                             (perf_counter() - started) * 1000, hands, debug)

    def _find_markers(self, packet, workspace, params):
        infrared = params["channel"] == "ir"
        if infrared:
            image, depth, intr = packet.ir1, packet.depth, packet.depth_intr
        else:
            image = packet.color
            if packet.aligned_depth is not None:
                depth, intr = packet.aligned_depth, packet.color_intr
            elif packet.color_intr is None or packet.color_intr == packet.depth_intr:
                # Raw depth can be sampled at color pixels on a shared pixel grid.
                depth, intr = packet.depth, packet.depth_intr
            else:
                return []
        scale = packet.depth_scale
        if (image is None or depth is None or intr is None or depth.dtype != np.uint16 or image.dtype != np.uint8
                or depth.shape != (intr.height, intr.width) or not isfinite(scale) or scale <= 0):
            return []
        if infrared:
            if image.shape != depth.shape:
                return []
            mask = cv2.inRange(image, params["ir_threshold"], 255)
            if params["ir_open"]:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _CROSS, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            if image.shape != (*depth.shape, 3):
                return []
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lo, hi = params["hsv_lower"], params["hsv_upper"]
            if lo[0] <= hi[0]:
                mask = cv2.inRange(hsv, lo, hi)
            else:
                mask = cv2.inRange(hsv, lo, (179, *hi[1:]))
                mask |= cv2.inRange(hsv, (0, *lo[1:]), hi)
        if cv2.countNonZero(mask) < params["min_area_px"]:
            return []

        _, labels, stats, centroids = cv2.connectedComponentsWithStatsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_GRANA)
        areas = stats[1:, cv2.CC_STAT_AREA]
        significant = np.flatnonzero((areas >= params["min_area_px"]) & (areas <= params["max_area_px"])) + 1
        markers = []
        for label in significant:
            x, y, w, h, area = map(int, stats[label])
            if infrared and (max(w, h) > 2 * min(w, h) or area < 0.45 * w * h):
                continue
            roi = np.s_[y:y + h, x:x + w]
            patch = depth[roi]
            valid = patch[(labels[roi] == label) & (patch != 0)]
            if not valid.size:
                continue
            u, v = map(float, centroids[label])
            xyz = intr.deproject(u, v, float(np.median(valid)) * scale)
            if all(map(isfinite, xyz)) and workspace.contains(xyz):
                markers.append(_Marker((u, v), xyz, area, valid.size / area))
        return markers
