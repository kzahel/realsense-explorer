"""Depth-only tracking of an extended fingertip in the optical frame."""

from math import dist, hypot, isfinite
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from .base import BaseTracker
from .filters import WorkspaceConfig, finite_number
from .protocol import CameraIntrinsics, FramePacket, TrackedHand, TrackedTip, TrackerResult


_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _axis_limits(rays: np.ndarray, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """Depth interval along each ray for one axis of the workspace."""
    center_inside = lower <= 0 <= upper
    a = np.divide(lower, rays, out=np.full_like(rays, -np.inf), where=rays != 0)
    b = np.divide(upper, rays, out=np.full_like(rays, np.inf), where=rays != 0)
    far = np.maximum(a, b)
    if not center_inside:
        far[rays == 0] = 0
    return np.minimum(a, b), far


def _near_depth(values: np.ndarray) -> int:
    index = int(0.03 * (values.size - 1))
    return int(np.partition(values, index)[index])


def _depth_patch(depth, blob, u, v, radius, origin, step):
    """Return full-resolution coordinates and depths from the selected component."""
    x, y = origin
    left = max(x * step, round(u) - radius)
    right = min((x + blob.shape[1]) * step, depth.shape[1], round(u) + radius + 1)
    top = max(y * step, round(v) - radius)
    bottom = min((y + blob.shape[0]) * step, depth.shape[0], round(v) + radius + 1)
    xs, ys = np.arange(left, right), np.arange(top, bottom)
    patch = depth[top:bottom, left:right]
    valid = blob[np.ix_(ys // step - y, xs // step - x)] & (patch != 0)
    rows, cols = valid.nonzero()
    return cols + left, rows + top, patch[rows, cols]


class DepthTipTracker(BaseTracker):
    name = "depth_tip"
    label = "Depth fingertip (90 Hz)"
    description = "Bare fingertip tracker using depth-only workspace segmentation (works in darkness)."
    needs_color = False
    needs_aligned_depth = False
    needs_ir = False
    preferred_config = {"depth": "640x480@90", "color": None, "ir": False, "imu": False}

    def __init__(self) -> None:
        self._params = {
            "tip_mode": "farthest_from_centroid",
            "blob_select": "closest",
            "min_area_px": 120,
            "patch_radius_px": 4,
            "tip_depth_margin_m": 0.035,
            "downsample": 2,
        }
        self._bounds_key = None
        self._bounds = None

    def get_params(self) -> dict[str, Any]:
        return self._params.copy()

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict) or params.keys() - self._params.keys():
            raise ValueError("unknown depth_tip parameter")
        candidate = self._params | params
        for key, choices in (
            ("tip_mode", ("farthest_from_centroid", "closest_z")),
            ("blob_select", ("closest", "largest")),
        ):
            if not isinstance(candidate[key], str) or candidate[key] not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        for key in ("min_area_px", "patch_radius_px", "downsample"):
            if type(candidate[key]) is not int or candidate[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if candidate["downsample"] not in (1, 2):
            raise ValueError("downsample must be 1 or 2")
        margin = finite_number("tip_depth_margin_m", candidate["tip_depth_margin_m"])
        if margin <= 0:
            raise ValueError("tip_depth_margin_m must be positive")
        candidate["tip_depth_margin_m"] = margin
        self._params = candidate
        return self.get_params()

    def _workspace_bounds(self, intr: CameraIntrinsics, scale: float, workspace: WorkspaceConfig, step: int):
        key = (intr, scale, tuple(workspace.to_dict().values()), step)
        if key != self._bounds_key:
            rays_x = (np.arange(0, intr.width, step) - intr.ppx) * (scale / intr.fx)
            rays_y = (np.arange(0, intr.height, step) - intr.ppy) * (scale / intr.fy)
            near_x, far_x = _axis_limits(rays_x, workspace.min_x, workspace.max_x)
            near_y, far_y = _axis_limits(rays_y, workspace.min_y, workspace.max_y)
            near = np.maximum(near_y[:, None], near_x[None, :])
            far = np.minimum(far_y[:, None], far_x[None, :])
            # A cached raw-depth interval makes the 3D box test a single inRange.
            near = np.ceil(np.maximum(near, workspace.min_z / scale) - 1e-9)
            far = np.floor(np.minimum(far, workspace.max_z / scale) + 1e-9)
            far[near > 65535] = 0
            self._bounds = (near.clip(1, 65535).astype(np.uint16), far.clip(0, 65535).astype(np.uint16))
            self._bounds_key = key
        return self._bounds

    def process(self, packet: FramePacket, workspace: WorkspaceConfig) -> TrackerResult:
        started = perf_counter()
        params = self._params
        debug = {"fg_pixels": 0, "blob_area_px": 0, "raw_z_m": None, "patch_valid_px": 0,
                 "tip_mode": params["tip_mode"]}
        tip = self._find_tip(packet, workspace, params, debug)
        hands = [TrackedHand(tip=tip, confidence=tip.confidence)] if tip is not None else []
        return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000,
                             (perf_counter() - started) * 1000, hands, debug)

    def _find_tip(self, packet, workspace, params, debug):
        depth, intr, scale = packet.depth, packet.depth_intr, packet.depth_scale
        if (depth is None or intr is None or depth.dtype != np.uint16
                or depth.shape != (intr.height, intr.width) or not isfinite(scale) or scale <= 0):
            return None
        step = params["downsample"]
        sampled = depth[::step, ::step]
        mask = cv2.inRange(sampled, *self._workspace_bounds(intr, scale, workspace, step))
        debug["fg_pixels"] = cv2.countNonZero(mask) * step**2
        if debug["fg_pixels"] < params["min_area_px"]:
            return None
        clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CROSS)
        clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, _CROSS)
        _, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(clean, 8, cv2.CV_32S, cv2.CCL_GRANA)

        # Measure only pixels with actual in-workspace depth, even across holes
        # bridged by the closing pass. Area is expressed in full-resolution pixels.
        blob = None
        best_score = None
        for label in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] * step**2 >= params["min_area_px"]) + 1:
            x, y, w, h, area = map(int, stats[label])
            roi = np.s_[y:y + h, x:x + w]
            component = labels[roi] == label
            valid = component & (mask[roi] != 0)
            values = sampled[roi][valid]
            if values.size * step**2 < params["min_area_px"]:
                continue
            near = _near_depth(values)
            score = (near, -area) if params["blob_select"] == "closest" else (-area, near)
            if best_score is None or score < best_score:
                best_score = score
                blob = (x, y, component, valid, sampled[roi], near, area * step**2)
        if blob is None:
            return None

        x, y, component, valid, depths, near, area = blob
        debug["blob_area_px"] = area
        margin = params["tip_depth_margin_m"]
        closest_z = params["tip_mode"] == "closest_z"
        front_margin = min(margin, 0.006) if closest_z else margin
        front_limit = int(min(65535, near + front_margin / scale))
        front = valid & (depths <= front_limit)
        # Require local agreement before an unusually near sample can vote for a tip.
        support = cv2.boxFilter(front.view(np.uint8), cv2.CV_8U, (3, 3),
                                normalize=False, borderType=cv2.BORDER_CONSTANT)
        rows, cols = np.nonzero(front & (support >= 3))
        if not rows.size:
            return None

        padded = cv2.copyMakeBorder(component.view(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        thickness = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        core = cv2.moments((thickness >= 0.7 * thickness.max()).view(np.uint8), binaryImage=True)
        core_u, core_v = core["m10"] / core["m00"], core["m01"] / core["m00"]
        if closest_z:
            # The local median gives isolated shallow returns less weight when
            # centering on the closest part of the front slice.
            local_depth = cv2.medianBlur(np.where(valid, depths, np.uint16(65535)), 3)[rows, cols]
            closest = local_depth <= min(65535, int(local_depth.min()) + 0.002 / scale)
            rows, cols = rows[closest], cols[closest]
            index = ((cols - cols.mean())**2 + (rows - rows.mean())**2).argmin()
            tip_u, tip_v = cols[index], rows[index]
        else:
            radius_sq = (cols - core_u)**2 + (rows - core_v)**2
            extreme = radius_sq.argmax()
            # Average the end of the finger across a small arc to reduce pixel jitter.
            distance_to_end_sq = (cols - cols[extreme])**2 + (rows - rows[extreme])**2
            end_radius = max(0, radius_sq[extreme]**0.5 - 3 / step)
            near_end = (distance_to_end_sq <= (7 / step)**2) & (radius_sq >= end_radius**2)
            tip_u, tip_v = cols[near_end].mean(), rows[near_end].mean()

        u, v = float((x + tip_u) * step), float((y + tip_v) * step)
        _, _, patch = _depth_patch(depth, component, u, v, params["patch_radius_px"], (x, y), step)
        if not patch.size:
            return None
        z_m = float(np.median(patch)) * scale
        debug.update(raw_z_m=z_m, patch_valid_px=int(patch.size))
        xyz = intr.deproject(u, v, z_m)
        if not all(map(isfinite, xyz)) or not workspace.contains(xyz) or z_m > near * scale + margin:
            return None

        direction = None
        du, dv = (core_u - tip_u) * step, (core_v - tip_v) * step
        separation = hypot(du, dv)
        if separation >= 10:
            fraction = min(20 / separation, 1)
            xs, ys, base = _depth_patch(depth, component, u + fraction * du, v + fraction * dv, 8, (x, y), step)
            if base.size >= 5:
                base_xyz = intr.deproject(float(xs.mean()), float(ys.mean()), float(np.median(base)) * scale)
                length = dist(xyz, base_xyz)
                if isfinite(length) and length > 0:
                    direction = tuple((a - b) / length for a, b in zip(xyz, base_xyz))
        return TrackedTip(xyz, direction=direction, pixel=(u, v), source_stream="depth",
                          confidence=min(1.0, patch.size / 8))
