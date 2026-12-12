#!/usr/bin/env python3
"""RealSense explorer: a localhost web UI showing live streams, stats and every device setting."""

import argparse
import asyncio
import io
import json
import logging
import math
import struct
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyrealsense2 as rs
from aiohttp import WSMsgType, web
from PIL import Image

from tracking.base import TrackerManager
from tracking.protocol import CameraIntrinsics, FramePacket
from tracking.recorder import ClipRecorder
from tracking.web import add_recording_routes, add_tracking_routes
from tracking.worker import LatestFrameWorker

log = logging.getLogger("realsense-demo")
STATIC = Path(__file__).parent / "static"
STREAMS = ["depth", "color", "ir1", "ir2"]
STREAM_IDS = {name: i for i, name in enumerate(STREAMS)}
HIDDEN_FILTER_OPTIONS = {"frames_queue_size", "stream_filter", "stream_format_filter", "stream_index_filter"}
DEFAULT_CONFIG = {"depth": "848x480@30", "color": "640x480@30", "ir": True, "imu": True}
FALLBACK_CONFIGS = [
    {"ir": False},
    {"depth": "640x480@15", "color": "640x480@15", "ir": False},
    {"depth": "640x480@6", "color": None, "ir": False, "imu": False},
]
META_KEYS = [
    "actual_exposure", "gain_level", "auto_exposure", "frame_laser_power", "frame_laser_power_mode",
    "frame_emitter_mode", "actual_fps", "white_balance", "brightness", "contrast", "temperature",
    "exposure_priority", "power_line_frequency", "time_of_arrival", "sensor_timestamp", "frame_timestamp",
]


def enum_name(value):
    return str(value).split(".")[-1]


def to_jpeg(arr, quality=80):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def jet(t):
    t = np.clip(t, 0, 1)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def describe_options(obj, hidden=()):
    out = []
    for opt in obj.get_supported_options():
        name = opt.name
        if name in hidden:
            continue
        item = {"name": name, "readonly": False}
        try:
            r = obj.get_option_range(opt)
            item.update(min=r.min, max=r.max, step=r.step, default=r.default)
        except Exception:
            pass
        try:
            item["value"] = obj.get_option(opt)
        except Exception as e:
            item["value"] = None
            item["error"] = str(e)
        try:
            item["description"] = obj.get_option_description(opt)
        except Exception:
            pass
        try:
            item["readonly"] = bool(obj.is_option_read_only(opt))
        except Exception:
            pass
        if "min" in item and item["step"] >= 1 and 0 < (item["max"] - item["min"]) / item["step"] <= 40:
            labels = {}
            v = item["min"]
            while v <= item["max"] + 1e-6:
                try:
                    desc = obj.get_option_value_description(opt, v)
                    if desc:
                        labels[str(int(v))] = desc
                except Exception:
                    pass
                v += item["step"]
            if labels:
                item["labels"] = labels
        for k, v in list(item.items()):
            if isinstance(v, float) and not math.isfinite(v):
                item[k] = None
        out.append(item)
    return out


def parse_profile(text):
    if not text:
        return None
    res, fps = text.split("@")
    w, h = res.split("x")
    return int(w), int(h), int(fps)


class Camera:
    def __init__(self):
        self.lock = threading.RLock()
        self.tracker = TrackerManager()
        # Inference runs on its own thread so a slow tracker never stalls capture. Results
        # are published separately so a run stopped at the end of a camera session is
        # fenced: a thread that outlives stop() never publishes stale frames.
        self.tracking_worker = LatestFrameWorker(
            lambda packet: self.tracker.infer_frame(packet),
            lambda pending: self.tracker.commit_frame(pending),
        )
        self.recorder = ClipRecorder()
        self._tracking_align = None
        self._last_tracking_ts = 0.0
        self.frames = {}
        self.frame_seq = Counter()
        self.viewers = Counter()
        self.status = "starting"
        self.error = None
        self.warning = None
        self.info = {}
        self.sensors = []
        self.profiles = {}
        self.config = dict(DEFAULT_CONFIG)
        self.active_config = None
        self.restart = threading.Event()
        self.stream_stats = {}
        self.depth_stats = {}
        self.imu = {}
        self.live_options = {}
        self.process_ms = 0.0
        self.depth = None
        self.color = None
        self.extrinsics = None
        self.color_intr = None
        self.dev = None
        self._last_meta = 0.0
        self.colorizer = rs.colorizer()
        self.disparity_domain = True
        self.to_disparity = rs.disparity_transform(True)
        self.to_depth = rs.disparity_transform(False)
        self.filters = [
            {"key": "decimation", "label": "Decimation", "obj": rs.decimation_filter(), "enabled": False,
             "about": "Downsamples depth by the magnitude factor. Fewer, cleaner pixels; faster everything after it."},
            {"key": "threshold", "label": "Threshold", "obj": rs.threshold_filter(), "enabled": True,
             "about": "Discards depth outside [min, max] meters."},
            {"key": "spatial", "label": "Spatial", "obj": rs.spatial_filter(), "enabled": False,
             "about": "Edge-preserving smoothing within each frame; can also fill small holes."},
            {"key": "temporal", "label": "Temporal", "obj": rs.temporal_filter(), "enabled": False,
             "about": "Smooths each pixel over time and keeps recent valid values (persistency)."},
            {"key": "hole_filling", "label": "Hole filling", "obj": rs.hole_filling_filter(), "enabled": False,
             "about": "Fills remaining zero (unknown) pixels from neighbours."},
        ]

    # ----- lifecycle -----

    def start(self):
        threading.Thread(target=self._run, daemon=True, name="camera").start()
        threading.Thread(target=self._poll_readonly, daemon=True, name="poll").start()

    def _run(self):
        while True:
            try:
                self._session()
            except Exception as e:
                log.exception("camera session failed")
                self.status = "error"
                msg = str(e)
                if "power state" in msg or "access" in msg or "Permission" in msg:
                    if sys.platform == "darwin":
                        msg += " (macOS only lets root open RealSense devices: start the server with sudo)"
                    else:
                        msg += " (check /dev/video* permissions, video group, or Intel udev rules)"
                self.error = msg
                self.dev = None
                time.sleep(2)

    def _describe_device(self, dev):
        info = {}
        for key in ["name", "serial_number", "firmware_version", "recommended_firmware_version",
                    "usb_type_descriptor", "product_line", "product_id", "camera_locked", "asic_serial_number"]:
            try:
                info[key] = dev.get_info(getattr(rs.camera_info, key))
            except Exception:
                pass
        self.info = info
        profiles = {"depth": set(), "color": set()}
        for sensor in dev.query_sensors():
            for p in sensor.get_stream_profiles():
                if not p.is_video_stream_profile():
                    continue
                vp = p.as_video_stream_profile()
                key = f"{vp.width()}x{vp.height()}@{p.fps()}"
                if p.stream_type() == rs.stream.depth and p.format() == rs.format.z16:
                    profiles["depth"].add(key)
                elif p.stream_type() == rs.stream.color and p.format() == rs.format.rgb8:
                    profiles["color"].add(key)
        self.profiles = {k: sorted(v, key=lambda s: (parse_profile(s)[0] * parse_profile(s)[1], parse_profile(s)[2]))
                         for k, v in profiles.items()}

    def _rs_config(self, serial, conf):
        cfg = rs.config()
        cfg.enable_device(serial)
        w, h, fps = parse_profile(conf["depth"])
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        if conf.get("ir"):
            cfg.enable_stream(rs.stream.infrared, 1, w, h, rs.format.y8, fps)
            cfg.enable_stream(rs.stream.infrared, 2, w, h, rs.format.y8, fps)
        if conf.get("color"):
            cw, ch, cfps = parse_profile(conf["color"])
            cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgb8, cfps)
        return cfg

    def _session(self):
        self.status = "connecting"
        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) == 0:
            raise RuntimeError("No RealSense device found")
        dev = devices[0]
        self._describe_device(dev)
        serial = self.info["serial_number"]

        pipe = rs.pipeline(ctx)
        attempts = [dict(self.config)] + [{**self.config, **fb} for fb in FALLBACK_CONFIGS]
        profile, last_err = None, None
        for conf in attempts:
            try:
                profile = pipe.start(self._rs_config(serial, conf))
                self.active_config = conf
                break
            except Exception as e:
                last_err = e
                log.warning("could not start %s: %s", conf, e)
        if profile is None:
            raise RuntimeError(f"Could not start any stream configuration: {last_err}")
        self.warning = None if self.active_config == self.config else (
            f"Requested config failed ({last_err}); running fallback {self.active_config}")

        self.dev = profile.get_device()
        self.sensors = [(s.get_info(rs.camera_info.name), s) for s in self.dev.query_sensors()]
        depth_sensor = self.dev.first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        dp = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        self.extrinsics, self.color_intr = None, None
        self._tracking_align = None
        try:
            cp = profile.get_stream(rs.stream.color).as_video_stream_profile()
            ex = dp.get_extrinsics_to(cp)
            self.extrinsics = (np.array(ex.rotation, np.float32).reshape(3, 3).T, np.array(ex.translation, np.float32))
            self.color_intr = cp.get_intrinsics()
        except Exception:
            pass

        imu_pipe = None
        self.imu = {}
        if self.active_config.get("imu"):
            try:
                imu_pipe = rs.pipeline(ctx)
                c = rs.config()
                c.enable_device(serial)
                c.enable_stream(rs.stream.accel)
                c.enable_stream(rs.stream.gyro)
                imu_pipe.start(c, self._on_imu)
            except Exception as e:
                log.warning("IMU unavailable: %s", e)
                self.imu = {"error": str(e)}
                imu_pipe = None

        self.status, self.error = "streaming", None
        self.restart.clear()
        self.stream_stats = {}
        self.tracking_worker.start()
        try:
            while not self.restart.is_set():
                fs = pipe.wait_for_frames(5000)
                self._process(fs)
        finally:
            self.status = "restarting"
            self.tracking_worker.stop()
            for p in (pipe, imu_pipe):
                if p:
                    try:
                        p.stop()
                    except Exception:
                        pass

    # ----- frames -----

    def _on_imu(self, frame):
        try:
            frames = [frame]
            if frame.is_frameset():
                fs = frame.as_frameset()
                frames = [fs[i] for i in range(fs.size())]
            now = time.monotonic()
            for f in frames:
                if not f.is_motion_frame():
                    continue
                d = f.as_motion_frame().get_motion_data()
                key = "accel" if f.profile.stream_type() == rs.stream.accel else "gyro"
                entry = self.imu.setdefault(key, {"count": 0, "fps": 0.0, "t0": now})
                entry["value"] = [d.x, d.y, d.z]
                entry["count"] += 1
                if now - entry["t0"] >= 1.0:
                    entry["fps"] = entry["count"] / (now - entry["t0"])
                    entry["count"], entry["t0"] = 0, now
        except Exception:
            log.exception("imu callback")

    def _publish(self, name, arr):
        if self.viewers[name] > 0:
            self.frame_seq[name] += 1
            self.frames[name] = (self.frame_seq[name], to_jpeg(arr))

    def _stat(self, name, now, frame=None, extra=None, do_meta=False):
        st = self.stream_stats.setdefault(name, {"fps": 0.0, "_last": None})
        if st["_last"] is not None:
            dt = now - st["_last"]
            if dt > 0:
                st["fps"] = 1 / dt if not st["fps"] else st["fps"] * 0.9 + (1 / dt) * 0.1
        st["_last"] = now
        if do_meta and frame is not None:
            vp = frame.profile.as_video_stream_profile()
            st.update(frame=frame.get_frame_number(), timestamp=frame.get_timestamp(),
                      domain=enum_name(frame.get_frame_timestamp_domain()),
                      res=f"{vp.width()}x{vp.height()}", format=enum_name(frame.profile.format()),
                      nominal_fps=frame.profile.fps())
            meta = {}
            for key in META_KEYS:
                m = getattr(rs.frame_metadata_value, key)
                try:
                    if frame.supports_frame_metadata(m):
                        meta[key] = int(frame.get_frame_metadata(m))
                except Exception:
                    pass
            st["meta"] = meta
        if do_meta and extra:
            st.update(extra)

    def _filter(self, depth):
        f = depth
        with self.lock:
            enabled = {flt["key"]: flt for flt in self.filters if flt["enabled"]}
            for key in ["decimation", "threshold"]:
                if key in enabled:
                    f = enabled[key]["obj"].process(f)
            smoothing = "spatial" in enabled or "temporal" in enabled
            if smoothing and self.disparity_domain:
                f = self.to_disparity.process(f)
            for key in ["spatial", "temporal"]:
                if key in enabled:
                    f = enabled[key]["obj"].process(f)
            if smoothing and self.disparity_domain:
                f = self.to_depth.process(f)
            if "hole_filling" in enabled:
                f = enabled["hole_filling"]["obj"].process(f)
        return f.as_depth_frame()

    def _process(self, fs):
        t0 = time.perf_counter()
        now = time.monotonic()
        do_meta = now - self._last_meta > 0.1
        if do_meta:
            self._last_meta = now
        depth, color = fs.get_depth_frame(), fs.get_color_frame()
        ir1, ir2 = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        if depth:
            self._stat("depth", now, depth, do_meta=do_meta)
            fd = self._filter(depth)
            arr = np.asanyarray(fd.get_data())
            intr = fd.profile.as_video_stream_profile().get_intrinsics()
            self.depth = {"arr": arr.copy(), "intr": intr, "scale": self.depth_scale}
            if self.viewers["depth"] > 0:
                with self.lock:
                    colored = self.colorizer.colorize(fd)
                self._publish("depth", np.asanyarray(colored.get_data()))
            if do_meta:
                self.stream_stats["depth"]["processed_res"] = f"{arr.shape[1]}x{arr.shape[0]}"
                self._depth_stats()
        if color:
            self._stat("color", now, color, do_meta=do_meta)
            carr = np.asanyarray(color.get_data())
            self.color = carr.copy()
            self._publish("color", carr)
        for name, f in (("ir1", ir1), ("ir2", ir2)):
            if f:
                self._stat(name, now, f, do_meta=do_meta)
                self._publish(name, np.asanyarray(f.get_data()))
        track, record = self.tracker.mode != "off", self.recorder.active
        if (track or record) and (depth or color or ir1 or ir2):
            packet = self._capture_packet(fs, depth, color, ir1, ir2, now, track, record)
            if record:
                self.recorder.add(packet, d2c=self.extrinsics)
            if track:
                self.tracking_worker.submit(packet)
        ms = (time.perf_counter() - t0) * 1000
        self.process_ms = ms if not self.process_ms else self.process_ms * 0.9 + ms * 0.1

    def _tracking_timestamp(self, now):
        """Strictly increasing monotonic seconds for FramePacket, across pipeline restarts."""
        ts = max(now, self._last_tracking_ts + 1e-6)
        self._last_tracking_ts = ts
        return ts

    def _capture_packet(self, fs, depth, color, ir1, ir2, now, track, record):
        """Copy the streams the tracker needs (every stream while recording) out of librealsense.

        The tracking worker and the clip recorder read the packet after this frameset is
        released, so every array here must own its memory.
        """
        tracker = self.tracker
        want_aligned = bool(depth and color) and (record or (track and tracker.needs_aligned_depth))
        want_color = record or (track and (tracker.needs_color or tracker.needs_aligned_depth))
        want_ir = record or (track and tracker.needs_ir)
        aligned_depth = None
        if want_aligned:
            if self._tracking_align is None:
                self._tracking_align = rs.align(rs.stream.color)
            aligned = self._tracking_align.process(fs).as_frameset().get_depth_frame()
            if aligned:
                aligned_depth = np.asanyarray(aligned.get_data()).copy()

        def own(frame):
            return np.asanyarray(frame.get_data()).copy() if frame else None

        return FramePacket(
            timestamp_s=self._tracking_timestamp(now),
            frame_id=(depth or color or ir1 or ir2).get_frame_number(),
            depth=own(depth),
            depth_scale=self.depth_scale,
            depth_intr=CameraIntrinsics.from_rs(depth.profile.as_video_stream_profile().get_intrinsics())
            if depth else None,
            # self.color is already a private copy of this frame's colour image.
            color=self.color if color and want_color else None,
            color_intr=CameraIntrinsics.from_rs(self.color_intr) if color and self.color_intr else None,
            aligned_depth=aligned_depth,
            ir1=own(ir1) if want_ir else None,
            ir2=own(ir2) if want_ir else None,
        )

    def _depth_stats(self):
        d = self.depth
        arr, scale = d["arr"], d["scale"]
        valid = arr > 0
        h, w = arr.shape
        center = arr[h // 2 - 3:h // 2 + 4, w // 2 - 3:w // 2 + 4]
        center = center[center > 0]
        zv = arr[valid].astype(np.float32) * scale
        hist_max = 6.0
        stats = {"fill": float(valid.mean()), "center_m": float(np.median(center) * scale) if center.size else None,
                 "hist_max": hist_max, "units_m": scale}
        if zv.size:
            stats.update(min_m=float(zv.min()), max_m=float(zv.max()), mean_m=float(zv.mean()),
                         p5_m=float(np.percentile(zv, 5)), p95_m=float(np.percentile(zv, 95)),
                         hist=np.histogram(zv, bins=60, range=(0, hist_max))[0].tolist())
        self.depth_stats = stats

    def _poll_readonly(self):
        while True:
            time.sleep(2)
            if self.status != "streaming":
                continue
            live = {}
            for idx, (_, sensor) in enumerate(list(self.sensors)):
                vals = {}
                try:
                    for opt in sensor.get_supported_options():
                        if sensor.is_option_read_only(opt):
                            vals[opt.name] = sensor.get_option(opt)
                except Exception:
                    pass
                live[idx] = vals
            self.live_options = live

    # ----- API helpers -----

    def target(self, target):
        kind, _, key = target.partition(":")
        if kind == "sensor":
            return self.sensors[int(key)][1], ()
        if kind == "filter":
            return next(f["obj"] for f in self.filters if f["key"] == key), HIDDEN_FILTER_OPTIONS
        if kind == "colorizer":
            return self.colorizer, HIDDEN_FILTER_OPTIONS
        raise KeyError(target)

    def set_option(self, target, name, value):
        obj, hidden = self.target(target)
        with self.lock:
            obj.set_option(getattr(rs.option, name), float(value))
        return describe_options(obj, hidden)

    def state(self):
        sensors = []
        for idx, (name, sensor) in enumerate(list(self.sensors)):
            try:
                opts = describe_options(sensor)
            except Exception as e:
                opts, name = [], f"{name} (error: {e})"
            sensors.append({"target": f"sensor:{idx}", "name": name, "options": opts})
        return {
            "info": self.info, "profiles": self.profiles, "config": self.config, "active_config": self.active_config,
            "sensors": sensors,
            "filters": [{"target": f"filter:{f['key']}", "key": f["key"], "label": f["label"], "about": f["about"],
                         "enabled": f["enabled"], "options": describe_options(f["obj"], HIDDEN_FILTER_OPTIONS)}
                        for f in self.filters],
            "disparity_domain": self.disparity_domain,
            "colorizer": {"target": "colorizer", "options": describe_options(self.colorizer, HIDDEN_FILTER_OPTIONS)},
            "extrinsics": self.extrinsics_state(),
        }

    def extrinsics_state(self):
        """Depth-to-colour extrinsics: p_color = d2c_rot @ p_depth + d2c_trans (metres, optical frames)."""
        ex = self.extrinsics
        if ex is None:
            return None
        R, t = ex
        return {"d2c_rot": np.asarray(R, np.float64).tolist(), "d2c_trans": np.asarray(t, np.float64).tolist()}

    def telemetry(self):
        return {
            "type": "telemetry", "status": self.status, "error": self.error, "warning": self.warning,
            "streams": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in self.stream_stats.items()},
            "depth": self.depth_stats,
            "imu": {k: ({kk: vv for kk, vv in v.items() if kk in ("value", "fps")} if isinstance(v, dict) else v)
                    for k, v in self.imu.items()},
            "live_options": self.live_options, "process_ms": self.process_ms,
            "tracking_worker": self.tracking_worker.stats(),
        }

    def point(self, nx, ny):
        d = self.depth
        if not d:
            return None
        arr, intr = d["arr"], d["intr"]
        h, w = arr.shape
        px, py = min(w - 1, max(0, int(nx * w))), min(h - 1, max(0, int(ny * h)))
        win = arr[max(0, py - 1):py + 2, max(0, px - 1):px + 2]
        win = win[win > 0]
        if not win.size:
            return {"px": px, "py": py, "z": None}
        z = float(np.median(win)) * d["scale"]
        x = (px - intr.ppx) / intr.fx * z
        y = (py - intr.ppy) / intr.fy * z
        return {"px": px, "py": py, "x": x, "y": y, "z": z, "dist": math.sqrt(x * x + y * y + z * z)}

    def pointcloud(self, step):
        d = self.depth
        if not d:
            return struct.pack("<I", 0)
        arr, intr = d["arr"], d["intr"]
        sub = arr[::step, ::step].astype(np.float32) * d["scale"]
        vs, us = np.mgrid[0:arr.shape[0]:step, 0:arr.shape[1]:step]
        valid = sub > 0
        z = sub[valid]
        x = (us[valid] - intr.ppx) / intr.fx * z
        y = (vs[valid] - intr.ppy) / intr.fy * z
        pts = np.stack([x, y, z], 1).astype(np.float32)
        cols = jet(z / 6.0)
        color = self.color
        if color is not None and self.extrinsics is not None and self.color_intr is not None and len(pts):
            R, t = self.extrinsics
            ci = self.color_intr
            p = pts @ R.T + t
            u = (p[:, 0] / p[:, 2] * ci.fx + ci.ppx).astype(np.int32)
            v = (p[:, 1] / p[:, 2] * ci.fy + ci.ppy).astype(np.int32)
            inside = (u >= 0) & (u < color.shape[1]) & (v >= 0) & (v < color.shape[0])
            cols[inside] = color[v[inside], u[inside]]
            cols[~inside] = 90
        return struct.pack("<I", len(pts)) + pts.tobytes() + np.ascontiguousarray(cols, np.uint8).tobytes()

    def hardware_reset(self):
        if self.dev:
            self.dev.hardware_reset()
        self.restart.set()


class FakeSensor:
    def __init__(self, specs):
        self.specs = {getattr(rs.option, s[0]): s for s in specs}
        self.values = {o: s[4] for o, s in self.specs.items()}

    def get_supported_options(self):
        return list(self.specs)

    def get_option_range(self, o):
        _, lo, hi, step, default, *_ = self.specs[o]
        return SimpleNamespace(min=lo, max=hi, step=step, default=default)

    def get_option(self, o):
        if o == rs.option.asic_temperature:
            return 38 + math.sin(time.time() / 10)
        return self.values[o]

    def set_option(self, o, v):
        self.values[o] = v

    def get_option_description(self, o):
        return self.specs[o][5]

    def is_option_read_only(self, o):
        return len(self.specs[o]) > 6

    def get_option_value_description(self, o, v):
        labels = self.specs[o][6] if len(self.specs[o]) > 6 and isinstance(self.specs[o][6], list) else None
        if o == rs.option.visual_preset:
            labels = ["Custom", "Default", "Hand", "High Accuracy", "High Density", "Medium Density"]
        return labels[int(v)] if labels else None


class SimCamera(Camera):
    """Synthetic frames for developing the UI without hardware."""

    def _session(self):
        self.info = {"name": "Simulated D435IF", "serial_number": "000000000000", "firmware_version": "5.17.0.10",
                     "usb_type_descriptor": "3.2", "product_line": "D400"}
        self.profiles = {"depth": ["640x480@30", "848x480@30", "1280x720@30"], "color": ["640x480@30", "1280x720@30"]}
        self.sensors = [
            ("Stereo Module", FakeSensor([
                ("emitter_enabled", 0, 2, 1, 1, "Emitter select"),
                ("laser_power", 0, 360, 30, 150, "Manual laser power in mw"),
                ("visual_preset", 0, 5, 1, 1, "Advanced-mode preset"),
                ("enable_auto_exposure", 0, 1, 1, 1, "Enable Auto Exposure"),
                ("exposure", 1, 165000, 1, 8500, "Depth Exposure (usec)"),
                ("gain", 16, 248, 1, 16, "UVC image gain"),
                ("asic_temperature", -40, 125, 0, 0, "Current Asic Temperature (degree celsius)", "ro"),
            ])),
            ("RGB Camera", FakeSensor([
                ("brightness", -64, 64, 1, 0, "UVC image brightness"),
                ("enable_auto_white_balance", 0, 1, 1, 1, "Enable Auto White Balance"),
            ])),
        ]
        self.status, self.error, self.depth_scale = "streaming", None, 0.001
        self.active_config = dict(self.config)
        w, h = 848, 480
        intr = SimpleNamespace(width=w, height=h, fx=425.0, fy=425.0, ppx=w / 2, ppy=h / 2)
        self.color_intr = SimpleNamespace(width=640, height=480, fx=380.0, fy=380.0, ppx=320, ppy=240)
        self.extrinsics = (np.eye(3, dtype=np.float32), np.array([-0.015, 0, 0], np.float32))
        tracking_depth_intr = CameraIntrinsics.from_rs(intr)
        tracking_color_intr = CameraIntrinsics.from_rs(self.color_intr)
        vs, us = np.mgrid[0:h, 0:w].astype(np.float32)
        rng = np.random.default_rng(0)
        dots = (rng.random((h, w)) > 0.97).astype(np.float32)
        self.restart.clear()
        self.tracking_worker.start()
        n = 0
        try:
            while not self.restart.is_set():
                t0 = time.perf_counter()
                now = time.monotonic()
                n += 1
                do_meta = now - self._last_meta > 0.1
                if do_meta:
                    self._last_meta = now
                ray_y = (vs - intr.ppy) / intr.fy
                floor = np.where(ray_y > 0.05, 0.6 / np.maximum(ray_y, 1e-3), 4.0)
                z = np.minimum(floor, 3.0)
                cx, cy = w / 2 + 200 * math.sin(n / 40), h / 2
                r2 = (us - cx) ** 2 + (vs - cy) ** 2
                ball = r2 < 80 ** 2
                z = np.where(ball, 1.2 - np.sqrt(np.maximum(0, 80 ** 2 - r2)) / 400, z)
                z = z + rng.normal(0, 0.004, z.shape) * z
                arr = (z / self.depth_scale).astype(np.uint16)
                arr[rng.random((h, w)) > 0.97] = 0
                self.depth = {"arr": arr, "intr": intr, "scale": self.depth_scale}
                self._stat("depth", now, do_meta=do_meta, extra={"res": f"{w}x{h}", "format": "z16", "frame": n, "nominal_fps": 30})
                self._publish("depth", jet(z / 6.0))
                cimg = np.zeros((480, 640, 3), np.uint8)
                cimg[..., 0] = (np.linspace(40, 200, 640)[None, :]).astype(np.uint8)
                cimg[..., 1] = (np.linspace(60, 160, 480)[:, None]).astype(np.uint8)
                cimg[..., 2] = 120
                self.color = cimg
                self._stat("color", now, do_meta=do_meta, extra={"res": "640x480", "format": "rgb8", "frame": n, "nominal_fps": 30})
                self._publish("color", cimg)
                ir = np.clip(40 + 200 * dots / np.maximum(z, 0.3) + rng.normal(0, 8, z.shape), 0, 255).astype(np.uint8)
                for name in ("ir1", "ir2"):
                    self._stat(name, now, do_meta=do_meta, extra={"res": f"{w}x{h}", "format": "y8", "frame": n, "nominal_fps": 30})
                    self._publish(name, ir)
                track = self.tracker.mode != "off"
                if track or self.recorder.active:
                    # Every array here is freshly allocated per frame, so no copies are needed.
                    packet = FramePacket(
                        timestamp_s=self._tracking_timestamp(now), frame_id=n, depth=arr, depth_scale=self.depth_scale,
                        depth_intr=tracking_depth_intr, color=cimg, color_intr=tracking_color_intr,
                        ir1=ir, ir2=ir,
                    )
                    self.recorder.add(packet, d2c=self.extrinsics)
                    if track:
                        self.tracking_worker.submit(packet)
                self.imu = {"accel": {"value": [0.1, -9.7 + 0.05 * math.sin(n / 5), 0.3], "fps": 200.0},
                            "gyro": {"value": [0.01 * math.sin(n / 7), 0.0, 0.002], "fps": 200.0}}
                if do_meta:
                    self._depth_stats()
                ms = (time.perf_counter() - t0) * 1000
                self.process_ms = ms if not self.process_ms else self.process_ms * 0.9 + ms * 0.1
                time.sleep(max(0, 1 / 30 - (time.perf_counter() - t0)))
        finally:
            self.tracking_worker.stop()

    def hardware_reset(self):
        self.restart.set()


# ----- HTTP -----

def make_app(cam):
    app = web.Application()

    async def index(_):
        return web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    async def run(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def get_state(_):
        return web.json_response(await run(cam.state))

    async def post_option(req):
        body = await req.json()
        try:
            opts = await run(cam.set_option, body["target"], body["name"], body["value"])
            return web.json_response({"ok": True, "options": opts})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)

    async def post_filter(req):
        body = await req.json()
        with cam.lock:
            if body.get("key") == "disparity_domain":
                cam.disparity_domain = bool(body["enabled"])
            else:
                for f in cam.filters:
                    if f["key"] == body["key"]:
                        f["enabled"] = bool(body["enabled"])
        return web.json_response({"ok": True})

    async def post_config(req):
        body = await req.json()
        cam.config.update({k: body[k] for k in ("depth", "color", "ir", "imu") if k in body})
        cam.restart.set()
        return web.json_response({"ok": True, "config": cam.config})

    async def post_reset(_):
        await run(cam.hardware_reset)
        return web.json_response({"ok": True})

    async def get_point(req):
        return web.json_response(cam.point(float(req.query["x"]), float(req.query["y"])))

    async def get_pointcloud(req):
        step = max(1, int(req.query.get("step", 3)))
        data = await run(cam.pointcloud, step)
        return web.Response(body=data, content_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    async def ws_handler(req):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        subs = set()

        async def reader():
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if "subscribe" in data:
                        new = {s for s in data["subscribe"] if s in STREAM_IDS}
                        for s in new - subs:
                            cam.viewers[s] += 1
                        for s in subs - new:
                            cam.viewers[s] -= 1
                        subs.clear()
                        subs.update(new)

        rtask = asyncio.create_task(reader())
        sent_seq, last_tel = {}, 0.0
        try:
            while not ws.closed and not rtask.done():
                sent = False
                for name in list(subs):
                    seq, jpg = cam.frames.get(name, (0, None))
                    if jpg and sent_seq.get(name) != seq:
                        sent_seq[name] = seq
                        await ws.send_bytes(bytes([STREAM_IDS[name]]) + jpg)
                        sent = True
                now = time.monotonic()
                if now - last_tel >= 0.1:
                    last_tel = now
                    await ws.send_str(json.dumps(cam.telemetry()))
                if not sent:
                    await asyncio.sleep(0.008)
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            rtask.cancel()
            for s in subs:
                cam.viewers[s] -= 1
        return ws

    app.router.add_get("/", index)
    app.router.add_static("/static", STATIC)
    app.router.add_get("/api/state", get_state)
    app.router.add_post("/api/option", post_option)
    app.router.add_post("/api/filter", post_filter)
    app.router.add_post("/api/config", post_config)
    app.router.add_post("/api/reset", post_reset)
    app.router.add_get("/api/point", get_point)
    app.router.add_get("/api/pointcloud", get_pointcloud)
    app.router.add_get("/ws", ws_handler)
    add_tracking_routes(app, cam.tracker)
    add_recording_routes(app, cam.recorder)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--sim", action="store_true", help="synthetic frames, no camera needed")
    parser.add_argument("--log", default="/tmp/realsense-demo.log")
    args = parser.parse_args()
    handlers = [logging.StreamHandler()]
    if args.log:
        handlers.append(logging.FileHandler(args.log))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    cam = SimCamera() if args.sim else Camera()
    if args.sim:
        cam.tracker.update_config({"mode": "sim"})
    cam.start()
    log.info("open http://%s:%d", args.host, args.port)
    web.run_app(make_app(cam), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
