"""Bounded in-memory clip recording, saved to NPZ on a background thread."""

from collections.abc import Mapping
from datetime import datetime
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

from .clip import save_clip
from .filters import finite_number
from .protocol import FramePacket

log = logging.getLogger("realsense-tracking")

CLIP_STREAMS = ("depth", "aligned_depth", "ir1", "ir2", "color")


class RecorderBusy(RuntimeError):
    """A recording is already capturing or saving."""


class ClipRecorder:
    """Capture synchronized packets for a few seconds, then write them with ``save_clip``.

    The first recorded packet fixes the stream set and image shapes. Later
    packets missing one of those streams, or with a different shape, are
    skipped; streams absent from the first packet are ignored. Packets must
    own their arrays: the recorder keeps references, not copies.
    """

    MIN_DURATION_S = 0.5
    MAX_DURATION_S = 5.0
    MAX_FRAMES = 300
    # Peak memory budget. save_clip stacks each stream while the per-frame arrays are
    # still alive, so peak RAM is about twice the captured bytes: cap capture at half.
    MAX_BYTES = 512 * 1024 * 1024
    MAX_CAPTURE_BYTES = MAX_BYTES // 2
    DEFAULT_DURATION_S = 3.0
    DEFAULT_MAX_FRAMES = 180

    def __init__(self, out_dir: str | os.PathLike[str] = "/tmp") -> None:
        self.out_dir = Path(out_dir)
        self._lock = threading.Lock()
        self._saver: threading.Thread | None = None
        # Read without the lock by capture threads to skip work when idle.
        self.active = False
        self._reset("idle")

    def _reset(self, state: str) -> None:
        self._state = state
        self._path: str | None = None
        self._error: str | None = None
        self._frames: list[FramePacket] = []
        self._count = self._skipped = self._bytes = 0
        self._streams: tuple[str, ...] | None = None
        self._shapes: dict[str, tuple[Any, Any]] = {}
        self._calib: dict[str, Any] = {}
        self._duration_s = self.DEFAULT_DURATION_S
        self._max_frames = self.DEFAULT_MAX_FRAMES
        self._started = self._deadline = 0.0
        self._ended: float | None = None

    @classmethod
    def parse_request(cls, body: Any) -> tuple[float, int]:
        """Validate a record request and clamp it to the recorder's bounds."""
        if body is None:
            body = {}
        if not isinstance(body, Mapping):
            raise ValueError("record request must be an object")
        if body.keys() - {"duration_s", "max_frames"}:
            raise ValueError("unknown record setting")
        duration = finite_number("duration_s", body.get("duration_s", cls.DEFAULT_DURATION_S))
        frames = finite_number("max_frames", body.get("max_frames", cls.DEFAULT_MAX_FRAMES))
        duration = min(max(duration, cls.MIN_DURATION_S), cls.MAX_DURATION_S)
        max_frames = int(min(max(round(frames), 1), cls.MAX_FRAMES))
        return duration, max_frames

    def start(self, body: Any = None) -> dict[str, Any]:
        duration, max_frames = self.parse_request(body)
        with self._lock:
            now = time.monotonic()
            self._expire_locked(now)
            if self._state in ("recording", "saving"):
                raise RecorderBusy(f"clip recorder is busy ({self._state})")
            self._reset("recording")
            self._duration_s, self._max_frames = duration, max_frames
            self._started, self._deadline = now, now + duration
            self.active = True
            return self._status_locked(now)

    def add(self, packet: FramePacket, *, d2c: tuple[Any, Any] | None = None) -> None:
        """Offer one packet; ``d2c`` is the depth-to-color (rotation, translation)."""
        if not self.active:
            return
        with self._lock:
            if self._state != "recording":
                return
            if time.monotonic() >= self._deadline:
                self._finish_locked()
                return
            images = {name: image for name in CLIP_STREAMS if (image := getattr(packet, name)) is not None}
            if self._streams is None:
                if not images:
                    self._skipped += 1
                    return
                self._streams = tuple(images)
                self._shapes = {name: (image.shape, image.dtype) for name, image in images.items()}
                self._calib = {
                    "depth_scale": packet.depth_scale, "depth_intr": packet.depth_intr,
                    "color_intr": packet.color_intr, "d2c": d2c,
                }
            elif any(
                name not in images or (images[name].shape, images[name].dtype) != self._shapes[name]
                for name in self._streams
            ):
                self._skipped += 1
                return
            kept = {name: images[name] for name in self._streams}
            frame_bytes = sum(image.nbytes for image in kept.values())
            if self._bytes + frame_bytes > self.MAX_CAPTURE_BYTES:
                # Never retain a frame that would push the save past the memory budget.
                if not self._frames:
                    self._error = "a single frame exceeds the clip memory budget"
                self._finish_locked()
                return
            self._frames.append(FramePacket(
                timestamp_s=packet.timestamp_s, frame_id=packet.frame_id,
                depth=kept.pop("depth", None), depth_scale=packet.depth_scale,
                depth_intr=packet.depth_intr, color_intr=packet.color_intr, **kept,
            ))
            self._count = len(self._frames)
            self._bytes += frame_bytes
            # Frames share one shape, so stop as soon as another would not fit.
            if self._count >= self._max_frames or self._bytes + frame_bytes > self.MAX_CAPTURE_BYTES:
                self._finish_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            self._expire_locked(now)
            return self._status_locked(now)

    def wait_saved(self, timeout: float | None = None) -> None:
        saver = self._saver
        if saver is not None:
            saver.join(timeout)

    # -- internals ----------------------------------------------------------

    def _expire_locked(self, now: float) -> None:
        if self._state == "recording" and now >= self._deadline:
            self._finish_locked()

    def _status_locked(self, now: float) -> dict[str, Any]:
        return {
            "state": self._state,
            "path": self._path,
            "frames": self._count,
            "error": self._error,
            "skipped": self._skipped,
            "streams": list(self._streams or ()),
            "duration_s": self._duration_s,
            "max_frames": self._max_frames,
            "elapsed_s": round(min(now, self._deadline, self._ended or now) - self._started, 3) if self._started else 0.0,
        }

    def _next_path(self) -> Path:
        stem = f"realsense-clip-{datetime.now():%Y%m%d-%H%M%S}"
        path, n = self.out_dir / f"{stem}.npz", 1
        while path.exists() or path.with_name(path.name + ".part").exists():
            n += 1
            path = self.out_dir / f"{stem}-{n}.npz"
        return path

    def _finish_locked(self) -> None:
        self.active = False
        self._ended = time.monotonic()
        frames, self._frames = self._frames, []
        if not frames:
            self._state, self._error = "error", self._error or "no frames were captured"
            return
        path = self._next_path()
        self._state, self._path = "saving", str(path)
        self._saver = threading.Thread(
            target=self._save, args=(path, frames, self._calib), daemon=True, name="clip-save",
        )
        self._saver.start()

    def _save(self, path: Path, frames: list[FramePacket], calib: dict[str, Any]) -> None:
        part = path.with_name(path.name + ".part")
        rot, trans = calib["d2c"] if calib.get("d2c") is not None else (None, None)
        try:
            save_clip(
                part, frames, depth_scale=calib["depth_scale"], depth_intr=calib["depth_intr"],
                color_intr=calib["color_intr"], d2c_rot=rot, d2c_trans=trans,
            )
            os.replace(part, path)
        except Exception as exc:
            log.exception("saving clip %s failed", path)
            part.unlink(missing_ok=True)
            with self._lock:
                self._state, self._error, self._path = "error", str(exc), None
            return
        with self._lock:
            self._state = "done"
        log.info("saved %d-frame clip to %s", len(frames), path)
