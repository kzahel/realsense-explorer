"""Read and write NPZ clips containing synchronized RealSense frames."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .protocol import CameraIntrinsics, FramePacket

_STREAMS = ("depth", "aligned_depth", "ir1", "ir2", "color")


@dataclass
class Clip:
    depth_scale: float
    depth_intr: CameraIntrinsics | None
    color_intr: CameraIntrinsics | None = None
    d2c_rot: NDArray[Any] | None = None
    d2c_trans: NDArray[Any] | None = None
    depth: NDArray[Any] | None = None
    aligned_depth: NDArray[Any] | None = None
    ir1: NDArray[Any] | None = None
    ir2: NDArray[Any] | None = None
    color: NDArray[Any] | None = None

    def __post_init__(self) -> None:
        if self.depth_scale <= 0 or not isfinite(self.depth_scale):
            raise ValueError("depth_scale must be positive and finite")
        counts = set()
        for name in _STREAMS:
            stream = getattr(self, name)
            if stream is None:
                continue
            if name == "color":
                if stream.ndim != 4 or stream.shape[-1] != 3:
                    raise ValueError("color must be shaped (frames, height, width, 3)")
            elif stream.ndim != 3:
                raise ValueError(f"{name} must be shaped (frames, height, width)")
            counts.add(len(stream))
        if len(counts) != 1 or not next(iter(counts)):
            raise ValueError("clip needs at least one stream with matching nonzero frame counts")
        for name, shape in (("d2c_rot", (3, 3)), ("d2c_trans", (3,))):
            value = getattr(self, name)
            if value is not None and (value.shape != shape or not np.isfinite(value).all()):
                raise ValueError(f"{name} must be finite and shaped {shape}")

    def __len__(self) -> int:
        return next(len(stream) for name in _STREAMS if (stream := getattr(self, name)) is not None)


def save_clip(
    path: str | Path,
    frames: Iterable[FramePacket],
    *,
    depth_scale: float,
    depth_intr: CameraIntrinsics | ArrayLike | None,
    color_intr: CameraIntrinsics | ArrayLike | None = None,
    d2c_rot: ArrayLike | None = None,
    d2c_trans: ArrayLike | None = None,
) -> None:
    """Stack each present stream along its frame axis and write the clip schema."""
    packets = list(frames)
    arrays = {}
    for name in _STREAMS:
        images = [image for packet in packets if (image := getattr(packet, name)) is not None]
        if not images:
            continue
        if len(images) != len(packets):
            raise ValueError(f"{name} is present in only some frames")
        arrays[name] = np.stack(images)

    def to_intr(value: CameraIntrinsics | ArrayLike | None) -> CameraIntrinsics | None:
        if value is None or isinstance(value, CameraIntrinsics):
            return value
        return CameraIntrinsics.from_array(value)

    clip = Clip(
        depth_scale=float(depth_scale),
        depth_intr=to_intr(depth_intr),
        color_intr=to_intr(color_intr),
        d2c_rot=np.asarray(d2c_rot, dtype=float) if d2c_rot is not None else None,
        d2c_trans=np.asarray(d2c_trans, dtype=float) if d2c_trans is not None else None,
        **arrays,
    )
    arrays["depth_scale"] = np.asarray(clip.depth_scale)
    for name in ("depth_intr", "color_intr"):
        intr = getattr(clip, name)
        if intr is not None:
            arrays[name] = intr.to_array()
    for name in ("d2c_rot", "d2c_trans"):
        value = getattr(clip, name)
        if value is not None:
            arrays[name] = value
    with Path(path).open("wb") as output:
        np.savez_compressed(output, **arrays)


def load_clip(path: str | Path) -> Clip:
    with np.load(path, allow_pickle=False) as data:
        return Clip(
            depth_scale=float(data["depth_scale"].item()),
            depth_intr=CameraIntrinsics.from_array(data["depth_intr"]) if "depth_intr" in data else None,
            color_intr=CameraIntrinsics.from_array(data["color_intr"]) if "color_intr" in data else None,
            d2c_rot=data.get("d2c_rot"),
            d2c_trans=data.get("d2c_trans"),
            **{name: data[name] for name in _STREAMS if name in data},
        )


class ClipPlayer:
    """Yield synchronized packets with a continuous synthetic clock across loops."""

    def __init__(self, clip: Clip, *, fps: float = 30.0, loop: bool = False) -> None:
        if fps <= 0 or not isfinite(fps):
            raise ValueError("fps must be positive and finite")
        self.clip, self.fps, self.loop = clip, fps, loop

    def __iter__(self) -> Iterator[FramePacket]:
        clip = self.clip
        streams = {
            name: stream for name in _STREAMS if name != "depth" and (stream := getattr(clip, name)) is not None
        }
        frame_id = 0
        while True:
            for index in range(len(clip)):
                yield FramePacket(
                    timestamp_s=frame_id / self.fps,
                    frame_id=frame_id,
                    depth=clip.depth[index] if clip.depth is not None else None,
                    depth_scale=clip.depth_scale,
                    depth_intr=clip.depth_intr,
                    color_intr=clip.color_intr,
                    **{name: stream[index] for name, stream in streams.items()},
                )
                frame_id += 1
            if not self.loop:
                return
