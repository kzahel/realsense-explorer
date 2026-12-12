"""Serve the hand tracking protocol from a simulated hand or a recorded clip."""

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from itertools import count
from math import isfinite

from aiohttp import web

from .base import TrackerManager
from .clip import Clip, ClipPlayer, load_clip
from .protocol import FramePacket
from .web import add_tracking_routes


def make_app(*, fps: float = 60.0, clip: Clip | None = None) -> web.Application:
    if fps <= 0 or not isfinite(fps):
        raise ValueError("fps must be positive and finite")

    app = web.Application()
    tracker = TrackerManager()
    tracker.update_config({"mode": "sim"})
    add_tracking_routes(app, tracker)

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "source": "sim" if clip is None else "clip", "mode": tracker.mode})

    async def frames() -> None:
        source = (
            ClipPlayer(clip, fps=fps, loop=True) if clip is not None
            else (FramePacket(frame_id / fps, frame_id, None) for frame_id in count())
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        for packet in source:
            if tracker.mode != "off":
                await asyncio.to_thread(tracker.publish_frame, packet)
            deadline += 1 / fps
            now = loop.time()
            if deadline < now:
                deadline = now
            await asyncio.sleep(deadline - now)

    async def run_frames(_: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(frames())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app.router.add_get("/health", health)
    app.cleanup_ctx.append(run_frames)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sim", action="store_true", help="generate synthetic hand frames")
    source.add_argument("--clip", help="loop synchronized frames from an NPZ clip")
    parser.add_argument("--fps", type=float, help="frames per second (sim: 60, clip: 30)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()

    fps = args.fps if args.fps is not None else (60.0 if args.sim else 30.0)
    try:
        app = make_app(fps=fps, clip=load_clip(args.clip) if args.clip else None)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
