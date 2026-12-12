"""aiohttp endpoints shared by the explorer and the headless runner."""

import asyncio
import json
from contextlib import suppress

from aiohttp import WSMsgType, web

from .base import TrackerManager
from .protocol import PROTOCOL_VERSION
from .recorder import ClipRecorder, RecorderBusy


def add_tracking_routes(app: web.Application, tracker: TrackerManager) -> None:
    sockets: set[web.WebSocketResponse] = set()

    async def get_state(_: web.Request) -> web.Response:
        return web.json_response(await asyncio.to_thread(tracker.get_state))

    async def update_config(req: web.Request) -> web.Response:
        try:
            state = await asyncio.to_thread(tracker.update_config, await req.json())
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(state)

    async def hand_socket(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(req)
        sockets.add(ws)

        async def read() -> None:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    body = json.loads(msg.data)
                    if not isinstance(body, dict):
                        raise ValueError("WebSocket message must be an object")
                    if "config" in body:
                        await asyncio.to_thread(tracker.update_config, body["config"])
                    if "ping" in body:
                        # Reject non-JSON values accepted by Python's lenient parser.
                        pong = json.dumps({"protocol": PROTOCOL_VERSION, "type": "pong", "pong": body["ping"]},
                                          allow_nan=False)
                        await ws.send_str(pong)
                except ValueError as exc:
                    await ws.send_json({"protocol": PROTOCOL_VERSION, "type": "error", "error": str(exc)})

        reader = asyncio.create_task(read())
        revision, seq = -1, -1
        try:
            while not ws.closed and not reader.done():
                revision, seq, state, frame = await asyncio.to_thread(tracker.poll, revision, seq)
                if state is not None:
                    await ws.send_json(state)
                if frame is not None:
                    await ws.send_json(frame)
                await asyncio.wait({reader}, timeout=0.008)
        except ConnectionResetError:
            pass
        finally:
            sockets.discard(ws)
            reader.cancel()
            with suppress(asyncio.CancelledError, ConnectionResetError):
                await reader
        return ws

    async def close_sockets(_: web.Application) -> None:
        for ws in tuple(sockets):
            await ws.close(code=1001, message=b"server shutdown")

    app.router.add_get("/api/tracking", get_state)
    app.router.add_post("/api/tracking", update_config)
    app.router.add_get("/ws/hand", hand_socket)
    app.on_shutdown.append(close_sockets)


def add_recording_routes(app: web.Application, recorder: ClipRecorder) -> None:
    """``POST /api/tracking/record`` starts a bounded clip; ``GET`` reports its status."""

    async def start(req: web.Request) -> web.Response:
        try:
            body = await req.json() if req.can_read_body else None
        except ValueError:
            return web.json_response({"error": "record request must be JSON"}, status=400)
        try:
            return web.json_response(recorder.start(body))
        except RecorderBusy as exc:
            return web.json_response({**recorder.status(), "error": str(exc)}, status=409)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)

    async def status(_: web.Request) -> web.Response:
        return web.json_response(recorder.status())

    app.router.add_get("/api/tracking/record", status)
    app.router.add_post("/api/tracking/record", start)
