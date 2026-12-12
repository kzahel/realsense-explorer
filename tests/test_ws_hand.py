import asyncio
from pathlib import Path

import pytest
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

from app import SimCamera, make_app
from tracking.base import BaseTracker, SimHandTracker, TrackerManager, TrackerRegistry
from tracking.cli import make_app as make_tracking_app
from tracking.clip import load_clip
from tracking.filters import WorkspaceConfig
from tracking.protocol import (
    OPENXR_JOINT_NAMES, PROTOCOL_VERSION, CameraIntrinsics, FramePacket, TrackedHand, TrackedTip, TrackerResult,
)


async def receive_type(ws, kind, *, where=lambda _: True):
    async def receive():
        while True:
            message = await ws.receive_json()
            if message["type"] == kind and where(message):
                return message

    return await asyncio.wait_for(receive(), timeout=3)


def test_headless_websocket_and_live_config():
    async def exercise():
        async with TestClient(TestServer(make_tracking_app(fps=60))) as client:
            async with client.get("/health") as response:
                assert await response.json() == {"status": "ok", "source": "sim", "mode": "sim"}
            async with client.get("/api/tracking") as response:
                state = await response.json()
                assert response.status == 200
                assert state["mode"] == "sim"
                assert set(state["modes"]) == {"off", "depth_tip", "mediapipe_hand", "marker", "sim"}
                assert state["filter"]["enabled"] is True
            async with client.ws_connect("/ws/hand") as ws:
                assert (await ws.receive_json(timeout=3))["type"] == "tracking_state"
                frame = await receive_type(ws, "hand_frame")
                assert frame["protocol"] == PROTOCOL_VERSION
                assert frame["mode"] == "sim"
                assert list(frame["hands"][0]["joints"]) == list(OPENXR_JOINT_NAMES)
                later = await receive_type(ws, "hand_frame")
                assert later["frame_id"] > frame["frame_id"]
                assert later["timestamp_ms"] > frame["timestamp_ms"]
                await ws.send_json({"ping": {"token": 12}})
                assert (await receive_type(ws, "pong"))["pong"] == {"token": 12}
                await ws.send_json({"config": {"mode": "sim"}})
                assert (await receive_type(ws, "tracking_state"))["mode"] == "sim"

                async with client.post("/api/tracking", json={"mode": "off"}) as response:
                    assert (await response.json())["mode"] == "off"
                off = await receive_type(ws, "tracking_state", where=lambda msg: msg["mode"] == "off")
                await asyncio.sleep(0.05)
                async with client.get("/api/tracking") as response:
                    assert (await response.json())["seq"] == off["seq"]

                await ws.send_json({"config": {"mode": "sim", "filter": {
                    "enabled": False, "min_cutoff": 2.0, "beta": 0.25, "d_cutoff": 3.0,
                }, "mount": {"preset": "raw_camera"}}})
                state = await receive_type(ws, "tracking_state", where=lambda msg: msg["mode"] == "sim")
                assert state["filter"] == {"enabled": False, "min_cutoff": 2.0, "beta": 0.25, "d_cutoff": 3.0}
                frame = await receive_type(ws, "hand_frame")
                assert frame["mount"]["preset"] == "raw_camera"
                hand, = frame["hands"]
                intr = CameraIntrinsics(640, 480, 420, 420, 320, 240)
                assert hand["tip"]["pixel"] == pytest.approx(intr.project(*hand["tip"]["position"]))
                assert hand["landmarks_2d"][10] == hand["tip"]["pixel"]

                async with client.post("/api/tracking", json={"mode": "off", "filter": {"d_cutoff": 0}}) as response:
                    assert response.status == 400
                await ws.send_json({"config": {"mount": {"preset": "invalid"}}})
                assert "unknown mount preset" in (await receive_type(ws, "error"))["error"]
                async with client.get("/api/tracking") as response:
                    assert (await response.json())["mode"] == "sim"

    asyncio.run(exercise())


def test_explorer_sim_preserves_existing_routes():
    async def exercise():
        cam = SimCamera()
        session = asyncio.create_task(asyncio.to_thread(cam._session))
        try:
            async with TestClient(TestServer(make_app(cam))) as client:
                async with client.get("/") as response:
                    assert response.status == 200
                    assert "<html" in await response.text()
                async with client.get("/api/state") as response:
                    assert response.status == 200
                    assert "filters" in await response.json()
                async with client.ws_connect("/ws") as old_socket:
                    telemetry = await receive_type(old_socket, "telemetry")
                    assert "streams" in telemetry
                    await old_socket.send_json({"subscribe": ["depth"]})
                    while True:
                        message = await old_socket.receive(timeout=3)
                        if message.type == WSMsgType.BINARY:
                            assert message.data[:3] == bytes((0, 0xFF, 0xD8))
                            break
                        assert message.type == WSMsgType.TEXT
                async with client.ws_connect("/ws/hand") as hand_socket:
                    assert (await receive_type(hand_socket, "tracking_state"))["mode"] == "off"
                    async with client.post("/api/tracking", json={"mode": "sim"}) as response:
                        assert response.status == 200
                    frame = await receive_type(hand_socket, "hand_frame")
                    assert frame["hands"][0]["side"] == "right"
                    assert frame["frame_id"] >= 1
        finally:
            cam.restart.set()
            await asyncio.wait_for(session, timeout=3)

    asyncio.run(exercise())


def test_clip_server_uses_fixture_calibration():
    path = Path("/tmp/d435_fixture.npz")
    if not path.is_file():
        pytest.skip("D435 fixture is unavailable")
    clip = load_clip(path)

    async def exercise():
        async with TestClient(TestServer(make_tracking_app(fps=60, clip=clip))) as client:
            async with client.get("/health") as response:
                assert (await response.json())["source"] == "clip"
            async with client.ws_connect("/ws/hand") as ws:
                await ws.send_json({"config": {"mount": {"preset": "raw_camera"}, "filter": {"enabled": False}}})
                await receive_type(ws, "tracking_state", where=lambda msg: msg["mount"]["preset"] == "raw_camera")
                frame = await receive_type(ws, "hand_frame", where=lambda msg: msg["frame_id"] >= len(clip))
                tip = frame["hands"][0]["tip"]
                assert tip["pixel"] == pytest.approx(clip.depth_intr.project(*tip["position"]))

    asyncio.run(exercise())


def test_simulated_pinch_uses_same_joint_as_tip():
    tracker = SimHandTracker()
    workspace = WorkspaceConfig()
    open_hand, = tracker.process(FramePacket(0, 1, None), workspace).hands
    closed_hand, = tracker.process(FramePacket(1.5, 2, None), workspace).hands
    assert not open_hand.pinching and open_hand.pinch_strength == 0
    assert closed_hand.pinching and closed_hand.pinch_strength == 1
    for hand in (open_hand, closed_hand):
        assert hand.tip.position == hand.joints["index_tip"]
        assert len(hand.landmarks_2d) == 26
    assert closed_hand.joints["index_tip"][0] - closed_hand.joints["thumb_tip"][0] == pytest.approx(0.003, abs=0.001)


def test_manager_registered_tracker_and_smoothing():
    class ProbeTracker(BaseTracker):
        name, label, description = "probe", "Probe", "Test the tracker extension interface."
        needs_aligned_depth = True
        offset = 0.0

        def get_params(self):
            return {"offset": self.offset}

        def set_params(self, params):
            self.offset = float(params["offset"])
            return self.get_params()

        def process(self, packet, workspace):
            x = packet.timestamp_s + self.offset
            hands = [
                TrackedHand(side=side, tip=TrackedTip((sign * x, 0, 0.5)), joints={"palm": (sign * x * 2, 0, 0.5)})
                for side, sign in (("left", 1), ("right", -1))
            ]
            return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000, 0, hands, {})

    registry = TrackerRegistry()
    registry.register(ProbeTracker())
    manager = TrackerManager(registry)
    state = manager.update_config({"mode": "probe", "params": {"offset": 0.1}})
    assert state["params"] == {"offset": 0.1}
    assert manager.needs_aligned_depth
    manager.process_frame(FramePacket(0.0, 0, None))
    frame = manager.process_frame(FramePacket(0.1, 1, None))
    left, right = frame["hands"]
    x = left["tip"]["position"][0]
    assert -0.2 < x < -0.1
    assert right["tip"]["position"][0] == pytest.approx(-x)
    assert left["joints"]["palm"][0] == pytest.approx(x * 2, abs=0.01)
    manager.update_config({"filter": {"enabled": False}, "workspace": {"min_z": 0.3}})
    left, right = manager.process_frame(FramePacket(0.1, 2, None))["hands"]
    assert left["tip"]["position"][0] == pytest.approx(-0.2)
    assert right["joints"]["palm"][0] == pytest.approx(0.4)
    off = manager.update_config({"mode": "off"})
    manager.publish_frame(FramePacket(0.2, 3, None))
    assert manager.get_state()["seq"] == off["seq"]
    assert manager.get_state()["metrics"]["frames_total"] == 0
