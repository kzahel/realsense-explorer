import asyncio
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from app import SimCamera, make_app
from tracking.base import BaseTracker, TrackerManager, TrackerRegistry
from tracking.clip import load_clip
from tracking.filters import MountConfig
from tracking.protocol import (
    OPENXR_JOINT_NAMES, PROTOCOL_VERSION, CameraIntrinsics, FramePacket, TrackedHand, TrackedTip, TrackerResult,
)
from tracking.recorder import ClipRecorder, RecorderBusy
from tracking.worker import LatestFrameWorker

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "static" / "app.js"
NODE = shutil.which("node")


async def receive_type(ws, kind, *, where=lambda _: True, timeout=5):
    async def receive():
        while True:
            message = await ws.receive_json()
            if message["type"] == kind and where(message):
                return message

    return await asyncio.wait_for(receive(), timeout=timeout)


def run_sim(exercise, cam=None):
    """Run ``exercise(client, cam)`` against a live SimCamera session, then stop it."""
    cam = cam or SimCamera()

    async def main():
        session = asyncio.create_task(asyncio.to_thread(cam._session))
        try:
            async with TestClient(TestServer(make_app(cam))) as client:
                await exercise(client, cam)
        finally:
            cam.restart.set()
            await asyncio.wait_for(session, timeout=5)

    asyncio.run(main())
    return cam


async def wait_recording(client, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        async with client.get("/api/tracking/record") as response:
            assert response.status == 200
            status = await response.json()
        if status["state"] not in ("recording", "saving"):
            return status
        await asyncio.sleep(0.05)
    raise AssertionError("recording did not finish")


# ----- clip recording -----

def test_record_endpoint_writes_loadable_clip():
    saved = []

    async def exercise(client, cam):
        async with client.get("/api/tracking/record") as response:
            assert (await response.json())["state"] == "idle"
        async with client.post("/api/tracking/record", json={"duration_s": 2.0, "max_frames": 6}) as response:
            assert response.status == 200
            status = await response.json()
        assert status["state"] == "recording"
        assert (status["duration_s"], status["max_frames"]) == (2.0, 6)
        status = await wait_recording(client)
        assert status["state"] == "done", status
        saved.append(Path(status["path"]))
        assert status["frames"] == 6
        assert status["streams"] == ["depth", "ir1", "ir2", "color"]

    try:
        run_sim(exercise)
        path, = saved
        assert path.parent == Path("/tmp")
        assert re.fullmatch(r"realsense-clip-\d{8}-\d{6}(-\d+)?\.npz", path.name)
        clip = load_clip(path)
        assert len(clip) == 6
        assert clip.depth.shape == (6, 480, 848) and clip.depth.dtype == np.uint16
        assert clip.color.shape == (6, 480, 640, 3)
        assert clip.ir1.shape == clip.ir2.shape == (6, 480, 848)
        assert clip.aligned_depth is None
        assert clip.depth_scale == pytest.approx(0.001)
        assert clip.depth_intr == CameraIntrinsics(848, 480, 425.0, 425.0, 424.0, 240.0)
        assert clip.color_intr == CameraIntrinsics(640, 480, 380.0, 380.0, 320.0, 240.0)
        np.testing.assert_allclose(clip.d2c_trans, [-0.015, 0, 0], atol=1e-7)
        np.testing.assert_array_equal(clip.d2c_rot, np.eye(3))
        assert not path.with_name(path.name + ".part").exists()
    finally:
        for path in saved:
            path.unlink(missing_ok=True)


def test_record_endpoint_validates_and_clamps():
    saved = []

    async def exercise(client, cam):
        for body in ({"duration_s": "3"}, {"max_frames": True}, {"duration_s": float("nan")}, {"fps": 30}, [1]):
            async with client.post("/api/tracking/record", data=json.dumps(body),
                                   headers={"content-type": "application/json"}) as response:
                assert response.status == 400, body
                assert "error" in await response.json()
        async with client.post("/api/tracking/record", data="{not json",
                               headers={"content-type": "application/json"}) as response:
            assert response.status == 400
        async with client.get("/api/tracking/record") as response:
            assert (await response.json())["state"] == "idle"

        async with client.post("/api/tracking/record", json={"duration_s": 0.01, "max_frames": 0}) as response:
            status = await response.json()
        assert (status["duration_s"], status["max_frames"]) == (ClipRecorder.MIN_DURATION_S, 1)
        status = await wait_recording(client)
        saved.append(Path(status["path"]))
        assert status["state"] == "done" and status["frames"] == 1

        async with client.post("/api/tracking/record", json={"duration_s": 99, "max_frames": 10**6}) as response:
            status = await response.json()
        assert (status["duration_s"], status["max_frames"]) == (ClipRecorder.MAX_DURATION_S, ClipRecorder.MAX_FRAMES)
        async with client.post("/api/tracking/record") as response:  # empty body while busy
            assert response.status == 409
            busy = await response.json()
            assert busy["state"] == "recording" and "busy" in busy["error"]
        await asyncio.sleep(0.25)  # capture a few frames, then end the 5 s clip early
        cam.recorder._deadline = 0
        status = await wait_recording(client)
        saved.append(Path(status["path"]))
        assert status["state"] == "done" and 1 <= status["frames"] <= ClipRecorder.MAX_FRAMES
        assert len(load_clip(saved[-1])) == status["frames"]

    try:
        run_sim(exercise)
    finally:
        for path in saved:
            path.unlink(missing_ok=True)


def _packet(i, **streams):
    return FramePacket(i / 30, i, streams.pop("depth", None), depth_intr=CameraIntrinsics(8, 6, 10, 10, 4, 3), **streams)


def test_recorder_skips_frames_missing_first_streams(tmp_path):
    recorder = ClipRecorder(tmp_path)
    recorder.start({"duration_s": 5, "max_frames": 3})
    depth = lambda v: np.full((6, 8), v, np.uint16)
    color = lambda v: np.full((3, 4, 3), v, np.uint8)
    recorder.add(_packet(0, depth=depth(1), color=color(1)))
    recorder.add(_packet(1, depth=depth(2)))                                   # missing color: skipped
    recorder.add(_packet(2, depth=depth(3), color=np.zeros((4, 4, 3), np.uint8)))  # resized: skipped
    recorder.add(_packet(3, depth=depth(4), color=color(4), ir1=np.zeros((6, 8), np.uint8)))  # extra ir1 dropped
    assert recorder.status()["frames"] == 2 and recorder.status()["skipped"] == 2
    recorder.add(_packet(4, depth=depth(5), color=color(5)), d2c=(np.eye(3), np.zeros(3)))
    recorder.wait_saved(10)
    status = recorder.status()
    assert status["state"] == "done", status
    clip = load_clip(status["path"])
    assert clip.depth[:, 0, 0].tolist() == [1, 4, 5]
    assert clip.ir1 is None and clip.d2c_rot is None  # calibration comes from the first frame
    with pytest.raises(RecorderBusy):
        recorder._state = "saving"
        recorder.start()


def test_recorder_without_frames_times_out(tmp_path):
    recorder = ClipRecorder(tmp_path)
    recorder.start({"duration_s": 0.5})
    assert recorder.active
    recorder._deadline = time.monotonic() - 0.01
    status = recorder.status()
    assert status["state"] == "error" and "no frames" in status["error"]
    assert not recorder.active and not list(tmp_path.iterdir())
    recorder.add(_packet(0, depth=np.zeros((6, 8), np.uint16)))
    assert recorder.status()["frames"] == 0


def test_recorder_save_failure_reports_error(tmp_path):
    recorder = ClipRecorder(tmp_path / "missing-dir")
    recorder.start({"max_frames": 1})
    recorder.add(_packet(0, depth=np.zeros((6, 8), np.uint16)))
    recorder.wait_saved(10)
    status = recorder.status()
    assert status["state"] == "error" and status["path"] is None and status["error"]


def test_recorder_never_retains_a_frame_past_the_memory_cap(tmp_path, monkeypatch):
    # save_clip stacks while per-frame arrays are alive, so capture is capped at half the peak budget.
    assert ClipRecorder.MAX_CAPTURE_BYTES * 2 <= ClipRecorder.MAX_BYTES
    frame = np.zeros((6, 8), np.uint16)  # 96 bytes
    monkeypatch.setattr(ClipRecorder, "MAX_CAPTURE_BYTES", frame.nbytes * 2 + frame.nbytes // 2)
    recorder = ClipRecorder(tmp_path)
    recorder.start({"duration_s": 5, "max_frames": 10})
    added = []

    class Frames(list):
        def append(self, packet):
            added.append(packet.frame_id)
            assert recorder._bytes + packet.depth.nbytes <= ClipRecorder.MAX_CAPTURE_BYTES
            super().append(packet)

    recorder._frames = Frames()
    for i in range(3):
        recorder.add(_packet(i, depth=frame.copy()))
    recorder.wait_saved(10)
    status = recorder.status()
    assert added == [0, 1]  # the third frame would exceed the cap, so it is never appended
    assert status["state"] == "done" and status["frames"] == 2
    assert recorder._bytes <= ClipRecorder.MAX_CAPTURE_BYTES
    assert len(load_clip(status["path"])) == 2

    # A first frame that alone exceeds the cap is rejected with a clear error.
    monkeypatch.setattr(ClipRecorder, "MAX_CAPTURE_BYTES", frame.nbytes - 1)
    recorder = ClipRecorder(tmp_path / "big")
    recorder.start()
    recorder.add(_packet(0, depth=frame))
    status = recorder.status()
    assert status["state"] == "error" and "memory budget" in status["error"] and status["frames"] == 0


# ----- async tracking worker -----

class SlowTracker(BaseTracker):
    name, label, description = "slow", "Slow", "Takes longer than a camera frame."

    def process(self, packet, workspace):
        time.sleep(0.12)
        hand = TrackedHand(tip=TrackedTip((0.01, 0.02, 0.5), pixel=(10.0, 20.0)), side="right")
        return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000, 0.0, [hand], {})


def tracking_threads():
    return [t for t in threading.enumerate() if t.name == "tracking-worker" and t.is_alive()]


def test_latest_frame_worker_drops_stale_frames():
    seen, release = [], threading.Event()

    def process(packet):
        release.wait(5)
        seen.append(packet.frame_id)

    worker = LatestFrameWorker(process)
    started = time.perf_counter()
    for i in range(20):
        worker.submit(FramePacket(i, i, None))
    assert time.perf_counter() - started < 0.1  # never waits for inference
    release.set()
    deadline = time.monotonic() + 3
    while seen[-1:] != [19] and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.stop()
    assert seen[-1] == 19 and len(seen) <= 3
    assert worker.dropped == 20 - len(seen) and worker.submitted == 20
    assert not worker.alive and not tracking_threads()


def test_async_tracking_does_not_block_capture():
    registry = TrackerRegistry(include_defaults=False)
    registry.register(SlowTracker())
    cam = SimCamera()
    cam.tracker = TrackerManager(registry)
    before = set(threading.enumerate())

    async def exercise(client, cam):
        async with client.ws_connect("/ws/hand") as ws:
            assert (await receive_type(ws, "tracking_state"))["mode"] == "off"
            async with client.post("/api/tracking", json={"mode": "slow"}) as response:
                assert response.status == 200
            frames = [await receive_type(ws, "hand_frame") for _ in range(4)]
        for frame in frames:
            assert frame["protocol"] == PROTOCOL_VERSION and frame["mode"] == "slow"
            assert frame["hands"][0]["tip"]["pixel"] == [10.0, 20.0]
        assert [f["frame_id"] for f in frames] == sorted({f["frame_id"] for f in frames})
        assert all(b["timestamp_ms"] > a["timestamp_ms"] for a, b in zip(frames, frames[1:]))
        # Inference at ~8 Hz must not slow the 30 Hz capture loop.
        assert cam.stream_stats["depth"]["fps"] > 18
        assert cam.process_ms < 100
        stats = cam.tracking_worker.stats()
        assert stats["dropped"] > 0 and stats["processed"] < stats["submitted"]
        assert len(tracking_threads()) == 1
        async with client.get("/api/tracking") as response:
            assert (await response.json())["metrics"]["tracker_fps"] < 15

    run_sim(exercise, cam)
    deadline = time.monotonic() + 3
    while tracking_threads() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not [t for t in threading.enumerate() if t not in before and t.is_alive()]


def test_sim_camera_streams_sim_hand_over_ws():
    async def exercise(client, cam):
        async with client.ws_connect("/ws/hand") as ws:
            await receive_type(ws, "tracking_state")
            async with client.post("/api/tracking", json={"mode": "sim", "mount": {"preset": "desk_angled"}}) as response:
                assert response.status == 200
            frame = await receive_type(ws, "hand_frame")
            assert frame["protocol"] == PROTOCOL_VERSION and list(frame["hands"][0]["joints"]) == list(OPENXR_JOINT_NAMES)
            later = await receive_type(ws, "hand_frame", where=lambda m: m["frame_id"] > frame["frame_id"])
            assert later["timestamp_ms"] > frame["timestamp_ms"]
        async with client.post("/api/tracking", json={"mode": "off"}) as response:
            assert response.status == 200
        async with client.ws_connect("/ws") as ws:
            telemetry = await receive_type(ws, "telemetry")
            assert telemetry["tracking_worker"]["processed"] >= 2

    run_sim(exercise)
    assert not tracking_threads()


class BlockingTracker(BaseTracker):
    """Blocks in process() until released; records any set_params/reset overlapping it."""

    name, label, description = "blocking", "Blocking", "Waits until released."

    def __init__(self, *, fail=False):
        self.entered, self.release = threading.Event(), threading.Event()
        self.fail, self.in_process, self.overlaps, self.calls = fail, False, [], []
        self._params = {"gain": 1.0}

    def process(self, packet, workspace):
        self.in_process = True
        try:
            self.entered.set()
            self.release.wait(5)
            if self.fail:
                raise RuntimeError("stale tracker failure")
            return TrackerResult(self.name, packet.frame_id, packet.timestamp_s * 1000, 0.0,
                                 [TrackedHand(tip=TrackedTip((0, 0, 0.5)))], {})
        finally:
            self.in_process = False

    def get_params(self):
        return dict(self._params)

    def set_params(self, params):
        self.calls.append("set_params")
        if self.in_process:
            self.overlaps.append("set_params")
        self._params = self._params | params
        return self.get_params()

    def reset(self):
        self.calls.append("reset")
        if self.in_process:
            self.overlaps.append("reset")


def blocking_manager(**kwargs):
    tracker = BlockingTracker(**kwargs)
    registry = TrackerRegistry(include_defaults=False)
    registry.register(tracker)
    manager = TrackerManager(registry)
    manager.update_config({"mode": "blocking"})
    tracker.calls.clear()
    return manager, tracker


def test_manager_polls_never_wait_for_inference_and_config_never_overlaps_it():
    manager, tracker = blocking_manager()
    infer = threading.Thread(target=manager.publish_frame, args=(FramePacket(1.0, 1, None),))
    infer.start()
    updates = []
    try:
        assert tracker.entered.wait(3)
        # (a) Readers only take the state lock, never the tracker lock.
        started = time.perf_counter()
        revision, seq, state, frame = manager.poll(-1, -1)
        before = manager.get_state()
        assert time.perf_counter() - started < 0.2
        assert state["revision"] == before["revision"] == revision and frame is None
        # (b) set_params and reset wait until process() returns.
        update = threading.Thread(target=lambda: updates.extend([
            manager.update_config({"params": {"gain": 2.0}}), manager.update_config({"mode": "off"})]))
        update.start()
        time.sleep(0.15)
        assert update.is_alive() and tracker.calls == []
        assert time.perf_counter() - started < 0.5 and manager.poll(-1, -1)[0] == revision
    finally:
        tracker.release.set()
        infer.join(3)
    update.join(3)
    assert not update.is_alive() and tracker.calls == ["set_params", "reset"] and tracker.overlaps == []
    tuned, state = updates
    assert tuned["params"] == {"gain": 2.0} and tuned["revision"] == revision + 1
    assert state["mode"] == "off" and state["revision"] == revision + 2
    assert manager.poll(-1, -1)[3] is None  # nothing from the old mode survives the switch


def test_manager_discards_results_and_errors_from_superseded_generation():
    for fail in (False, True):
        manager, tracker = blocking_manager(fail=fail)
        tracker.release.set()
        pending = manager.infer_frame(FramePacket(1.0, 1, None))
        assert (pending.error is not None) == fail
        seq = manager.get_state()["seq"]
        manager.update_config({"mode": "off"})
        manager.update_config({"mode": "blocking"})  # same mode again, but a new generation
        assert manager.commit_frame(pending) is None
        assert manager.get_state()["seq"] == seq
        assert manager.poll(-1, -1)[3] is None
        assert manager.get_state()["metrics"]["frames_total"] == 0

    # A current-generation error is still published as an error frame.
    manager, tracker = blocking_manager(fail=True)
    tracker.release.set()
    message = manager.publish_frame(FramePacket(2.0, 2, None))
    assert message["debug"]["error"] == "stale tracker failure" and message["mode"] == "blocking"
    assert manager.poll(-1, -1)[3]["frame_id"] == 2


def test_tracking_state_carries_monotonic_revision():
    manager = TrackerManager(TrackerRegistry(include_defaults=False))
    first = manager.get_state()["revision"]
    updated = manager.update_config({"filter": {"beta": 0.7}})
    assert updated["revision"] == first + 1 == manager.get_state()["revision"]
    revision, _, state, _ = manager.poll(-1, -1)
    assert revision == state["revision"] == updated["revision"]


def test_worker_fences_old_run_after_timed_out_stop():
    entered, release = threading.Event(), threading.Event()
    published = []

    def process(packet):
        if packet.frame_id == 1:
            entered.set()
            release.wait(5)  # slower than stop()'s join timeout
        return packet.frame_id

    worker = LatestFrameWorker(process, published.append)
    worker.start()
    worker.submit(FramePacket(1.0, 1, None))
    assert entered.wait(3)
    old = worker._run.thread
    worker.stop(timeout=0.01)
    assert old.is_alive()  # stop() returned before the slow thread finished
    worker.start()
    worker.submit(FramePacket(2.0, 2, None))
    deadline = time.monotonic() + 3
    while published != [2] and time.monotonic() < deadline:
        time.sleep(0.01)
    release.set()
    old.join(3)
    assert not old.is_alive()
    assert published == [2]  # the old session's frame 1 was never published
    assert worker.fenced == 1 and worker.alive
    worker.stop()
    assert not worker.alive and not tracking_threads()


def test_tracking_timestamps_are_strictly_increasing():
    cam = SimCamera()
    stamps = [cam._tracking_timestamp(t) for t in (5.0, 5.0, 4.0, 6.0)]
    assert all(b > a for a, b in zip(stamps, stamps[1:]))
    assert stamps[-1] == 6.0


# ----- browser code -----

needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@needs_node
def test_app_js_syntax():
    subprocess.run([NODE, "--check", str(APP_JS)], check=True, capture_output=True, timeout=30)


def run_node(script):
    result = subprocess.run([NODE, "-e", script], check=True, capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


@needs_node
def test_js_inverse_mount_matches_python():
    rng = np.random.default_rng(7)
    points = rng.uniform([-0.4, -0.3, 0.1], [0.4, 0.3, 1.2], (12, 3)).tolist()
    mounts = [MountConfig("raw_camera"), MountConfig("front_mirrored"), MountConfig("desk_angled"),
              MountConfig("desk_angled", tilt_deg=-17.5), MountConfig("desk_angled", tilt_deg=63.0)]
    cases = []
    for mount in mounts:
        for p in points:
            d = np.asarray(p) / np.linalg.norm(p)
            cases.append({"mount": mount.to_dict(), "optical": p, "dir": d.tolist(),
                          "mounted": mount.transform_point(tuple(p)), "mounted_dir": mount.transform_direction(tuple(d))})
    out = run_node(f"""
        const m = require({json.dumps(str(APP_JS))});
        const cases = {json.dumps(cases)};
        console.log(JSON.stringify(cases.map(c => ({{
          point: m.inverseMountPoint(c.mounted, c.mount),
          dir: m.inverseMountDir(c.mounted_dir, c.mount),
          forward: m.mountPoint(c.optical, c.mount),
        }}))));
    """)
    assert len(out) == len(cases)
    for case, got in zip(cases, out):
        np.testing.assert_allclose(got["point"], case["optical"], atol=1e-12)
        np.testing.assert_allclose(got["dir"], case["dir"], atol=1e-12)
        np.testing.assert_allclose(got["forward"], case["mounted"], atol=1e-12)
    assert math.isclose(np.linalg.norm(out[-1]["dir"]), 1.0)

    bad = run_node(f"""
        const m = require({json.dumps(str(APP_JS))});
        console.log(JSON.stringify([m.inverseMountPoint(null, {{}}), m.inverseMountPoint([0, null, 1], {{}}),
                                    m.inverseMountPoint([1, 2, 3], undefined)]));
    """)
    assert bad == [None, None, [-1, -2, 3]]  # missing mount means the front_mirrored default


@needs_node
def test_js_hand_skeleton_topology():
    out = run_node(f"""
        const m = require({json.dumps(str(APP_JS))});
        console.log(JSON.stringify({{bones: m.HAND_BONES, joints: m.OPENXR_JOINTS,
          fingers: m.OPENXR_JOINTS.map((_, i) => m.jointFinger(i))}}));
    """)
    assert out["joints"] == list(OPENXR_JOINT_NAMES)
    bones = out["bones"]
    assert len(bones) == 25 and {tuple(b) for b in bones} >= {(1, 0), (4, 5), (1, 6), (9, 10), (24, 25)}
    children = sorted(b for _, b in bones)
    assert children == [i for i in range(26) if i != 1]  # a tree rooted at the wrist
    for parent, child in bones:
        name = OPENXR_JOINT_NAMES[child]
        assert parent == 1 or OPENXR_JOINT_NAMES[parent].split("_")[0] == name.split("_")[0]
        assert name.startswith(out["fingers"][child]) or out["fingers"][child] == "palm"


@needs_node
def test_js_color_hand_points_round_trip_to_depth_cloud():
    rng = np.random.default_rng(11)
    angles = rng.uniform(-0.2, 0.2, 3)
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    R = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
         @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])).astype(np.float32)
    t = np.array([0.0148, -0.0002, 0.0011], np.float32)
    ex = {"d2c_rot": R.astype(np.float64).tolist(), "d2c_trans": t.astype(np.float64).tolist()}
    Rd, td = np.asarray(ex["d2c_rot"]), np.asarray(ex["d2c_trans"])
    depth_points = rng.uniform([-0.3, -0.2, 0.2], [0.3, 0.2, 1.0], (10, 3))
    mounts = [MountConfig("raw_camera"), MountConfig("front_mirrored"), MountConfig("desk_angled", tilt_deg=41.0)]
    cases = []
    for mount in mounts:
        for p in depth_points:
            color = Rd @ p + td  # what a colour-frame tracker reports before mounting
            d = p / np.linalg.norm(p)
            cases.append({"mount": mount.to_dict(), "depth": p.tolist(), "dir": d.tolist(),
                          "reported": mount.transform_point(tuple(color)),
                          "reported_dir": mount.transform_direction(tuple(Rd @ d))})
    out = run_node(f"""
        const m = require({json.dumps(str(APP_JS))});
        const ex = {json.dumps(ex)};
        const cases = {json.dumps(cases)};
        console.log(JSON.stringify({{
          manual: cases.map(c => m.colorToDepthPoint(m.inverseMountPoint(c.reported, c.mount), ex)),
          point: cases.map(c => m.handToCloudPoint(c.reported, 'color', c.mount, ex)),
          dir: cases.map(c => m.handToCloudDir(c.reported_dir, 'color', c.mount, ex)),
          depthSource: m.handToCloudPoint([1, 2, 3], 'depth', {{preset: 'raw_camera'}}, ex),
          noExtrinsics: m.handToCloudPoint([1, 2, 3], 'color', {{preset: 'raw_camera'}}, null),
          bad: m.colorToDepthPoint([1, 2, 3], {{d2c_rot: [[1, 0], [0, 1]], d2c_trans: [0, 0, 0]}}),
        }}));
    """)
    for case, manual, point, direction in zip(cases, out["manual"], out["point"], out["dir"]):
        np.testing.assert_allclose(manual, case["depth"], atol=1e-6)
        np.testing.assert_allclose(point, case["depth"], atol=1e-6)
        np.testing.assert_allclose(direction, case["dir"], atol=1e-6)
    assert out["depthSource"] == [1, 2, 3] and out["noExtrinsics"] == [1, 2, 3] and out["bad"] is None


def test_state_exposes_depth_to_color_extrinsics():
    cam = SimCamera()
    assert cam.state()["extrinsics"] is None
    cam.extrinsics = (np.eye(3, dtype=np.float32), np.array([-0.015, 0, 0], np.float32))
    ex = cam.state()["extrinsics"]
    assert ex["d2c_rot"] == np.eye(3).tolist()
    np.testing.assert_allclose(ex["d2c_trans"], [-0.015, 0, 0], atol=1e-7)
    json.dumps(ex)
