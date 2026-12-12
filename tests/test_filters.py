import math

import numpy as np
import pytest

from tracking.filters import MountConfig, OneEuroFilter, OneEuroFilter3D, TrackingMetrics, WorkspaceConfig


def test_one_euro_smooths_noise_and_responds_to_steps():
    smooth = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    adaptive = OneEuroFilter(min_cutoff=1.0, beta=4.0)
    output = [smooth.filter((-1) ** i * 0.01, i / 60) for i in range(60)]
    for i in range(60):
        adaptive.filter((-1) ** i * 0.01, i / 60)
    assert max(abs(value) for value in output[30:]) < 0.001
    smooth_step = smooth.filter(1.0, 1.0)
    assert 0 < smooth_step < 0.2
    assert smooth_step < adaptive.filter(1.0, 1.0) < 1.0


def test_one_euro_gap_and_clock_reset():
    scalar = OneEuroFilter(max_gap_s=0.35)
    assert scalar.filter(0.0, 0.0) == 0
    assert 0 < scalar.filter(1.0, 0.1) < 1
    assert scalar.filter(2.0, 0.50) == 2
    assert scalar.filter(3.0, 0.50) == 3
    assert scalar.filter(4.0, 0.30) == 4
    scalar.reset()
    assert scalar.filter(5.0, 0.35) == 5

    vector = OneEuroFilter3D()
    assert vector.filter((0.0, 0.0, 0.0), 0.0) == (0.0, 0.0, 0.0)
    assert vector.filter((1.0, 2.0, -3.0), 0.1) == pytest.approx(
        tuple(v * (0.2 * math.pi / (1 + 0.2 * math.pi)) for v in (1.0, 2.0, -3.0))
    )
    assert vector.filter((1.0, 2.0, -3.0), 0.5) == (1.0, 2.0, -3.0)


def test_workspace_bounds_and_atomic_update():
    ws = WorkspaceConfig()
    assert ws.contains((-0.35, 0.25, 0.20))
    assert not ws.contains((0.0, 0.0, 0.9))
    ws.update({"max_z": 0.95, "max_x": 0.10})
    assert ws.contains((0.0, 0.0, 0.9))
    assert not ws.contains((0.11, 0.0, 0.9))
    before = ws.to_dict()
    for changes in ({"max_z": 0.1, "max_x": 0.2}, {"min_x": float("nan")}, {"width": 1}):
        with pytest.raises(ValueError):
            ws.update(changes)
        assert ws.to_dict() == before


def test_mount_sign_and_transform():
    xyz = (1.0, 2.0, 3.0)
    assert MountConfig("raw_camera").transform_point(xyz) == xyz
    assert MountConfig("front_mirrored").transform_point(xyz) == (-1.0, -2.0, 3.0)
    desk = MountConfig("desk_angled", 30.0)
    assert desk.transform_point(xyz) == pytest.approx((-1, 1.5 - math.sqrt(3), 1 + 1.5 * math.sqrt(3)))
    assert desk.transform_direction((0, 0, 1)) == pytest.approx((0, 0.5, math.sqrt(3) / 2))
    assert MountConfig("desk_angled", -30).transform_direction((0, 0, 1))[1] == pytest.approx(-0.5)
    assert desk.transform_orientation((0, 0, 0, 1)) == pytest.approx(
        (0, math.sin(math.pi / 12), math.cos(math.pi / 12), 0)
    )


def test_metrics_timing_and_transitions():
    metrics = TrackingMetrics()
    for i, tracked in enumerate((True, True, False, False, True)):
        metrics.update(i / 60, 1.0 if i == 0 else 2.0, tracked, (0.0, 0.0, 0.5))
    stats = metrics.to_dict()
    assert stats["tracker_fps"] == pytest.approx(60)
    assert stats["compute_ms"] == pytest.approx(2 - 0.9 ** 4)
    assert stats["frames_total"] == 5
    assert stats["frames_tracked"] == 3
    assert stats["active_ratio"] == pytest.approx(0.6)
    assert stats["dropout_count"] == stats["reacquire_count"] == 1
    metrics.reset()
    assert all(value == 0 for value in metrics.to_dict().values())
    metrics.update(0.0, 1.0, False)
    metrics.update(1.0, 1.0, False)
    assert metrics.tracker_fps == 1.0


def test_metrics_jitter_matches_stationary_noise_and_rejects_motion():
    metrics = TrackingMetrics()
    rng = np.random.default_rng(356)
    noise = rng.normal(0, 0.0007, (180, 3))
    for i, (x, y, z) in enumerate(noise):
        metrics.update(i / 60, 0.5, True, (x, y, 0.5 + z))
    expected = (np.mean(np.sum(noise[-60:] ** 2, axis=1))) ** 0.5 * 1000
    assert metrics.jitter_rms_mm == pytest.approx(expected, rel=0.20)
    for i in range(180, 190):
        metrics.update(i / 60, 0.5, True, ((i - 180) * 0.02, 0.0, 0.5))
    assert metrics.jitter_rms_mm == 0.0
