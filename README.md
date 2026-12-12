# RealSense explorer

A local web UI for Intel RealSense D400 depth cameras. It streams colourized
depth, colour and both infrared images, measures distance under the cursor,
shows depth statistics, IMU readings and a live 3D point cloud, and builds a
control for every option the SDK reports on each sensor, each depth
post-processing filter and the depth colourizer. It has been run on macOS
against a D435IF.

## Run

```sh
./setup.sh                        # once: .venv and pyrealsense2 (PyPI wheel on Linux; source build on macOS)
./run.sh                          # sudo on macOS; open http://127.0.0.1:8770
.venv/bin/python app.py --sim     # synthetic frames, no camera or root
```

On macOS, `setup.sh` needs `uv`, CMake and the Xcode command-line tools. On
Linux, it installs PyPI's prebuilt `pyrealsense2` wheel (using `uv` if present,
otherwise `python3 -m venv`). `--port` and `--host` change the listener. Logs
go to `/tmp/realsense-demo.log`. The page reads `static/` from disk on each
request, so UI edits need only a reload.

## macOS constraints

- **Root.** macOS's own UVC driver holds the camera, so librealsense can open
  it only as root. Without root the SDK enumerates the device but fails with
  `failed to set power state`.
- **Python bindings.** PyPI's `pyrealsense2` has no macOS wheels, and the
  community `pyrealsense2-macosx` 2.56.5 wheel segfaults creating the device.
  `setup.sh` builds `pyrealsense2` 2.59.2 from Intel's source and installs it
  into `.venv`. Homebrew's `librealsense` (`rs-enumerate-devices`,
  `realsense-viewer`) works as root too.
- **USB 2.** On a USB 2 link the camera lists fewer modes, and 848×480 @ 30
  with colour fails with `Couldn't resolve requests`. The app then falls back
  to smaller modes and says so in a banner. The header shows the link's USB
  type.
- **IMU.** The D435IF's accelerometer and gyro report `No device connected`
  through librealsense on macOS; the rest of the app runs without them.

## Linux

Tested end-to-end on Ubuntu x86_64 against a D435 over USB 3.2 (5 Gbps). PyPI's
`pyrealsense2` publishes Linux wheels (`x86_64` for Python 3.10–3.14 and
`aarch64` for Python 3.9–3.12), so `./setup.sh` installs without a source build
and `./run.sh` runs without `sudo`:

```sh
./setup.sh
./run.sh --host 0.0.0.0
```

The wheel reaches the camera through the kernel's `uvcvideo` driver. Ubuntu's
cloud-image kernels leave it out, so install `linux-modules-extra-$(uname -r)`
first or the SDK finds no device. Non-root access works when the user has
read/write access to `/dev/video*` (desktop session ACLs, `video` group, or
Intel's udev rules); otherwise run under `sudo`.

QEMU USB passthrough from a macOS host cannot stand in for real Linux hardware.
An Ubuntu 24.04 guest given the D435IF through `-device usb-host` saw the
camera and its video nodes, but QEMU 11.1 aborted as soon as streaming started.
That happened with xHCI, with EHCI, and with `pipeline=off`. UTM's own USB
sharing does not offer the camera, because macOS's driver holds it.

## How it works

`app.py` runs one camera thread that starts a librealsense pipeline, applies
the enabled filters (decimation, threshold, then spatial and temporal
optionally in the disparity domain, then hole filling), colourizes depth and
JPEG-encodes only the streams a browser is showing. An aiohttp server pushes
those frames and 10 Hz telemetry over one WebSocket and serves the option,
filter, stream-configuration, point and point-cloud endpoints. The point cloud
deprojects the processed depth with its intrinsics and colours each point by
projecting it into the colour camera through the depth-to-colour extrinsics.
`static/app.js` renders the streams on canvases, the point cloud in WebGL and
the controls from each option's reported range, labels and description.

## Hand tracking

The explorer serves `GET /api/tracking`, `POST /api/tracking`, and
`/ws/hand`. Camera runs start in `off` mode and `app.py --sim` starts in
`sim` mode. The headless runner serves the same tracking endpoints plus
`GET /health`, without opening a RealSense device.

```sh
.venv/bin/python -m tracking.cli --sim --port 8771 --fps 60
.venv/bin/python -m tracking.cli --clip /tmp/d435_fixture.npz --port 8771
curl -X POST http://127.0.0.1:8771/api/tracking \
  -H 'Content-Type: application/json' \
  -d '{"mode":"sim","filter":{"enabled":true,"min_cutoff":1.5,"beta":0.5,"d_cutoff":1}}'
```

State responses include the active mode and available modes, filter settings,
workspace, mount, tracker params, metrics, and the latest frame sequence.
Updates accept partial `filter`, `workspace`, `mount`, and `params` objects
alongside `mode`. WebSocket clients receive state on connect and after a
successful configuration update. A client can send `{"ping":123}` for a `pong` or
`{"config":{"mode":"off"}}` to update the configuration. When frames arrive,
the socket sends the newest frame. A slow client may skip intermediate frames.

A `realsim-hand-v1` `hand_frame` contains the mode, frame ID, timestamp and
compute duration in milliseconds, workspace, mount, metrics, hands, and debug
data. A hand has a side, tip, pinch state and strength, confidence, and
optional OpenXR joint positions, joint orientations (XYZW), and 2D landmarks
in OpenXR joint order. Positions are in meters in the mounted coordinate
frame. Workspace bounds are in the input camera's optical frame. Pixels
stay in the named source stream's image coordinates. Missing optional values
and non-finite numbers are encoded as JSON `null`.

NPZ clips store synchronized `depth`, `aligned_depth`, `ir1`, `ir2`, and
`color` arrays when those streams are present. Calibration uses `depth_scale`
(meters per depth unit), `depth_intr` and `color_intr` in
`[width, height, fx, fy, ppx, ppy]` order, and the optional depth-to-color
extrinsics `d2c_rot` and `d2c_trans`. `--clip` loops those frames with a
synthetic clock. The built-in `sim` tracker generates a hand using the clip's
depth intrinsics for projection.
