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

Modes:

| Mode | Input | Recommended stream |
| --- | --- | --- |
| `depth_tip` | Bare fingertip from depth-only workspace segmentation; works in the dark | depth 640×480 @ 90, no colour or IR |
| `mediapipe_hand` | MediaPipe 21-landmark hand on colour (or `ir1`), lifted to 3D with aligned depth; 26 OpenXR joints and pinch | depth + colour 640×480 @ 60 |
| `marker` | Bright IR (or HSV-coloured) marker; two markers give the stylus direction | depth + IR 640×480 @ 90 (colour channel: @ 60) |
| `sim` | Synthetic right hand with a repeating pinch | any |

The camera thread hands each frame to a single-slot tracking worker and
continues capturing. If inference is still busy when the next frame arrives,
the pending frame is replaced and counted under `tracking_worker.dropped` in
`/ws` telemetry. Only the streams the active tracker needs are copied out of
librealsense. Polls and configuration updates do not wait for inference. A
frame computed under a configuration that has since changed is discarded.

### Explorer UI

The **Hand tracking** panel in the sidebar has a mode selector and an **Apply
recommended stream** button, which posts the mode's `preferred_config` to
`/api/config`. Diagnostics show the tip position (in the mount frame), pinch
strength, tracker rate, compute time, active ratio, dropouts and
reacquisitions, RMS jitter, busy drops, and any tracker `debug.status` or
`debug.error`. The panel also has controls for the One-Euro filter, the mount
preset and tilt, the workspace bounds, and every parameter of the active
tracker. The page uses `wss://` for both WebSockets when it is served over
HTTPS.

Each video tile has a tracking overlay canvas separate from the hover
crosshair. On the tile named by `tip.source_stream`, it draws the fingertip
target with side, optical Z distance, confidence and a `PINCH` badge; the
stylus shaft from `debug.tail_pixel`; and the 26-joint skeleton from
`landmarks_2d`. Pixels are mapped through the letterboxed image rectangle at
the stream's raw resolution, so decimation does not shift them. The
**3D hand overlay** checkbox draws the tip crosshair (orange while pinching),
a 6 cm direction ray, the joint skeleton and the workspace box into the point
cloud. It uses the cloud's view matrix and repaints on every `hand_frame`,
even when the live cloud is off. Hand positions arrive in the mount frame;
`inverseMountPoint` and `inverseMountDir` in `static/app.js` invert
`MountConfig` exactly, returning them to the optical frame of the cloud.

### Clip recording

`POST /api/tracking/record` with an optional
`{"duration_s": 3.0, "max_frames": 180}` records synchronized raw frames:
`depth`, plus `aligned_depth` (when depth and colour both run), `ir1`, `ir2`,
and `color` when those streams are active. The server clamps the duration to
0.5–5 s and the frame count to 1–300. Saving briefly holds two copies of the
frames, so to keep peak memory within 512 MiB it stops before retaining a
frame that would take captured image data past 256 MiB.
The first frame fixes the stream set; later frames missing one of those
streams, or with a different size, are skipped. A finished recording is
written in the background to `/tmp/realsense-clip-YYYYMMDD-HHMMSS.npz`.
`GET /api/tracking/record` returns
`{"state": "idle"|"recording"|"saving"|"done"|"error", "path", "frames",
"error", "skipped", "streams", ...}`. Starting while a clip is recording or
saving returns 409, and invalid bodies return 400. The UI's **Record 3s clip**
button polls this until the clip is saved. Clips replay with
`python -m tracking.cli --clip <path>`.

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
extrinsics `d2c_rot` and `d2c_trans` (row-major, `p_color = d2c_rot @ p_depth +
d2c_trans`). `--clip` loops those frames with a
synthetic clock. The built-in `sim` tracker generates a hand using the clip's
depth intrinsics for projection.
