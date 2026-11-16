# RealSense explorer

A local web UI for Intel RealSense D400 depth cameras. It streams colourized
depth, colour and both infrared images, measures distance under the cursor,
shows depth statistics, IMU readings and a live 3D point cloud, and builds a
control for every option the SDK reports on each sensor, each depth
post-processing filter and the depth colourizer. It has been run on macOS
against a D435IF.

## Run

```sh
./setup.sh                        # once: .venv and pyrealsense2 (several minutes)
./run.sh                          # sudo; open http://127.0.0.1:8770
.venv/bin/python app.py --sim     # synthetic frames, no camera or root
```

`setup.sh` needs `uv`, CMake and the Xcode command-line tools. `--port` and
`--host` change the listener. Logs go to `/tmp/realsense-demo.log`. The page
reads `static/` from disk on each request, so UI edits need only a reload.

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

Not yet run end to end. PyPI's `pyrealsense2` has Linux wheels (2.59.2 for
Python 3.12 on aarch64), so no source build is needed:

```sh
python3 -m venv .venv && .venv/bin/pip install pyrealsense2 numpy pillow aiohttp
sudo .venv/bin/python app.py --host 0.0.0.0
```

The wheel reaches the camera through the kernel's `uvcvideo` driver. Ubuntu's
cloud-image kernels leave it out, so install `linux-modules-extra-$(uname -r)`
first or the SDK finds no device. Root or Intel's udev rules are needed for
access.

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
