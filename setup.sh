#!/usr/bin/env bash
# Creates .venv with the explorer's dependencies.
# On Linux, installs PyPI's prebuilt pyrealsense2 wheel.
# On macOS, builds pyrealsense2 from Intel's source (PyPI has no macOS wheels,
# and the community pyrealsense2-macosx wheel segfaults opening a D435IF as root).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

LIBREALSENSE_VERSION=2.59.2
OS=$(uname -s)
ARCH=$(uname -m)

if [[ $OS == Linux ]]; then
  # PyPI publishes Linux wheels for x86_64 (cp310-cp314) and aarch64 (cp39-cp312).
  if [[ -z ${PYTHON_VERSION:-} ]]; then
    if [[ $ARCH == aarch64 || $ARCH == arm64 ]]; then
      PYTHON_VERSION=3.12
    else
      PYTHON_VERSION=3.13
    fi
  fi
  if command -v uv >/dev/null 2>&1; then
    [[ -x .venv/bin/python ]] || uv venv -q -p "$PYTHON_VERSION" .venv
    uv pip install -q --python .venv/bin/python pyrealsense2 numpy pillow aiohttp opencv-python-headless mediapipe
  else
    [[ -x .venv/bin/python ]] || python3 -m venv .venv
    .venv/bin/pip install -q pyrealsense2 numpy pillow aiohttp opencv-python-headless mediapipe
  fi
  .venv/bin/python -c "import pyrealsense2 as rs; print('pyrealsense2', rs.__version__)"
  exit 0
fi

if [[ $OS != Darwin ]]; then
  echo "Unsupported OS: $OS" >&2
  exit 1
fi

PYTHON_VERSION=${PYTHON_VERSION:-3.13}
BUILD_DIR=${BUILD_DIR:-${TMPDIR:-/tmp}/realsense-explorer-build}

[[ -x .venv/bin/python ]] || uv venv -q -p "$PYTHON_VERSION" .venv
uv pip install -q --python .venv/bin/python numpy pillow aiohttp opencv-python-headless mediapipe

if .venv/bin/python -c "import pyrealsense2" 2>/dev/null; then
  echo "pyrealsense2 already installed"
  exit 0
fi

src="$BUILD_DIR/librealsense-$LIBREALSENSE_VERSION"
if [[ ! -d $src ]]; then
  mkdir -p "$BUILD_DIR"
  curl -fsSL "https://github.com/realsenseai/librealsense/archive/refs/tags/v$LIBREALSENSE_VERSION.tar.gz" | tar xz -C "$BUILD_DIR"
fi
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE="$PWD/.venv/bin/python" \
  -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_UNIT_TESTS=OFF \
  -DBUILD_TOOLS=OFF -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_OPENMP=OFF
cmake --build "$src/build" -j "$(sysctl -n hw.ncpu)" --target pyrealsense2

release="$src/build/Release"
pkg=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")/pyrealsense2
ext=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
short=${LIBREALSENSE_VERSION%.*}
rm -rf "$pkg" && mkdir -p "$pkg"
cp "$release/pyrealsense2.$LIBREALSENSE_VERSION$ext" "$pkg/pyrealsense2$ext"
cp "$release/librealsense2.$LIBREALSENSE_VERSION.dylib" "$pkg/"
ln -sf "librealsense2.$LIBREALSENSE_VERSION.dylib" "$pkg/librealsense2.$short.dylib"
install_name_tool -add_rpath @loader_path "$pkg/pyrealsense2$ext"
printf 'from .pyrealsense2 import *\n__version__ = "%s"\n' "$LIBREALSENSE_VERSION" > "$pkg/__init__.py"
.venv/bin/python -c "import pyrealsense2 as rs; print('pyrealsense2', rs.__version__)"
