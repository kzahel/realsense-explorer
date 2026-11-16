#!/bin/zsh
# Creates .venv with the explorer's dependencies and pyrealsense2 built from
# Intel's source. The community pyrealsense2-macosx wheel segfaults opening a
# D435IF as root, and PyPI's pyrealsense2 has no macOS wheels.
set -euo pipefail
cd "${0:A:h}"

LIBREALSENSE_VERSION=2.59.2
PYTHON_VERSION=3.13
BUILD_DIR=${BUILD_DIR:-${TMPDIR:-/tmp}/realsense-explorer-build}

uv venv -q -p "$PYTHON_VERSION" .venv
uv pip install -q --python .venv/bin/python numpy pillow aiohttp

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
