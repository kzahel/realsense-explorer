#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ $(uname -s) == Darwin ]]; then
  # macOS only lets root claim the RealSense USB interfaces, so the server runs under sudo.
  exec sudo .venv/bin/python app.py "$@"
else
  exec .venv/bin/python app.py "$@"
fi
