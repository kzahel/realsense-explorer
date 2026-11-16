#!/bin/zsh
# macOS only lets root claim the RealSense USB interfaces, so the server runs under sudo.
cd "${0:A:h}"
exec sudo .venv/bin/python app.py "$@"
