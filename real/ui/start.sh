#!/usr/bin/env bash
set -e

ui_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
exec /usr/bin/python3 -B "$ui_dir/server.py" "$@"
