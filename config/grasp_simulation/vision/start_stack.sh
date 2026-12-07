#!/usr/bin/env bash
set -euo pipefail

VISION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${FRANKA3_VISION_LOG_DIR:-$VISION_DIR/logs}"
GSAM_PYTHON="${FRANKA3_GSAM_PYTHON:-/home/fudan/Softwares/miniconda3/envs/zyc_gsam2/bin/python}"
VGGT_PYTHON="${FRANKA3_VGGT_PYTHON:-/home/fudan/Softwares/miniconda3/envs/zyc_ma/bin/python}"

start_server() {
  local name="$1"
  local python="$2"
  local script="$3"
  local pid_file="$LOG_DIR/$name.pid"
  local -a extra_env=()
  if [[ "$name" == detect_server ]]; then
    extra_env=(MA_DEPTH_SOURCE=vggt VGGT_SERVER=tcp://127.0.0.1:5563 DS_ZMQ_ADDR=tcp://*:5560)
  fi
  if [[ -f "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
    echo "$name already running (pid $(<"$pid_file"))"
    return
  fi
  nohup env PYTHONUNBUFFERED=1 "${extra_env[@]}" "$python" "$script" \
    >>"$LOG_DIR/$name.log" 2>&1 </dev/null &
  echo "$!" >"$pid_file"
  echo "Started $name (pid $!, log $LOG_DIR/$name.log)"
}

stop_server() {
  local name="$1"
  local pid_file="$LOG_DIR/$name.pid"
  if [[ -f "$pid_file" ]]; then
    kill "$(<"$pid_file")" 2>/dev/null || true
    rm -f "$pid_file"
  fi
}

mkdir -p "$LOG_DIR"
case "${1:-start}" in
  start)
    start_server vggt_server "$VGGT_PYTHON" "$VISION_DIR/vggt_server.py"
    sleep 2
    start_server detect_server "$GSAM_PYTHON" \
      "$VISION_DIR/detect_server.py"
    ;;
  stop)
    stop_server detect_server
    stop_server vggt_server
    ;;
  status)
    for name in vggt_server detect_server; do
      pid_file="$LOG_DIR/$name.pid"
      if [[ -f "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
        echo "$name running (pid $(<"$pid_file"))"
      else
        echo "$name stopped"
      fi
    done
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  *)
    echo "Usage: $0 [start|stop|status|restart]" >&2
    exit 2
    ;;
esac
