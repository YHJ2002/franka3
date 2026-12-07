#!/bin/bash
# VGGT-Omega 深度服务启动器（Franka/fudan）—— 与 start_stack.sh 同款 watchdog
# 用法: start_vggt.sh [start|stop|status|restart]
set -u
VISION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${FRANKA3_VISION_LOG_DIR:-$VISION_DIR/logs}"
VGGT_PY="${FRANKA3_VGGT_PYTHON:-/home/fudan/Softwares/miniconda3/envs/zyc_ma/bin/python}"
mkdir -p "$LOGS"

start_one(){
  local name=$1 log=$2; shift 2
  if pgrep -f "$name.py" > /dev/null; then
    echo "[skip] $name 已在运行 (pid $(pgrep -f "$name.py" | head -1))"
    return
  fi
  nohup bash -c "while true; do
    \$* >> '$log' 2>&1
    echo \"[\$(date '+%F %T')] $name 退出，3s 后重启\" >> '$log'
    sleep 3
  done" _ "$@" > /dev/null 2>&1 &
  local wpid=$!
  echo "$wpid" > "$LOGS/$name.watchdog.pid"
  echo "[ok] $name 已启动 (watchdog pid $wpid, 日志 $log)"
}

stop_one(){
  local name=$1
  [ -f "$LOGS/$name.watchdog.pid" ] && kill "$(cat "$LOGS/$name.watchdog.pid")" 2>/dev/null && rm -f "$LOGS/$name.watchdog.pid"
  pkill -f "$name.py" 2>/dev/null
  echo "[ok] $name 已停止"
}

case "${1:-start}" in
start) start_one vggt_server "$LOGS/vggt_server.log" "$VGGT_PY $VISION_DIR/vggt_server.py" ;;
stop)  stop_one vggt_server ;;
status)
  if pgrep -f "vggt_server.py" > /dev/null; then
    echo "vggt_server: 运行中 (pid $(pgrep -f vggt_server.py | head -1))"
  else
    echo "vggt_server: 未运行"
  fi
  ss -tln 2>/dev/null | grep ':5563 ' || echo "(5563 无监听)" ;;
restart) "$0" stop; sleep 1; "$0" start ;;
*) echo "用法: $0 [start|stop|status|restart]" ;;
esac
