#!/usr/bin/env bash
set -eo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
driver_setup="${FRANKA3_DRIVER_SETUP:-/home/fudan/Workspace/gjzhong/franka_ros2_ws/install/setup.bash}"
# Set to "rrtconnect" to use the legacy fixed-pose planner.
grasp_planner="${FRANKA3_GRASP_PLANNER:-grasps_rrtstar}"
crucible_vision_mode="${FRANKA3_CRUCIBLE_VISION_MODE:-dual}"
wrist_camera_enabled=false
if [[ "$crucible_vision_mode" == dual ]]; then
  wrist_camera_enabled=true
fi

case "$grasp_planner" in
  grasps_rrtstar|rrtconnect) ;;
  *)
    printf '无效的抓取规划模式：%s（可选 grasps_rrtstar 或 rrtconnect）\n' "$grasp_planner" >&2
    exit 2
    ;;
esac

case "$crucible_vision_mode" in
  single|dual) ;;
  *)
    printf '无效的坩埚视觉模式：%s（可选 single 或 dual）\n' "$crucible_vision_mode" >&2
    exit 2
    ;;
esac

for setup_file in /opt/ros/humble/setup.bash "$driver_setup" "$project_dir/install/local_setup.bash"; do
  if [[ ! -r "$setup_file" ]]; then
    printf '无法读取 ROS 环境：%s\n' "$setup_file" >&2
    exit 1
  fi
  source "$setup_file"
done

cd "$project_dir"

if pgrep -f '[r]os2 launch grasp_simulation real_robot.launch.py' >/dev/null; then
  printf '已有 franka3 机械臂启动流程在运行，请先在其终端按 Ctrl+C 退出。\n' >&2
  exit 1
fi

if pgrep -f '[r]os2_control_node' >/dev/null; then
  printf '检测到运行中的 ros2_control_node，为避免清理仍在控制机械臂的进程，停止本次启动。\n' >&2
  exit 1
fi

adapter_path="$project_dir/install/grasp_simulation/lib/grasp_simulation/real_hardware_adapter"
orphaned_groups="$(ps -eo ppid=,pgid=,args= | awk -v adapter="$adapter_path" \
  '$1 == 1 && index($0, adapter) { print $2 }' | sort -u)"

stop_process_group() {
  local process_group="$1"
  local signal="$2"
  local attempt

  kill -s "$signal" -- "-$process_group" 2>/dev/null || true
  for ((attempt = 0; attempt < 30; attempt++)); do
    if ! kill -0 -- "-$process_group" 2>/dev/null; then
      return
    fi
    sleep 0.2
  done
  kill -TERM -- "-$process_group" 2>/dev/null || true
  for ((attempt = 0; attempt < 10; attempt++)); do
    if ! kill -0 -- "-$process_group" 2>/dev/null; then
      return
    fi
    sleep 0.2
  done
  kill -KILL -- "-$process_group" 2>/dev/null || true
}

if [[ -n "$orphaned_groups" ]]; then
  while IFS= read -r process_group; do
    [[ "$process_group" =~ ^[0-9]+$ ]] || continue
    printf '清理上次启动遗留的 franka3 进程组 %s\n' "$process_group"
    stop_process_group "$process_group" INT
  done <<< "$orphaned_groups"
fi

set -m
ros2 launch grasp_simulation real_robot.launch.py \
  connect_robot:=true start_motion_controller:=true start_moveit:=true \
  enable_motion:=true enable_gripper:=true start_camera:=true \
  start_wrist_camera:="$wrist_camera_enabled" \
  depth_source:=realsense start_vggt:=true start_grasp_executor:=true auto_start:=false \
  grasp_planner:="$grasp_planner" \
  crucible_vision_mode:="$crucible_vision_mode" \
  start_ui:=true "$@" &
launch_pid=$!

handle_interrupt() {
  local exit_code="$1"
  trap - INT TERM
  stop_process_group "$launch_pid" INT
  wait "$launch_pid" 2>/dev/null || true
  exit "$exit_code"
}

trap 'handle_interrupt 130' INT
trap 'handle_interrupt 143' TERM

if wait "$launch_pid"; then
  launch_status=0
else
  launch_status=$?
fi

trap - INT TERM
stop_process_group "$launch_pid" INT
exit "$launch_status"
