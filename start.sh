#!/usr/bin/env bash
set -e

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
driver_setup="${FRANKA3_DRIVER_SETUP:-/home/fudan/Workspace/gjzhong/franka_ros2_ws/install/setup.bash}"

for setup_file in /opt/ros/humble/setup.bash "$driver_setup" "$project_dir/install/local_setup.bash"; do
  if [[ ! -r "$setup_file" ]]; then
    printf '无法读取 ROS 环境：%s\n' "$setup_file" >&2
    exit 1
  fi
  source "$setup_file"
done

cd "$project_dir"
exec ros2 launch grasp_simulation real_robot.launch.py \
  connect_robot:=true start_motion_controller:=true start_moveit:=true \
  enable_motion:=true enable_gripper:=true start_camera:=true start_wrist_camera:=true \
  depth_source:=realsense start_vggt:=true start_grasp_executor:=true auto_start:=false \
  start_ui:=true "$@"
