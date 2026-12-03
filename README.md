# FR3 Cup Grasp Workspace

This repository contains the single-arm FR3 tabletop grasp package in
`src/grasp_simulation`. Third-party ROS packages and machine-generated files
are kept outside the Git repository.

## Dependencies

- ROS 2 Jazzy for the current Gazebo simulation setup.
- A matching `franka_ros2_ws` build providing `franka_bringup`,
  `franka_description`, `franka_gazebo_bringup`, and
  `franka_fr3_moveit_config`. The workspace is maintained separately from this
  project.
- Gazebo Sim, ros2_control, MoveIt 2, PCL, TF2, `cv_bridge`, and
  `realsense2_camera`; ROS package dependencies are declared in
  `src/grasp_simulation/package.xml`.
- `yolo_ros` at the commit pinned in `fr3_grasp_ws.repos`. Import it with
  `vcstool`; do not commit its nested Git checkout into this repository.
- `uv` for the Python environment managed by `yolo_ros`. Its pinned Python
  dependencies are described by `src/yolo_ros/yolo_ros/pyproject.toml` and
  `uv.lock`; `colcon build` creates the local `.venv`.
- Python runtime libraries for the Robotiq adapter: PyYAML, PyZMQ, and
  protobuf. These are declared in the ROS package manifest.

The real-robot profile refers to ROS 2 Humble. Copy
`src/grasp_simulation/config/real_robot.example.yaml` to
`src/grasp_simulation/config/real_robot.yaml` and set local hardware values;
the latter file is ignored by Git. The current real-robot adapter does not yet
execute FR3 arm trajectories, so this workspace is not ready for automatic
real-robot cup grasping.

## Build

First build and source the separately maintained Franka workspace for the
same ROS distribution. Then, from this workspace, install `uv` and `vcstool`,
import the pinned YOLO package, install ROS dependencies, and build:

```bash
cd /path/to/fr3_grasp_ws
vcs import src < fr3_grasp_ws.repos
source /opt/ros/jazzy/setup.bash
source /path/to/franka_ros2_ws/install/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

To launch the simulation:

```bash
ros2 launch grasp_simulation simulation.launch.py
```

The ignored `.pt` model weights are downloaded by Ultralytics when absent, or
can be distributed separately with Git LFS. Real robot IPs, camera identifiers,
calibration changes, controller YAML, and Robotiq bridge settings belong in a
machine-local configuration, not in public commits.
