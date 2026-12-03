# FR3 Tabletop Grasp

This workspace keeps the grasp pipeline separate from the robot backend:

- `cup_pose_estimator` performs YOLO/RGB-D perception and publishes only
  `/perception/cup_pose`.
- `grasp_pose_generator` converts that pose into `/grasp/pregrasp_pose`,
  `/grasp/grasp_pose`, and `/grasp/lift_pose` using configurable geometric
  offsets and orientation.
- `cup_grasp_executor` coordinates MoveIt planning and task stages. It uses
  backend-neutral ROS actions: `/robot/execute_trajectory`
  (`FollowJointTrajectory`) and `/robot/gripper_command` (`GripperCommand`).
- `sim_hardware_adapter` maps those actions to Gazebo ros2_control.
- `real_hardware_adapter` implements the reference Robotiq 2F-85 ZMQ/protobuf
  protocol on ports 5557/5558. It maps generic width commands to the bridge's
  Move/Grasp messages and reports bridge state. Arm trajectory execution remains
  disabled because the factr controller implementation is external to the
  reference repository.

`simulation.launch.py` composes Gazebo, MoveIt, perception, grasp-pose
generation, the simulation hardware adapter, and task coordination. The cup is
spawned at a randomized tabletop position each launch. `sim.launch.py` remains
as a compatibility alias. Component launches can also be started separately:
`perception.launch.py`, `grasp_pose.launch.py`, `task_coordinator.launch.py`,
and `sim_hardware.launch.py`.

`real_robot.launch.py` reads the ignored local `config/real_robot.yaml` when
present, otherwise it loads `config/real_robot.example.yaml`. Copy the example
and enter the actual FCI address, camera serial, hand-eye calibration, and
controller path before connecting hardware. It starts RGB-D perception by
default, but does not connect to the robot or start motion. The RealSense
driver's TF is disabled to avoid conflicting with the calibrated transform.

The reference robot startup uses `franka_bringup` with `load_gripper:=false`,
an external `factr_tuned.yaml`, and `factr_joint_smooth_controller`. To connect
the state/driver stack, run the launch in a ROS Humble environment with the
Franka workspace sourced:

```bash
ros2 launch grasp_simulation real_robot.launch.py connect_robot:=true
```

The controller YAML path must be set to the local file on the robot computer.
`start_motion_controller:=true` explicitly spawns
`factr_joint_smooth_controller`. The reference GitHub repo
does not include that YAML/controller source or the `franka_ros_motion` module
that provides `move_to_pose_ik` and `move_joints_abortable`. Therefore arm
trajectory execution and automatic cup grasping remain explicitly disabled.

The Robotiq bridge executable and `gripper_local.yml` live outside the
published repository and must be running before gripper commands. Start the
bridge in the robot computer's configured control environment:

```bash
cd /path/to/franka_control
/path/to/control-python robotiq_gripper_bridge_serial.py /path/to/gripper_local.yml
```

Then start only the Robotiq ROS adapter (no arm motion):

```bash
ros2 launch grasp_simulation real_robot.launch.py \
  start_camera:=false start_gripper_adapter:=true enable_gripper:=true
```

An operator can test opening and closing explicitly:

```bash
ros2 action send_goal -f /robot/gripper_command \
  control_msgs/action/GripperCommand \
  "{command: {position: 0.085, max_effort: 30.0}}"
ros2 action send_goal -f /robot/gripper_command \
  control_msgs/action/GripperCommand \
  "{command: {position: 0.053, max_effort: 30.0}}"
```

The second command uses the bridge's grasp operation and may physically close
the gripper; keep the fingers clear and the robot stationary. The reference
hand-eye report gives median residuals of 3.10 mm and 0.87 degrees. Table/cup
collision dimensions and tool/TCP payload are not in that repository and must
be configured before arm motion is enabled.

This is only a gripper test. `enable_motion:=true` and `auto_start:=true` remain
rejected because this checkout lacks the factr arm command implementation and
the real table/cup collision model. The reference project's motion code imports
`franka_ros_motion` from its untracked external `franka_control` directory, so
its MoveIt-to-factr contract cannot be reproduced from the public repository
alone.

Install `uv` before building so `yolo_ros` creates its isolated Python
environment and installs the pinned dependencies. Build from this workspace
after building `franka_ros2_ws`:

```bash
cd /path/to/fr3_grasp_ws
source /opt/ros/jazzy/setup.bash
source /path/to/franka_ros2_ws/install/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch grasp_simulation simulation.launch.py
```

Gazebo publishes `/scene_camera/image`, `/scene_camera/depth_image`, and
`/scene_camera/camera_info`. YOLO detections use `/yolo/detections`. Cup and
grasp poses are `geometry_msgs/msg/PoseStamped` in `fr3_link0`. The simulation
task starts automatically; the real-robot scaffold defaults to waiting.

The simulator exposes both finger joints independently because Gazebo Sim
does not enforce the URDF mimic relation. The cup's high-friction cylindrical
collision model allows the Gazebo physics engine to simulate finger contact;
there is no cup `set_pose` attachment during grasping. MoveIt attaches a
collision object only in its planning scene so it can plan the lift.
