# FR3 Cup Grasp Workspace

The workspace is organized into three top-level areas. `sim/` contains Gazebo
assets and simulation-only launch files, `real/` contains real-robot launch
files and hardware adapters, and `config/grasp_simulation/` contains the shared
ROS package, grasp pipeline, perception services, and common configuration.
The existing Franka driver, Factr controller workspace, and operator control
utilities remain external dependencies in their current directories.

## Perception

The perception chain uses GroundingDINO and SAM2 to detect and segment a cup.
For real camera localization it uses the D435i's aligned metric depth, matching
the reference project's RealSense-based fixed-camera workflow. VGGT-Omega
remains available with `depth_source:=vggt` for comparison. The PCL estimator
fits the tabletop plane and cup cylinder and publishes the cup center as a
`PoseStamped` in `fr3_link0` with positions in meters.

Model source and weights are kept under
`config/grasp_simulation/vision/`. The current machine's tested inference
environments are selected by `FRANKA3_GSAM_PYTHON` and `FRANKA3_VGGT_PYTHON`,
which default to the existing `zyc_gsam2` and `zyc_ma` Conda environments.
VGGT requires CUDA and about 4.5 GB of GPU memory.
The local checkpoint files are ignored by Git because of their size, but are
present in this workspace.

The local fixed-camera hand-eye calibration and VGGT scale are included under
`config/grasp_simulation/vision/handeye/` and `vision/vggt_scale.json`. The
machine-local `config/grasp_simulation/config/real_robot.yaml` supplies the
FCI address and calibrated camera transform and is ignored by Git.
The same local profile records the measured flange-to-TCP transform from the
Franka robot-state message. Real MoveIt targets are converted from that TCP to
the flange frame because the stock Franka model has no Robotiq geometry. The
FR3 description source used by the MoveIt launch is vendored under
`real/vendor/franka_description/` so this launch does not depend on another
workspace's source checkout.

## Build

Use ROS 2 Humble. Source the existing Humble Franka workspace that provides
the FR3 descriptions and bringup packages, then build this workspace from its
root. The package is discovered in `config/`, so a `src/` directory is not
needed.

```bash
cd /home/fudan/Workspace/yhj/franka3
source /opt/ros/humble/setup.bash
source /path/to/humble_franka_workspace/install/setup.bash
rosdep install --from-paths config --ignore-src -r -y
colcon build --base-paths config --symlink-install
source install/setup.bash
```

The model environments need PyTorch with CUDA, OpenCV, ZMQ, Grounded-SAM-2
dependencies, and the VGGT-Omega dependencies. ROS Python needs `pyzmq`,
`opencv-python`, and access to the user's installed `pyrealsense2` binding in
addition to the dependencies declared in the package. The RealSense ROS wrapper
package is not required.

For headless inspection, `debug_save_every_n:=30` saves one annotated image,
depth image, and result record every 30 camera frames. The default `0` saves
no per-frame outputs.

To compare the VGGT-derived coordinates against the sensor-depth default, stop
the launch and restart it with `depth_source:=vggt`. The reference notes that
VGGT and RealSense depths can differ materially, so sensor-depth coordinates
are the default for metric localization.

## Simulation

```bash
ros2 launch grasp_simulation simulation.launch.py
```

Use `auto_start:=false` to inspect perception and planning without starting the
simulated grasp sequence.

## Real Robot

For the complete FR3 workbench on this machine, run from the workspace root:

```bash
bash start.sh
```

This opens the workbench at `http://127.0.0.1:8090` on a desktop session. It
starts the FR3 driver and trajectory controller, MoveIt, both configured
RealSense cameras, GroundingDINO/SAM2, VGGT, and the Robotiq bridge. The **抓取杯子**
page waits for the operator to press **识别杯子**. The bridge then processes one
new fixed-camera frame. After the cup pose is ready, **抓取杯子** starts the
existing cup pipeline after confirmation. Press Ctrl+C in the original
terminal to shut down the stack. If the wrist camera is disconnected, pass
`start_wrist_camera:=false`. Set `FRANKA3_DRIVER_SETUP` to use a different
Humble driver environment.

The local real profile records the current cup height as 94.70 mm, mouth
diameter as 76.50 mm, target gripper width as 73 mm, and pregrasp offset above
the rim as 100 mm. The cup page fills in the detected cup center and these
defaults after recognition. Its XYZ, XYZW orientation, pregrasp and lift offsets,
and gripper width fields are sent to the existing cup executor when **抓取杯子**
is pressed. The cup collision model uses a cylinder based on the configured
height and mouth diameter.

After changing installed files, build with
`colcon build --base-paths config/grasp_simulation real/vendor/franka_description --packages-up-to grasp_simulation --symlink-install`
from the sourced Humble environment.

The real-robot launch uses the installed `pyrealsense2` binding directly to
publish color and camera calibration messages, so it does not depend on the
`realsense2_camera` ROS package. The real-robot launch defaults to
camera/perception only. Robot connection and gripper control remain opt-in.
Setting `enable_gripper:=true` starts this workspace's ROS gripper adapter and
the configured Robotiq serial bridge together. The local
`config/grasp_simulation/config/real_robot.yaml` supplies the Python executable,
bridge script, and bridge YAML paths. No Conda activation is needed because the
launch invokes the configured interpreter directly. Arm trajectories are
forwarded to Franka's official `fr3_arm_controller` action.

```bash
ros2 launch grasp_simulation real_robot.launch.py
```

To run only the gripper adapter and bridge without connecting the arm:

```bash
ros2 launch grasp_simulation real_hardware.launch.py enable_gripper:=true
```

In another sourced ROS 2 terminal, command the Robotiq gripper through this
workspace's action:

```bash
ros2 action send_goal /robot/gripper_command control_msgs/action/GripperCommand \
  "{command: {position: 0.085, max_effort: 0.0}}"
ros2 action send_goal /robot/gripper_command control_msgs/action/GripperCommand \
  "{command: {position: 0.0, max_effort: 30.0}}"
```

The real arm path starts a MoveIt planning node separately from the Franka
driver, avoiding a second `ros2_control` instance. The Franka driver must be
the only active driver connected to the arm. After confirming the camera target,
tabletop, TCP, and Robotiq clearance, the full launch can start the grasp
executor with:

```bash
ros2 launch grasp_simulation real_robot.launch.py \
  connect_robot:=true \
  start_motion_controller:=true \
  motion_controller:=fr3_arm_controller \
  start_moveit:=true \
  enable_motion:=true \
  enable_gripper:=true \
  start_grasp_executor:=true \
  auto_start:=true
```

`auto_start:=true` begins execution as soon as fresh cup, pregrasp, grasp, and
lift poses arrive. The current MoveIt model contains the FR3 arm and flange
target but no Robotiq collision geometry. Inspect planned paths and verify
physical clearance before enabling this execution path.
