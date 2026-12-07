# Shared FR3 Grasp Package

This ROS 2 package contains the components shared by simulation and real-robot
profiles. Gazebo-only files live in the workspace's `sim/` directory, while
real hardware launch and adapter files live in `real/`.

Perception uses GroundingDINO/SAM2 for cup segmentation. The real profile uses
aligned RealSense metric depth, while `depth_source:=vggt` selects VGGT-Omega
depth for comparison. `vision_ros_bridge` calls the local ZMQ detection
service and publishes the cup mask and millimeter depth image.
`cup_pose_estimator` fits the tabletop plane and cup cylinder, transforms the
fitted cup center into `fr3_link0`, and publishes `/perception/cup_pose` in
meters. `grasp_pose_generator` derives the pregrasp, grasp, and lift poses.
`cup_grasp_executor` uses MoveIt planning and collision checking.

The real profile publishes RGB and `CameraInfo` from the user-installed
`pyrealsense2` binding directly, avoiding a dependency on the separately
packaged `realsense2_camera` ROS driver.

Build from the workspace root with `colcon build --base-paths config
--symlink-install`. The package CMake file installs launch and asset files
from the sibling `sim/` and `real/` directories.

The real hardware adapter supports the Robotiq command path, while its arm
trajectory action is intentionally rejected until a reviewed Factr controller
adapter is implemented and verified. Real hardware motion remains disabled.
