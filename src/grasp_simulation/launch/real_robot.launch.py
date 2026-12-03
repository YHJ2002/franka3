import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('grasp_simulation')
    franka_share = get_package_share_directory('franka_bringup')
    realsense_share = get_package_share_directory('realsense2_camera')
    config_dir = os.path.join(package_share, 'config')
    profile_path = os.path.join(config_dir, 'real_robot.yaml')
    if not os.path.isfile(profile_path):
        profile_path = os.path.join(config_dir, 'real_robot.example.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        profile = yaml.safe_load(profile_file)

    robot = profile['robot']
    camera = profile['camera']
    expected_distro = profile['expected_ros_distro']

    franka_driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(franka_share, 'launch', 'franka.launch.py')),
        launch_arguments={
            'robot_type': robot['type'],
            'robot_ip': LaunchConfiguration('robot_ip'),
            'load_gripper': 'false',
            'use_fake_hardware': 'false',
            'controllers_yaml': LaunchConfiguration('controllers_yaml'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('connect_robot')),
    )
    real_gripper_adapter = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'real_hardware.launch.py')),
        launch_arguments={
            'enable_gripper': LaunchConfiguration('enable_gripper'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_gripper_adapter')),
    )

    spawn_motion_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            LaunchConfiguration('motion_controller'),
            '--controller-manager-timeout', '60',
        ],
        condition=IfCondition(LaunchConfiguration('start_motion_controller')),
        output='screen',
    )

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(realsense_share, 'launch', 'rs_launch.py')),
        launch_arguments={
            'camera_namespace': LaunchConfiguration('camera_namespace'),
            'camera_name': LaunchConfiguration('camera_name'),
            'serial_no': LaunchConfiguration('camera_serial'),
            'enable_color': 'true',
            'enable_depth': 'true',
            'rgb_camera.color_profile': LaunchConfiguration('color_profile'),
            'depth_module.depth_profile': LaunchConfiguration('depth_profile'),
            'align_depth.enable': 'true',
            'enable_sync': 'true',
            'publish_tf': 'false',
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_camera')),
    )

    camera_transform = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=[
            '--x', LaunchConfiguration('camera_x'),
            '--y', LaunchConfiguration('camera_y'),
            '--z', LaunchConfiguration('camera_z'),
            '--qx', LaunchConfiguration('camera_qx'),
            '--qy', LaunchConfiguration('camera_qy'),
            '--qz', LaunchConfiguration('camera_qz'),
            '--qw', LaunchConfiguration('camera_qw'),
            '--frame-id', 'fr3_link0',
            '--child-frame-id', LaunchConfiguration('camera_frame'),
        ],
        condition=IfCondition(LaunchConfiguration('publish_camera_tf')),
        output='screen',
    )

    def validate_configuration(context):
        connect = LaunchConfiguration('connect_robot').perform(context).lower() == 'true'
        start_controller = (
            LaunchConfiguration('start_motion_controller').perform(context).lower() == 'true')
        enable_motion = LaunchConfiguration('enable_motion').perform(context).lower() == 'true'
        auto_start = LaunchConfiguration('auto_start').perform(context).lower() == 'true'
        enable_gripper = LaunchConfiguration('enable_gripper').perform(context).lower() == 'true'
        start_gripper_adapter = (
            LaunchConfiguration('start_gripper_adapter').perform(context).lower() == 'true')
        publish_tf = LaunchConfiguration('publish_camera_tf').perform(context).lower() == 'true'
        robot_ip = LaunchConfiguration('robot_ip').perform(context).strip()
        controller_yaml = LaunchConfiguration('controllers_yaml').perform(context).strip()

        if enable_motion or auto_start:
            raise RuntimeError(
                'Automatic cup grasp is not configured: the factr arm trajectory adapter and '
                'real workcell collision model are not available')
        if enable_gripper and not start_gripper_adapter:
            raise RuntimeError('enable_gripper requires start_gripper_adapter:=true')
        if start_gripper_adapter and not enable_gripper:
            raise RuntimeError('start_gripper_adapter requires enable_gripper:=true')
        if start_controller and not connect:
            raise RuntimeError('start_motion_controller requires connect_robot:=true')
        if start_controller and not os.path.isfile(controller_yaml):
            raise RuntimeError(
                f'Controller YAML required by the referenced factr controller is missing: '
                f'{controller_yaml!r}')
        if connect and not robot_ip:
            raise RuntimeError('robot_ip is required when connect_robot:=true')
        if connect and os.environ.get('ROS_DISTRO') != expected_distro:
            raise RuntimeError(
                f"The referenced robot stack uses ROS {expected_distro}; "
                f"current ROS_DISTRO is {os.environ.get('ROS_DISTRO', 'unset')}")
        if connect and (not controller_yaml or not os.path.isfile(controller_yaml)):
            raise RuntimeError(
                'The robot repository references factr_tuned.yaml outside the GitHub repo; '
                f'controller config not found: {controller_yaml!r}')
        if publish_tf:
            frame = LaunchConfiguration('camera_frame').perform(context).strip()
            values = [float(LaunchConfiguration(name).perform(context)) for name in (
                'camera_x', 'camera_y', 'camera_z', 'camera_qx',
                'camera_qy', 'camera_qz', 'camera_qw')]
            if not frame or not all(math.isfinite(value) for value in values):
                raise RuntimeError('Camera TF frame and extrinsics must be valid')
            q_norm = math.sqrt(sum(value * value for value in values[3:]))
            if abs(q_norm - 1.0) > 0.01:
                raise RuntimeError('Camera TF quaternion must be normalized')
        return []

    return LaunchDescription([
        DeclareLaunchArgument('connect_robot', default_value='false'),
        DeclareLaunchArgument('robot_ip', default_value=robot['fci_address']),
        DeclareLaunchArgument('controllers_yaml', default_value=robot['controllers_yaml']),
        DeclareLaunchArgument('start_motion_controller', default_value='false'),
        DeclareLaunchArgument('motion_controller', default_value=robot['motion_controller']),
        DeclareLaunchArgument('enable_motion', default_value='false'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('enable_gripper', default_value='false'),
        DeclareLaunchArgument('start_gripper_adapter', default_value='false'),
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('camera_serial', default_value=camera['serial']),
        DeclareLaunchArgument('camera_namespace', default_value=camera['namespace']),
        DeclareLaunchArgument('camera_name', default_value=camera['name']),
        DeclareLaunchArgument(
            'color_profile',
            default_value=f"{camera['width']}x{camera['height']}x{camera['fps']}"),
        DeclareLaunchArgument(
            'depth_profile',
            default_value=f"{camera['width']}x{camera['height']}x{camera['fps']}"),
        DeclareLaunchArgument('image_topic', default_value=camera['image_topic']),
        DeclareLaunchArgument('depth_topic', default_value=camera['aligned_depth_topic']),
        DeclareLaunchArgument('camera_info_topic', default_value=camera['camera_info_topic']),
        DeclareLaunchArgument(
            'publish_camera_tf',
            default_value=str(camera.get('publish_camera_tf', True)).lower()),
        DeclareLaunchArgument('camera_frame', default_value=camera['optical_frame']),
        DeclareLaunchArgument('camera_x', default_value=str(camera['T_cam2base'][0][3])),
        DeclareLaunchArgument('camera_y', default_value=str(camera['T_cam2base'][1][3])),
        DeclareLaunchArgument('camera_z', default_value=str(camera['T_cam2base'][2][3])),
        DeclareLaunchArgument('camera_qx', default_value=str(camera['optical_quaternion'][0])),
        DeclareLaunchArgument('camera_qy', default_value=str(camera['optical_quaternion'][1])),
        DeclareLaunchArgument('camera_qz', default_value=str(camera['optical_quaternion'][2])),
        DeclareLaunchArgument('camera_qw', default_value=str(camera['optical_quaternion'][3])),
        OpaqueFunction(function=validate_configuration),
        LogInfo(msg=(
            f"Loaded FR3 profile for {camera['type']} and {robot['type']}. "
            'Grasp motion remains disabled until the custom arm and gripper '
            'interfaces are connected.')),
        realsense,
        camera_transform,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(package_share, 'launch', 'perception.launch.py')),
            launch_arguments={
                'use_sim_time': 'false',
                'image_topic': LaunchConfiguration('image_topic'),
                'depth_topic': LaunchConfiguration('depth_topic'),
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'device': 'cpu',
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(package_share, 'launch', 'grasp_pose.launch.py')),
            launch_arguments={'use_sim_time': 'false'}.items(),
        ),
        franka_driver,
        spawn_motion_controller,
        real_gripper_adapter,
    ])
