import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('grasp_simulation')
    config_dir = os.path.join(package_share, 'config')
    profile_path = os.path.join(config_dir, 'real_robot.yaml')
    if not os.path.isfile(profile_path):
        profile_path = os.path.join(config_dir, 'real_robot.example.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        profile = yaml.safe_load(profile_file)

    vision_dir = os.path.join(package_share, 'vision')
    robot = profile['robot']
    tcp = profile['workcell']['tcp_and_payload']
    cup = profile['workcell']['cup_geometry']
    gripper = profile['gripper']
    moveit = profile.get('moveit', {})
    gsam_python = os.environ.get(
        'FRANKA3_GSAM_PYTHON',
        '/home/fudan/Softwares/miniconda3/envs/zyc_gsam2/bin/python')

    detect_server = ExecuteProcess(
        cmd=[gsam_python, os.path.join(vision_dir, 'detect_server.py')],
        cwd=vision_dir,
        additional_env={
            'PYTHONUNBUFFERED': '1',
            'MA_DEPTH_SOURCE': 'realsense',
            'DS_ZMQ_ADDR': 'tcp://*:5560',
            'VGGT_SERVER': 'tcp://127.0.0.1:5563',
        },
        output='screen',
    )

    cup_pose_estimator = Node(
        package='grasp_simulation',
        executable='cup_pose_estimator',
        parameters=[{
            'use_sim_time': False,
            'cup_height': cup['height_m'],
            'cup_radius': cup['diameter_m'] / 2.0,
        }],
        remappings=[
            ('mask', '/perception/cup_mask'),
            ('depth_image', '/perception/depth_image'),
            ('camera_info', '/camera/color/camera_info'),
            ('cup_pose', '/perception/cup_pose'),
        ],
        output='screen',
    )

    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'move_group.launch.py')),
        launch_arguments={'robot_ip': robot['fci_address']}.items(),
    )

    hardware_adapter = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'real_hardware.launch.py')),
        launch_arguments={
            'enable_gripper': 'true',
            'enable_motion': 'true',
        }.items(),
    )

    grasp_executor = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'task_coordinator.launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'auto_start': 'false',
            'joint_state_topic': '/franka/joint_states',
            'pose_timeout_seconds': '300.0',
            'grasp_planner': 'grasps_rrtstar',
            'end_effector_link': moveit.get('end_effector_link', 'fr3_link8'),
            'attachment_link': moveit.get('attachment_link', 'fr3_link8'),
            'touch_links': moveit.get('touch_links', 'fr3_link8'),
            'tcp_x': str(tcp['translation_m'][0]),
            'tcp_y': str(tcp['translation_m'][1]),
            'tcp_z': str(tcp['translation_m'][2]),
            'tcp_qx': str(tcp['quaternion_xyzw'][0]),
            'tcp_qy': str(tcp['quaternion_xyzw'][1]),
            'tcp_qz': str(tcp['quaternion_xyzw'][2]),
            'tcp_qw': str(tcp['quaternion_xyzw'][3]),
            'cup_height': str(cup['height_m']),
            'cup_radius': str(cup['diameter_m'] / 2.0),
            'grasp_width': str(cup['grasp_width_m']),
            'gripper_open_width': str(gripper['maximum_width']),
        }.items(),
    )

    return LaunchDescription([
        LogInfo(msg=(
            'Reusing the running FR3 driver, camera, vision ROS bridge, and grasp-pose '
            'generator. Cup detection is requested from the UI and grasp starts on confirmation.')),
        detect_server,
        cup_pose_estimator,
        move_group,
        hardware_adapter,
        grasp_executor,
    ])
