import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config_dir = os.path.join(
        get_package_share_directory('grasp_simulation'), 'config')
    profile_path = os.path.join(config_dir, 'real_robot.yaml')
    if not os.path.isfile(profile_path):
        profile_path = os.path.join(config_dir, 'real_robot.example.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        gripper = yaml.safe_load(profile_file)['gripper']
    return LaunchDescription([
        DeclareLaunchArgument('enable_gripper', default_value='false'),
        Node(
            package='grasp_simulation',
            executable='real_hardware_adapter',
            parameters=[{
                'enable_motion': False,
                'enable_gripper_motion': ParameterValue(
                    LaunchConfiguration('enable_gripper'), value_type=bool),
                'gripper_command_endpoint': gripper['command_endpoint'],
                'gripper_state_endpoint': gripper['state_endpoint'],
                'max_gripper_width': gripper['maximum_width'],
                'max_gripper_effort': gripper['maximum_force'],
            }],
            output='screen',
        ),
    ])
