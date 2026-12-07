import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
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

    def validate_bridge(context):
        if LaunchConfiguration('enable_gripper').perform(context).lower() != 'true':
            return []
        for setting in ('python_executable', 'bridge_script', 'bridge_config'):
            value = gripper.get(setting, '').strip()
            if not value:
                raise RuntimeError(
                    f'gripper.{setting} must be configured in real_robot.yaml')
            if setting != 'python_executable' and not os.path.isfile(value):
                raise RuntimeError(f'Configured Robotiq {setting} does not exist: {value}')
        python_executable = gripper['python_executable']
        if os.path.isabs(python_executable) and (
                not os.path.isfile(python_executable) or
                not os.access(python_executable, os.X_OK)):
            raise RuntimeError(
                f'Configured Robotiq Python interpreter is missing or not executable: '
                f'{python_executable}')
        return []

    return LaunchDescription([
        DeclareLaunchArgument('enable_gripper', default_value='false'),
        DeclareLaunchArgument('enable_motion', default_value='false'),
        OpaqueFunction(function=validate_bridge),
        ExecuteProcess(
            cmd=[
                gripper.get('python_executable', ''),
                gripper.get('bridge_script', ''),
                gripper.get('bridge_config', ''),
            ],
            name='robotiq_serial_bridge',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_gripper')),
        ),
        Node(
            package='grasp_simulation',
            executable='real_hardware_adapter',
            parameters=[{
                'enable_motion': ParameterValue(
                    LaunchConfiguration('enable_motion'), value_type=bool),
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
