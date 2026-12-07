import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _load_yaml(config_dir, filename):
    path = os.path.join(config_dir, filename)
    with open(path, encoding='utf-8') as config_file:
        return yaml.safe_load(config_file)


def generate_launch_description():
    description_share = get_package_share_directory('franka_description')
    package_config_dir = os.path.join(
        get_package_share_directory('franka_fr3_moveit_config'), 'config')
    profile_path = os.path.join(
        get_package_share_directory('grasp_simulation'), 'config', 'real_robot.yaml')
    if not os.path.isfile(profile_path):
        profile_path = os.path.join(
            get_package_share_directory('grasp_simulation'),
            'config', 'real_robot.example.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        profile = yaml.safe_load(profile_file)
    moveit_profile = profile.get('moveit', {})
    moveit_config_dir = moveit_profile.get('config_dir') or package_config_dir
    description_dir = moveit_profile.get('description_source_dir') or description_share

    robot_description = {
        'robot_description': ParameterValue(
            Command([
                FindExecutable(name='xacro'), ' ',
                os.path.join(description_dir, 'robots', 'fr3', 'fr3.urdf.xacro'),
                ' hand:=false ee_id:=none',
            ]),
            value_type=str,
        )
    }
    semantic_description = {
        'robot_description_semantic': ParameterValue(
            Command([
                FindExecutable(name='xacro'), ' ',
                os.path.join(description_dir, 'robots', 'fr3', 'fr3.srdf.xacro'),
                ' hand:=false ee_id:=none',
            ]),
            value_type=str,
        )
    }
    kinematics = {
        'robot_description_kinematics': _load_yaml(
            moveit_config_dir, 'kinematics.yaml')
    }
    joint_limits = {
        'robot_description_planning': _load_yaml(
            moveit_config_dir, 'fr3_joint_limits.yaml')
    }
    planning_pipeline = {
        'move_group': {
            'planning_plugin': 'ompl_interface/OMPLPlanner',
            'request_adapters': (
                'default_planner_request_adapters/AddTimeOptimalParameterization '
                'default_planner_request_adapters/ResolveConstraintFrames '
                'default_planner_request_adapters/FixWorkspaceBounds '
                'default_planner_request_adapters/FixStartStateBounds '
                'default_planner_request_adapters/FixStartStateCollision '
                'default_planner_request_adapters/FixStartStatePathConstraints'),
            'start_state_max_bounds_error': 0.1,
        }
    }
    planning_pipeline['move_group'].update(
        _load_yaml(moveit_config_dir, 'ompl_planning.yaml'))
    moveit_controllers = {
        'moveit_simple_controller_manager': _load_yaml(
            moveit_config_dir, 'fr3_controllers.yaml'),
        'moveit_controller_manager': (
            'moveit_simple_controller_manager/MoveItSimpleControllerManager'),
    }
    trajectory_execution = {
        'moveit_manage_controllers': False,
        'trajectory_execution.allowed_execution_duration_scaling': 1.2,
        'trajectory_execution.allowed_goal_duration_margin': 0.5,
        'trajectory_execution.allowed_start_tolerance': 0.01,
    }
    scene_monitor = {
        'publish_planning_scene': True,
        'publish_geometry_updates': True,
        'publish_state_updates': True,
        'publish_transforms_updates': True,
    }

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        namespace=LaunchConfiguration('namespace'),
        output='screen',
        parameters=[
            robot_description,
            semantic_description,
            kinematics,
            joint_limits,
            planning_pipeline,
            trajectory_execution,
            moveit_controllers,
            scene_monitor,
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='172.16.0.2'),
        DeclareLaunchArgument('namespace', default_value=''),
        move_group,
    ])
