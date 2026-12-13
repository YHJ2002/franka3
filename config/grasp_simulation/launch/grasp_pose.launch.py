from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('grasp_variant', default_value='real', choices=['real', 'sim']),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('pregrasp_distance', default_value='0.12'),
        DeclareLaunchArgument('lift_height', default_value='0.10'),
        DeclareLaunchArgument('cup_height', default_value='0.0566667'),
        DeclareLaunchArgument('grasp_height_offset', default_value='0.0'),
        DeclareLaunchArgument('node_name', default_value='grasp_pose_generator'),
        DeclareLaunchArgument('cup_pose_topic', default_value='/perception/cup_pose'),
        DeclareLaunchArgument('pregrasp_topic', default_value='/grasp/pregrasp_pose'),
        DeclareLaunchArgument('grasp_topic', default_value='/grasp/grasp_pose'),
        DeclareLaunchArgument('lift_topic', default_value='/grasp/lift_pose'),
        Node(
            package='grasp_simulation',
            executable=PythonExpression([
                "'sim_grasp_pose_generator' if '", LaunchConfiguration('grasp_variant'),
                "' == 'sim' else 'grasp_pose_generator'",
            ]),
            name=LaunchConfiguration('node_name'),
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
                'cup_pose_topic': LaunchConfiguration('cup_pose_topic'),
                'pregrasp_topic': LaunchConfiguration('pregrasp_topic'),
                'grasp_topic': LaunchConfiguration('grasp_topic'),
                'lift_topic': LaunchConfiguration('lift_topic'),
                'pregrasp_distance': ParameterValue(
                    LaunchConfiguration('pregrasp_distance'), value_type=float),
                'lift_height': ParameterValue(
                    LaunchConfiguration('lift_height'), value_type=float),
                'cup_height': ParameterValue(
                    LaunchConfiguration('cup_height'), value_type=float),
                'grasp_height_offset': ParameterValue(
                    LaunchConfiguration('grasp_height_offset'), value_type=float),
            }],
            output='screen',
        ),
    ])
