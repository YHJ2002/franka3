from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('return_to_start', default_value='false'),
        DeclareLaunchArgument('joint_state_topic', default_value='/franka/joint_states'),
        DeclareLaunchArgument('return_joint_tolerance', default_value='0.02'),
        DeclareLaunchArgument('end_effector_link', default_value='fr3_hand_tcp'),
        DeclareLaunchArgument('attachment_link', default_value='fr3_hand'),
        DeclareLaunchArgument(
            'touch_links', default_value='fr3_hand,fr3_leftfinger,fr3_rightfinger'),
        DeclareLaunchArgument('tcp_x', default_value='0.0'),
        DeclareLaunchArgument('tcp_y', default_value='0.0'),
        DeclareLaunchArgument('tcp_z', default_value='0.0'),
        DeclareLaunchArgument('tcp_qx', default_value='0.0'),
        DeclareLaunchArgument('tcp_qy', default_value='0.0'),
        DeclareLaunchArgument('tcp_qz', default_value='0.0'),
        DeclareLaunchArgument('tcp_qw', default_value='1.0'),
        DeclareLaunchArgument('cup_height', default_value='0.0566667'),
        DeclareLaunchArgument('cup_radius', default_value='0.0266667'),
        DeclareLaunchArgument('grasp_width', default_value='0.05324'),
        DeclareLaunchArgument('gripper_open_width', default_value='0.085'),
        Node(
            package='grasp_simulation',
            executable='cup_grasp_executor',
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
                'auto_start': ParameterValue(
                    LaunchConfiguration('auto_start'), value_type=bool),
                'return_to_start': ParameterValue(
                    LaunchConfiguration('return_to_start'), value_type=bool),
                'joint_state_topic': LaunchConfiguration('joint_state_topic'),
                'return_joint_tolerance': ParameterValue(
                    LaunchConfiguration('return_joint_tolerance'), value_type=float),
                'end_effector_link': LaunchConfiguration('end_effector_link'),
                'attachment_link': LaunchConfiguration('attachment_link'),
                'touch_links': LaunchConfiguration('touch_links'),
                'tcp_x': ParameterValue(LaunchConfiguration('tcp_x'), value_type=float),
                'tcp_y': ParameterValue(LaunchConfiguration('tcp_y'), value_type=float),
                'tcp_z': ParameterValue(LaunchConfiguration('tcp_z'), value_type=float),
                'tcp_qx': ParameterValue(LaunchConfiguration('tcp_qx'), value_type=float),
                'tcp_qy': ParameterValue(LaunchConfiguration('tcp_qy'), value_type=float),
                'tcp_qz': ParameterValue(LaunchConfiguration('tcp_qz'), value_type=float),
                'tcp_qw': ParameterValue(LaunchConfiguration('tcp_qw'), value_type=float),
                'cup_height': ParameterValue(LaunchConfiguration('cup_height'), value_type=float),
                'cup_radius': ParameterValue(LaunchConfiguration('cup_radius'), value_type=float),
                'grasp_width': ParameterValue(LaunchConfiguration('grasp_width'), value_type=float),
                'gripper_open_width': ParameterValue(
                    LaunchConfiguration('gripper_open_width'), value_type=float),
            }],
            output='screen',
        ),
    ])
