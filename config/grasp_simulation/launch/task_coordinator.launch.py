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
        DeclareLaunchArgument('pose_timeout_seconds', default_value='300.0'),
        DeclareLaunchArgument('joint_state_topic', default_value='/franka/joint_states'),
        DeclareLaunchArgument('return_joint_tolerance', default_value='0.02'),
        DeclareLaunchArgument('grasp_planner', default_value='grasps_rrtstar',
                              choices=['grasps_rrtstar', 'rrtconnect']),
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
        DeclareLaunchArgument('grasp_width', default_value='0.067'),
        DeclareLaunchArgument('gripper_open_width', default_value='0.085'),
        DeclareLaunchArgument('node_name', default_value='cup_grasp_executor'),
        DeclareLaunchArgument('object_name', default_value='cup'),
        DeclareLaunchArgument('collision_shape', default_value='cylinder'),
        DeclareLaunchArgument('object_length', default_value='0.0'),
        DeclareLaunchArgument('object_width', default_value='0.0'),
        DeclareLaunchArgument('collision_object_id', default_value='plastic_cup'),
        DeclareLaunchArgument('table_collision_id', default_value='work_table_top'),
        DeclareLaunchArgument('object_pose_topic', default_value='/perception/cup_pose'),
        DeclareLaunchArgument('pregrasp_topic', default_value='/grasp/pregrasp_pose'),
        DeclareLaunchArgument('grasp_topic', default_value='/grasp/grasp_pose'),
        DeclareLaunchArgument('lift_topic', default_value='/grasp/lift_pose'),
        DeclareLaunchArgument(
            'detection_status_topic', default_value='/perception/cup_detection_status'),
        Node(
            package='grasp_simulation',
            executable='cup_grasp_executor',
            name=LaunchConfiguration('node_name'),
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
                'auto_start': ParameterValue(
                    LaunchConfiguration('auto_start'), value_type=bool),
                'return_to_start': ParameterValue(
                    LaunchConfiguration('return_to_start'), value_type=bool),
                'pose_timeout_seconds': ParameterValue(
                    LaunchConfiguration('pose_timeout_seconds'), value_type=float),
                'manual_place_enabled': False,
                'joint_state_topic': LaunchConfiguration('joint_state_topic'),
                'return_joint_tolerance': ParameterValue(
                    LaunchConfiguration('return_joint_tolerance'), value_type=float),
                'grasp_planner': LaunchConfiguration('grasp_planner'),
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
                'object_name': LaunchConfiguration('object_name'),
                'collision_shape': LaunchConfiguration('collision_shape'),
                'object_length': ParameterValue(
                    LaunchConfiguration('object_length'), value_type=float),
                'object_width': ParameterValue(
                    LaunchConfiguration('object_width'), value_type=float),
                'collision_object_id': LaunchConfiguration('collision_object_id'),
                'table_collision_id': LaunchConfiguration('table_collision_id'),
                'grasp_width': ParameterValue(LaunchConfiguration('grasp_width'), value_type=float),
                'gripper_open_width': ParameterValue(
                    LaunchConfiguration('gripper_open_width'), value_type=float),
            }],
            remappings=[
                ('/perception/cup_pose', LaunchConfiguration('object_pose_topic')),
                ('/grasp/pregrasp_pose', LaunchConfiguration('pregrasp_topic')),
                ('/grasp/grasp_pose', LaunchConfiguration('grasp_topic')),
                ('/grasp/lift_pose', LaunchConfiguration('lift_topic')),
                ('/perception/cup_detection_status',
                 LaunchConfiguration('detection_status_topic')),
            ],
            output='screen',
        ),
    ])
