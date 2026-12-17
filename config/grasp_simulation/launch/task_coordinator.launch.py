import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_share = get_package_share_directory('grasp_simulation')
    clearance_diagnostics_dir = os.path.normpath(os.path.join(
        package_share, '..', '..', 'logs', 'grasp_clearance_diagnostics'))
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('return_to_start', default_value='false'),
        DeclareLaunchArgument('return_joint_positions_json', default_value=''),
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
        DeclareLaunchArgument('gripper_mount_yaw_compensation_deg', default_value='0.0'),
        DeclareLaunchArgument('cup_height', default_value='0.0566667'),
        DeclareLaunchArgument('cup_radius', default_value='0.0266667'),
        DeclareLaunchArgument('grasp_width', default_value='0.067'),
        DeclareLaunchArgument('gripper_open_width', default_value='0.085'),
        DeclareLaunchArgument('gripper_max_effort', default_value='20.0'),
        DeclareLaunchArgument('node_name', default_value='cup_grasp_executor'),
        DeclareLaunchArgument('object_name', default_value='cup'),
        DeclareLaunchArgument('collision_shape', default_value='cylinder'),
        DeclareLaunchArgument('object_length', default_value='0.0'),
        DeclareLaunchArgument('object_width', default_value='0.0'),
        DeclareLaunchArgument('collision_object_id', default_value='plastic_cup'),
        DeclareLaunchArgument('table_collision_id', default_value='work_table_top'),
        DeclareLaunchArgument('require_object_contact_feedback', default_value='false'),
        DeclareLaunchArgument('gripper_close_mode', default_value='position'),
        DeclareLaunchArgument(
            'opening_axis_absolute_angles_deg',
            default_value='0,22.5,45,67.5,90,112.5,135'),
        DeclareLaunchArgument('scene_obstacles_json', default_value='[]'),
        DeclareLaunchArgument(
            'clearance_diagnostics_dir', default_value=clearance_diagnostics_dir),
        DeclareLaunchArgument('full_cartesian_grasp_evaluation', default_value='false'),
        DeclareLaunchArgument('attach_object_for_planning', default_value='true'),
        DeclareLaunchArgument('gripper_collision_boxes_json', default_value='[]'),
        DeclareLaunchArgument('minimum_grasp_clearance_m', default_value='0.005'),
        DeclareLaunchArgument('scene_obstacle_margin_m', default_value='0.0'),
        DeclareLaunchArgument('cartesian_path_max_step_m', default_value='0.005'),
        DeclareLaunchArgument('cartesian_revolute_jump_threshold_rad', default_value='0.5'),
        DeclareLaunchArgument('pregrasp_joint_tolerance_rad', default_value='0.02'),
        DeclareLaunchArgument('validated_path_start_tolerance_rad', default_value='0.02'),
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
                'return_joint_positions_json': ParameterValue(
                    LaunchConfiguration('return_joint_positions_json'), value_type=str),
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
                'gripper_mount_yaw_compensation_deg': ParameterValue(
                    LaunchConfiguration('gripper_mount_yaw_compensation_deg'), value_type=float),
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
                'require_object_contact_feedback': ParameterValue(
                    LaunchConfiguration('require_object_contact_feedback'), value_type=bool),
                'gripper_close_mode': LaunchConfiguration('gripper_close_mode'),
                'opening_axis_absolute_angles_deg': LaunchConfiguration(
                    'opening_axis_absolute_angles_deg'),
                'scene_obstacles_json': ParameterValue(
                    LaunchConfiguration('scene_obstacles_json'), value_type=str),
                'clearance_diagnostics_dir': ParameterValue(
                    LaunchConfiguration('clearance_diagnostics_dir'), value_type=str),
                'full_cartesian_grasp_evaluation': ParameterValue(
                    LaunchConfiguration('full_cartesian_grasp_evaluation'), value_type=bool),
                'attach_object_for_planning': ParameterValue(
                    LaunchConfiguration('attach_object_for_planning'), value_type=bool),
                'gripper_collision_boxes_json': ParameterValue(
                    LaunchConfiguration('gripper_collision_boxes_json'), value_type=str),
                'minimum_grasp_clearance_m': ParameterValue(
                    LaunchConfiguration('minimum_grasp_clearance_m'), value_type=float),
                'scene_obstacle_margin_m': ParameterValue(
                    LaunchConfiguration('scene_obstacle_margin_m'), value_type=float),
                'cartesian_path_max_step_m': ParameterValue(
                    LaunchConfiguration('cartesian_path_max_step_m'), value_type=float),
                'cartesian_revolute_jump_threshold_rad': ParameterValue(
                    LaunchConfiguration('cartesian_revolute_jump_threshold_rad'),
                    value_type=float),
                'pregrasp_joint_tolerance_rad': ParameterValue(
                    LaunchConfiguration('pregrasp_joint_tolerance_rad'), value_type=float),
                'validated_path_start_tolerance_rad': ParameterValue(
                    LaunchConfiguration('validated_path_start_tolerance_rad'), value_type=float),
                'grasp_width': ParameterValue(LaunchConfiguration('grasp_width'), value_type=float),
                'gripper_max_effort': ParameterValue(
                    LaunchConfiguration('gripper_max_effort'), value_type=float),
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
