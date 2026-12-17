import math
import os
import json

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = get_package_share_directory('grasp_simulation')
    config_dir = os.path.join(package_share, 'config')
    profile_path = os.path.join(config_dir, 'real_robot.yaml')
    if not os.path.isfile(profile_path):
        profile_path = os.path.join(config_dir, 'real_robot.example.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        profile = yaml.safe_load(profile_file)
    chips_profile_path = os.path.join(config_dir, 'chips_grasp.yaml')
    with open(chips_profile_path, encoding='utf-8') as chips_file:
        chips_profile = yaml.safe_load(chips_file)
    crucible_profile_path = os.path.join(config_dir, 'crucible_grasp.yaml')
    with open(crucible_profile_path, encoding='utf-8') as crucible_file:
        crucible_profile = yaml.safe_load(crucible_file)

    robot = profile['robot']
    camera = profile['camera']
    wrist = profile.get('wrist_camera')
    moveit_profile = profile.get('moveit', {})
    tcp = profile['workcell']['tcp_and_payload']
    cup = profile['workcell']['cup_geometry']
    chips_object = chips_profile['object']
    chips_grasp = chips_profile['grasp']
    crucible_sizes = crucible_profile['sizes']
    crucible_grasp = crucible_profile['grasp']
    default_crucible = crucible_sizes['small']
    gripper = profile['gripper']
    expected_distro = profile['expected_ros_distro']

    workbench = ExecuteProcess(
        cmd=['/usr/bin/python3', '-B', os.path.join(package_share, 'ui', 'server.py'),
             '--profile', profile_path, '--port', LaunchConfiguration('ui_port'),
             '--crucible-vision-mode', LaunchConfiguration('crucible_vision_mode'),
             '--grasp-planner', LaunchConfiguration('grasp_planner'),
             '--open-browser', LaunchConfiguration('open_browser')],
        name='franka_workbench',
        output='screen',
        condition=IfCondition(LaunchConfiguration('start_ui')),
        on_exit=EmitEvent(event=Shutdown(reason='FR3 workbench stopped')),
    )

    franka_driver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('franka_bringup'), 'launch', 'franka.launch.py'])
        ),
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
            'enable_motion': LaunchConfiguration('enable_motion'),
        }.items(),
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('enable_gripper'), "' == 'true' or '",
            LaunchConfiguration('enable_motion'), "' == 'true'",
        ])),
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

    move_group = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'move_group.launch.py')),
        launch_arguments={'robot_ip': LaunchConfiguration('robot_ip')}.items(),
        condition=IfCondition(LaunchConfiguration('start_moveit')),
    )

    task_coordinator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'task_coordinator.launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'auto_start': 'false',
            'node_name': 'cup_grasp_executor',
            'object_name': 'cup',
            'collision_shape': 'cylinder',
            'collision_object_id': 'plastic_cup',
            'table_collision_id': 'work_table_top',
            'require_object_contact_feedback': 'false',
            'gripper_close_mode': 'position',
            'opening_axis_absolute_angles_deg': '0,22.5,45,67.5,90,112.5,135',
            'scene_obstacles_json': '[]',
            'attach_object_for_planning': 'false',
            'object_pose_topic': '/perception/cup_pose',
            'pregrasp_topic': '/grasp/pregrasp_pose',
            'grasp_topic': '/grasp/grasp_pose',
            'lift_topic': '/grasp/lift_pose',
            'detection_status_topic': '/perception/cup_detection_status',
            'joint_state_topic': '/franka/joint_states',
            'pose_timeout_seconds': LaunchConfiguration('cup_pose_timeout_seconds'),
            'grasp_planner': LaunchConfiguration('grasp_planner'),
            'end_effector_link': moveit_profile.get('end_effector_link', 'fr3_link8'),
            'attachment_link': moveit_profile.get('attachment_link', 'fr3_link8'),
            'touch_links': moveit_profile.get('touch_links', 'fr3_link8'),
            'tcp_x': str(tcp['translation_m'][0]),
            'tcp_y': str(tcp['translation_m'][1]),
            'tcp_z': str(tcp['translation_m'][2]),
            'tcp_qx': str(tcp['quaternion_xyzw'][0]),
            'tcp_qy': str(tcp['quaternion_xyzw'][1]),
            'tcp_qz': str(tcp['quaternion_xyzw'][2]),
            'tcp_qw': str(tcp['quaternion_xyzw'][3]),
            'cup_height': LaunchConfiguration('cup_height'),
            'cup_radius': LaunchConfiguration('cup_radius'),
            'grasp_width': LaunchConfiguration('grasp_width'),
            'gripper_open_width': str(gripper['maximum_width']),
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_grasp_executor')),
    )

    chips_pose_generator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'chips_grasp_pose.launch.py')),
    )

    chips_task_coordinator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'task_coordinator.launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'auto_start': 'false',
            'joint_state_topic': '/franka/joint_states',
            'pose_timeout_seconds': LaunchConfiguration('cup_pose_timeout_seconds'),
            'grasp_planner': LaunchConfiguration('grasp_planner'),
            'end_effector_link': moveit_profile.get('end_effector_link', 'fr3_link8'),
            'attachment_link': moveit_profile.get('attachment_link', 'fr3_link8'),
            'touch_links': moveit_profile.get('touch_links', 'fr3_link8'),
            'tcp_x': str(tcp['translation_m'][0]),
            'tcp_y': str(tcp['translation_m'][1]),
            'tcp_z': str(tcp['translation_m'][2]),
            'tcp_qx': str(tcp['quaternion_xyzw'][0]),
            'tcp_qy': str(tcp['quaternion_xyzw'][1]),
            'tcp_qz': str(tcp['quaternion_xyzw'][2]),
            'tcp_qw': str(tcp['quaternion_xyzw'][3]),
            'cup_height': str(chips_object['thickness_m']),
            'cup_radius': str(chips_object['width_m'] / 2.0),
            'grasp_width': str(chips_grasp['opening_m']),
            'gripper_open_width': str(gripper['maximum_width']),
            'node_name': 'chips_grasp_executor',
            'object_name': '薯片包装',
            'collision_shape': 'box',
            'object_length': str(chips_object['length_m']),
            'object_width': str(chips_object['width_m']),
            'collision_object_id': 'chips_package',
            'table_collision_id': 'work_table_top',
            'object_pose_topic': '/perception/chips_pose',
            'pregrasp_topic': '/grasp/chips/pregrasp_pose',
            'grasp_topic': '/grasp/chips/grasp_pose',
            'lift_topic': '/grasp/chips/lift_pose',
            'detection_status_topic': '/perception/chips_detection_status',
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_grasp_executor')),
    )

    crucible_pose_generator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'grasp_pose.launch.py')),
        launch_arguments={
            'grasp_variant': 'real',
            'use_sim_time': 'false',
            'cup_height': str(default_crucible['height_m']),
            'grasp_height_offset': str(
                default_crucible['grasp_height_above_table_m'] -
                default_crucible['height_m'] * 0.5),
            'pregrasp_distance': str(crucible_grasp['pregrasp_distance_m']),
            'lift_height': str(crucible_grasp['lift_height_m']),
            'node_name': 'crucible_grasp_pose_generator',
            'cup_pose_topic': '/perception/crucible_pose',
            'pregrasp_topic': '/grasp/crucible/pregrasp_pose',
            'grasp_topic': '/grasp/crucible/grasp_pose',
            'lift_topic': '/grasp/crucible/lift_pose',
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_grasp_executor')),
    )

    crucible_task_coordinator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(package_share, 'launch', 'task_coordinator.launch.py')),
        launch_arguments={
            'use_sim_time': 'false',
            'auto_start': 'false',
            'return_to_start': 'false',
            'joint_state_topic': '/franka/joint_states',
            'pose_timeout_seconds': LaunchConfiguration('cup_pose_timeout_seconds'),
            'grasp_planner': LaunchConfiguration('grasp_planner'),
            'end_effector_link': moveit_profile.get('end_effector_link', 'fr3_link8'),
            'attachment_link': moveit_profile.get('attachment_link', 'fr3_link8'),
            'touch_links': moveit_profile.get('touch_links', 'fr3_link8'),
            'tcp_x': str(tcp['translation_m'][0]),
            'tcp_y': str(tcp['translation_m'][1]),
            'tcp_z': str(tcp['translation_m'][2]),
            'tcp_qx': str(tcp['quaternion_xyzw'][0]),
            'tcp_qy': str(tcp['quaternion_xyzw'][1]),
            'tcp_qz': str(tcp['quaternion_xyzw'][2]),
            'tcp_qw': str(tcp['quaternion_xyzw'][3]),
            'cup_height': str(default_crucible['height_m']),
            'cup_radius': str(default_crucible['diameter_m'] / 2.0),
            'grasp_width': str(default_crucible['diameter_m'] - 0.001),
            'gripper_max_effort': str(crucible_grasp['gripper']['ros_contact_effort']),
            'gripper_open_width': str(gripper['maximum_width']),
            'node_name': 'crucible_grasp_executor',
            'gripper_mount_yaw_compensation_deg': str(
                crucible_grasp.get('gripper_mount_yaw_compensation_deg', 0.0)),
            'object_name': '陶瓷坩埚',
            'collision_shape': 'cylinder',
            'collision_object_id': 'selected_crucible',
            'table_collision_id': 'work_table_top',
            'require_object_contact_feedback': 'true',
            'gripper_close_mode': crucible_grasp['gripper']['mode'],
            'scene_obstacles_json': '[]',
            'opening_axis_absolute_angles_deg': ','.join(
                str(value) for value in
                crucible_grasp['opening_axis_absolute_angles_deg']),
            'full_cartesian_grasp_evaluation': 'true',
            'gripper_collision_boxes_json': json.dumps(
                crucible_grasp['gripper_collision_boxes_tcp']),
            'minimum_grasp_clearance_m': str(crucible_grasp['minimum_clearance_m']),
            'scene_obstacle_margin_m': str(crucible_grasp['scene_obstacle_margin_m']),
            'cartesian_path_max_step_m': str(crucible_grasp['cartesian_max_step_m']),
            'cartesian_revolute_jump_threshold_rad': str(
                crucible_grasp['revolute_jump_threshold_rad']),
            'pregrasp_joint_tolerance_rad': str(
                crucible_grasp['pregrasp_joint_tolerance_rad']),
            'validated_path_start_tolerance_rad': str(
                crucible_grasp['validated_path_start_tolerance_rad']),
            'object_pose_topic': '/perception/crucible_pose',
            'pregrasp_topic': '/grasp/crucible/pregrasp_pose',
            'grasp_topic': '/grasp/crucible/grasp_pose',
            'lift_topic': '/grasp/crucible/lift_pose',
            'detection_status_topic': '/perception/crucible_detection_status',
        }.items(),
        condition=IfCondition(LaunchConfiguration('start_grasp_executor')),
    )

    realsense = Node(
        package='grasp_simulation',
        executable='realsense_camera',
        parameters=[{
            'serial_no': ParameterValue(
                LaunchConfiguration('camera_serial'), value_type=str),
            'color_profile': LaunchConfiguration('color_profile'),
            'frame_id': LaunchConfiguration('camera_frame'),
            'image_topic': LaunchConfiguration('image_topic'),
            'depth_topic': LaunchConfiguration('depth_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
        }],
        condition=IfCondition(LaunchConfiguration('start_camera')),
        output='screen',
    )

    wrist_nodes = []
    if wrist:
        wrist_nodes.append(Node(
            package='grasp_simulation', executable='realsense_camera', name='wrist_realsense_camera',
            parameters=[{
                'serial_no': ParameterValue(wrist['serial'], value_type=str),
                'color_profile': f"{wrist['width']}x{wrist['height']}x{wrist['fps']}",
                'frame_id': wrist['optical_frame'],
                'image_topic': wrist['image_topic'],
                'depth_topic': wrist['aligned_depth_topic'],
                'camera_info_topic': wrist['camera_info_topic'],
            }],
            condition=IfCondition(LaunchConfiguration('start_wrist_camera')),
            output='screen',
        ))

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
        if LaunchConfiguration('start_wrist_camera').perform(context).lower() == 'true' and not wrist:
            raise RuntimeError('start_wrist_camera requires wrist_camera in real_robot.yaml')
        connect = LaunchConfiguration('connect_robot').perform(context).lower() == 'true'
        start_controller = (
            LaunchConfiguration('start_motion_controller').perform(context).lower() == 'true')
        enable_motion = LaunchConfiguration('enable_motion').perform(context).lower() == 'true'
        enable_gripper = LaunchConfiguration('enable_gripper').perform(context).lower() == 'true'
        start_moveit = LaunchConfiguration('start_moveit').perform(context).lower() == 'true'
        start_executor = (
            LaunchConfiguration('start_grasp_executor').perform(context).lower() == 'true')
        publish_tf = LaunchConfiguration('publish_camera_tf').perform(context).lower() == 'true'
        robot_ip = LaunchConfiguration('robot_ip').perform(context).strip()
        motion_controller = LaunchConfiguration('motion_controller').perform(context).strip()
        controller_yaml = LaunchConfiguration('controllers_yaml').perform(context).strip()

        if start_controller and not connect:
            raise RuntimeError('start_motion_controller requires connect_robot:=true')
        if enable_motion and not connect:
            raise RuntimeError('enable_motion requires connect_robot:=true')
        if enable_motion and not start_controller:
            raise RuntimeError(
                'enable_motion requires start_motion_controller:=true')
        if enable_motion and motion_controller != 'fr3_arm_controller':
            raise RuntimeError(
                'This adapter forwards to fr3_arm_controller. Set '
                'motion_controller:=fr3_arm_controller')
        if start_moveit and not connect:
            raise RuntimeError('start_moveit requires connect_robot:=true')
        if start_executor and not start_moveit:
            raise RuntimeError('start_grasp_executor requires start_moveit:=true')
        if start_executor and not (enable_motion and enable_gripper):
            raise RuntimeError(
                'start_grasp_executor requires enable_motion:=true and enable_gripper:=true')
        if start_executor and not LaunchConfiguration('start_camera').perform(context).lower() == 'true':
            raise RuntimeError('start_grasp_executor requires start_camera:=true')
        if start_executor and not LaunchConfiguration('publish_camera_tf').perform(context).lower() == 'true':
            raise RuntimeError('start_grasp_executor requires publish_camera_tf:=true')
        if start_controller and not os.path.isfile(controller_yaml):
            raise RuntimeError(
                f'Controller YAML required by the configured arm controller is missing: '
                f'{controller_yaml!r}')
        if connect and not robot_ip:
            raise RuntimeError('robot_ip is required when connect_robot:=true')
        if connect and os.environ.get('ROS_DISTRO') != expected_distro:
            raise RuntimeError(
                f"The referenced robot stack uses ROS {expected_distro}; "
                f"current ROS_DISTRO is {os.environ.get('ROS_DISTRO', 'unset')}")
        if connect and (not controller_yaml or not os.path.isfile(controller_yaml)):
            raise RuntimeError(
                'The configured Franka controller YAML does not exist: '
                f'{controller_yaml!r}')
        if start_executor:
            cup_values = [cup.get(name) for name in (
                'height_m', 'diameter_m', 'grasp_width_m',
                'pregrasp_height_m', 'lift_height_m')]
            if (not all(value is not None and math.isfinite(float(value))
                        for value in cup_values) or
                    min(float(value) for value in cup_values) <= 0.0):
                raise RuntimeError('Cup size and grasp values must be finite positive values')
            if float(cup['diameter_m']) > float(profile['gripper']['maximum_width']):
                raise RuntimeError('Cup diameter exceeds the configured gripper opening')
            orientation = cup.get('grasp_orientation_xyzw', [])
            if len(orientation) != 4 or not all(math.isfinite(float(v)) for v in orientation):
                raise RuntimeError('Cup grasp orientation must be a finite XYZW quaternion')
            if abs(math.sqrt(sum(float(v) ** 2 for v in orientation)) - 1.0) > 0.01:
                raise RuntimeError('Cup grasp orientation quaternion must be normalized')
            translation = tcp.get('translation_m', [])
            quaternion = tcp.get('quaternion_xyzw', [])
            if (len(translation) != 3 or len(quaternion) != 4 or
                    not all(math.isfinite(float(value)) for value in translation + quaternion)):
                raise RuntimeError('A finite flange-to-TCP transform is required for grasping')
            q_norm = math.sqrt(sum(float(value) ** 2 for value in quaternion))
            if abs(q_norm - 1.0) > 0.01:
                raise RuntimeError('The flange-to-TCP quaternion must be normalized')
            chip_dimensions = [chips_object.get(name) for name in (
                'length_m', 'width_m', 'thickness_m', 'table_z_hint_m')]
            chip_values = [chips_grasp.get(name) for name in (
                'opening_m', 'pregrasp_distance_m', 'lift_height_m')]
            if (not all(value is not None and math.isfinite(float(value))
                        for value in chip_dimensions + chip_values) or
                    min(float(value) for value in chip_dimensions[:3] + chip_values) <= 0.0):
                raise RuntimeError('Chips dimensions and grasp values must be finite and positive')
            if float(chips_grasp['opening_m']) >= float(chips_object['width_m']):
                raise RuntimeError('Chips grasp opening must be smaller than the package width')
            if float(chips_grasp['opening_m']) > float(profile['gripper']['maximum_width']):
                raise RuntimeError('Chips grasp opening exceeds the configured gripper width')
            chips_orientation = chips_grasp.get('orientation_xyzw', [])
            if (len(chips_orientation) != 4 or
                    not all(math.isfinite(float(value)) for value in chips_orientation) or
                    abs(math.sqrt(sum(float(value) ** 2 for value in chips_orientation)) - 1.0) > 0.01):
                raise RuntimeError('Chips grasp orientation must be a normalized XYZW quaternion')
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
        DeclareLaunchArgument('start_moveit', default_value='false'),
        DeclareLaunchArgument('start_grasp_executor', default_value='false'),
        DeclareLaunchArgument('grasp_planner', default_value='grasps_rrtstar',
                              choices=['grasps_rrtstar', 'rrtconnect']),
        DeclareLaunchArgument('crucible_vision_mode', default_value='dual',
                              choices=['single', 'dual']),
        DeclareLaunchArgument('cup_pose_timeout_seconds', default_value='300.0'),
        DeclareLaunchArgument('enable_motion', default_value='false'),
        DeclareLaunchArgument('enable_gripper', default_value='false'),
        DeclareLaunchArgument('start_ui', default_value='false'),
        DeclareLaunchArgument('open_browser', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('ui_port', default_value='8090'),
        DeclareLaunchArgument('start_camera', default_value='true'),
        DeclareLaunchArgument('start_wrist_camera', default_value='false'),
        DeclareLaunchArgument('camera_serial', default_value=camera['serial']),
        DeclareLaunchArgument(
            'color_profile',
            default_value=f"{camera['width']}x{camera['height']}x{camera['fps']}"),
        DeclareLaunchArgument('image_topic', default_value=camera['image_topic']),
        DeclareLaunchArgument('depth_topic', default_value=camera['aligned_depth_topic']),
        DeclareLaunchArgument('camera_info_topic', default_value=camera['camera_info_topic']),
        DeclareLaunchArgument('depth_source', default_value='realsense'),
        DeclareLaunchArgument('start_vggt', default_value='false'),
        DeclareLaunchArgument('continuous_cup_detection', default_value='false'),
        DeclareLaunchArgument('cup_height', default_value=str(cup['height_m'])),
        DeclareLaunchArgument('cup_radius', default_value=str(cup['diameter_m'] / 2.0)),
        DeclareLaunchArgument('grasp_width', default_value=str(cup['grasp_width_m'])),
        DeclareLaunchArgument('pregrasp_distance', default_value=str(cup['pregrasp_height_m'])),
        DeclareLaunchArgument('lift_height', default_value=str(cup['lift_height_m'])),
        DeclareLaunchArgument('debug_save_every_n', default_value='0'),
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
            'Real arm trajectory execution uses the configured FollowJointTrajectory action.')),
        realsense,
        *wrist_nodes,
        camera_transform,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(package_share, 'launch', 'perception.launch.py')),
            launch_arguments={
                'grasp_variant': 'real',
                'use_sim_time': 'false',
                'image_topic': LaunchConfiguration('image_topic'),
                'depth_topic': LaunchConfiguration('depth_topic'),
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'depth_source': LaunchConfiguration('depth_source'),
                'start_vggt': LaunchConfiguration('start_vggt'),
                'continuous_cup_detection': LaunchConfiguration('continuous_cup_detection'),
                'cup_height': LaunchConfiguration('cup_height'),
                'cup_radius': LaunchConfiguration('cup_radius'),
                'chips_table_z_hint_m': str(chips_object['table_z_hint_m']),
                'chips_thickness_m': str(chips_object['thickness_m']),
                'debug_save_every_n': LaunchConfiguration('debug_save_every_n'),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(package_share, 'launch', 'grasp_pose.launch.py')),
            launch_arguments={
                'use_sim_time': 'false',
                'grasp_variant': 'real',
                'node_name': 'grasp_pose_generator',
                'cup_pose_topic': '/perception/cup_pose',
                'pregrasp_topic': '/grasp/pregrasp_pose',
                'grasp_topic': '/grasp/grasp_pose',
                'lift_topic': '/grasp/lift_pose',
                'pregrasp_distance': LaunchConfiguration('pregrasp_distance'),
                'lift_height': LaunchConfiguration('lift_height'),
                'cup_height': LaunchConfiguration('cup_height'),
            }.items(),
        ),
        chips_pose_generator,
        crucible_pose_generator,
        franka_driver,
        spawn_motion_controller,
        move_group,
        real_gripper_adapter,
        task_coordinator,
        chips_task_coordinator,
        crucible_task_coordinator,
        workbench,
    ])
