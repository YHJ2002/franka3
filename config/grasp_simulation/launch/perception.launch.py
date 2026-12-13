import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    vision_dir = os.path.join(
        get_package_share_directory('grasp_simulation'), 'vision')
    use_sim_time = LaunchConfiguration('use_sim_time')
    image_topic = LaunchConfiguration('image_topic')
    depth_topic = LaunchConfiguration('depth_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')
    depth_source = LaunchConfiguration('depth_source')
    debug_save_every_n = LaunchConfiguration('debug_save_every_n')
    continuous_cup_detection = LaunchConfiguration('continuous_cup_detection')
    cup_height = LaunchConfiguration('cup_height')
    cup_radius = LaunchConfiguration('cup_radius')

    gsam_python = os.environ.get(
        'FRANKA3_GSAM_PYTHON',
        '/home/fudan/Softwares/miniconda3/envs/zyc_gsam2/bin/python')
    vggt_python = os.environ.get(
        'FRANKA3_VGGT_PYTHON',
        '/home/fudan/Softwares/miniconda3/envs/zyc_ma/bin/python')
    gsam_server = ExecuteProcess(
        cmd=[gsam_python, os.path.join(vision_dir, 'detect_server.py')],
        cwd=vision_dir,
        additional_env={
            'PYTHONUNBUFFERED': '1',
            'MA_DEPTH_SOURCE': depth_source,
            'VGGT_SERVER': 'tcp://127.0.0.1:5563',
            'DS_ZMQ_ADDR': 'tcp://*:5560',
        },
        output='screen',
    )
    vggt_server = ExecuteProcess(
        cmd=[vggt_python, os.path.join(vision_dir, 'vggt_server.py')],
        cwd=vision_dir,
        additional_env={
            'PYTHONUNBUFFERED': '1',
            'VGGT_PORT': '5563',
            'VGGT_WEIGHTS': os.path.join(
                vision_dir, 'weights', 'vggt_omega_1b_512.pt'),
        },
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", depth_source, "' == 'vggt' or '",
                              LaunchConfiguration('start_vggt'), "' == 'true'"])),
    )
    vision_bridge = Node(
        package='grasp_simulation',
        executable='vision_ros_bridge',
        parameters=[{
            'image_topic': image_topic,
            'depth_topic': depth_topic,
            'camera_info_topic': camera_info_topic,
            'debug_save_every_n': ParameterValue(
                debug_save_every_n, value_type=int),
            'continuous_cup_detection': ParameterValue(
                continuous_cup_detection, value_type=bool),
            'chips_table_z_hint_m': ParameterValue(
                LaunchConfiguration('chips_table_z_hint_m'), value_type=float),
            'chips_thickness_m': ParameterValue(
                LaunchConfiguration('chips_thickness_m'), value_type=float),
        }],
        output='screen',
    )
    estimator = Node(
        package='grasp_simulation',
        executable=PythonExpression([
            "'sim_cup_pose_estimator' if '", LaunchConfiguration('grasp_variant'),
            "' == 'sim' else 'cup_pose_estimator'",
        ]),
        parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'cup_height': ParameterValue(cup_height, value_type=float),
            'cup_radius': ParameterValue(cup_radius, value_type=float),
        }],
        remappings=[
            ('mask', '/perception/cup_mask'),
            ('depth_image', '/perception/depth_image'),
            ('camera_info', camera_info_topic),
            ('cup_pose', '/perception/cup_pose'),
        ],
        output='screen',
    )
    return LaunchDescription([
        DeclareLaunchArgument('grasp_variant', default_value='real', choices=['real', 'sim']),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument(
            'depth_topic', default_value='/camera/aligned_depth_to_color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument(
            'depth_source', default_value='realsense', choices=['realsense', 'vggt']),
        DeclareLaunchArgument('start_vggt', default_value='false'),
        DeclareLaunchArgument('debug_save_every_n', default_value='0'),
        DeclareLaunchArgument('continuous_cup_detection', default_value='true'),
        DeclareLaunchArgument('cup_height', default_value='0.0566667'),
        DeclareLaunchArgument('cup_radius', default_value='0.0266667'),
        DeclareLaunchArgument('chips_table_z_hint_m', default_value='-0.030'),
        DeclareLaunchArgument('chips_thickness_m', default_value='0.025'),
        vggt_server,
        gsam_server,
        vision_bridge,
        estimator,
    ])
