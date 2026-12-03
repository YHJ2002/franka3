import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    yolo_launch = os.path.join(
        get_package_share_directory('yolo_bringup'), 'launch', 'yolo.launch.py')
    use_sim_time = LaunchConfiguration('use_sim_time')
    image_topic = LaunchConfiguration('image_topic')
    depth_topic = LaunchConfiguration('depth_topic')
    camera_info_topic = LaunchConfiguration('camera_info_topic')

    yolo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(yolo_launch),
        launch_arguments={
            'model': LaunchConfiguration('model'),
            'imgsz_height': '320',
            'imgsz_width': '320',
            'device': LaunchConfiguration('device'),
            'enable': 'True',
            'threshold': '0.10',
            'input_image_topic': image_topic,
            'image_reliability': '2',
            'namespace': 'yolo',
            'use_tracking': 'False',
            'use_3d': 'False',
            'use_debug': 'False',
        }.items(),
    )
    estimator = Node(
        package='grasp_simulation',
        executable='cup_pose_estimator',
        parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
        }],
        remappings=[
            ('detections', '/yolo/detections'),
            ('depth_image', depth_topic),
            ('camera_info', camera_info_topic),
            ('cup_pose', '/perception/cup_pose'),
        ],
        output='screen',
    )
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='/camera/aligned_depth_to_color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('model', default_value='yolov8m-seg.pt'),
        DeclareLaunchArgument('device', default_value='cpu'),
        yolo,
        estimator,
    ])
