import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('grasp_simulation')
    profile_path = os.path.join(package_share, 'config', 'chips_grasp.yaml')
    with open(profile_path, encoding='utf-8') as profile_file:
        profile = yaml.safe_load(profile_file)
    object_profile = profile['object']
    grasp_profile = profile['grasp']
    approach = grasp_profile['approach_axis']
    orientation = grasp_profile['orientation_xyzw']
    return LaunchDescription([
        Node(
            package='grasp_simulation',
            executable='chips_grasp_pose_generator',
            parameters=[{
                'center_z_m': object_profile['center_z_m'],
                'thickness_m': object_profile['thickness_m'],
                'grasp_width_m': grasp_profile['opening_m'],
                'pregrasp_distance_m': grasp_profile['pregrasp_distance_m'],
                'lift_height_m': grasp_profile['lift_height_m'],
                'approach_x': approach[0],
                'approach_y': approach[1],
                'approach_z': approach[2],
                'grasp_orientation_x': orientation[0],
                'grasp_orientation_y': orientation[1],
                'grasp_orientation_z': orientation[2],
                'grasp_orientation_w': orientation[3],
            }],
            output='screen',
        ),
    ])
