import os
import random
import xml.etree.ElementTree as ET

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    simulation_share = get_package_share_directory('grasp_simulation')
    franka_description_share = get_package_share_directory('franka_description')
    franka_gazebo_share = get_package_share_directory('franka_gazebo_bringup')
    world_file = os.path.join(simulation_share, 'worlds', 'fr3_table_cup.sdf')
    cup_model_file = os.path.join(simulation_share, 'models', 'plastic_cup', 'model.sdf')
    cup_x = random.uniform(0.30, 0.50)
    cup_y = random.uniform(0.04, 0.22)
    robot_xacro = os.path.join(franka_gazebo_share, 'urdf', 'franka_arm.gazebo.xacro')

    resource_paths = [
        os.path.join(simulation_share, 'models'),
        os.path.dirname(franka_description_share),
        os.environ.get('GZ_SIM_RESOURCE_PATH', ''),
    ]
    os.environ['GZ_SIM_RESOURCE_PATH'] = os.pathsep.join(
        path for path in resource_paths if path
    )

    description = xacro.process_file(
        robot_xacro,
        mappings={
            'robot_type': 'fr3',
            'hand': 'true',
            'ee_id': 'franka_hand',
            'gazebo_effort': 'false',
            'xyz': '0 0 0.75',
            'rpy': '0 0 0',
        },
    ).toxml()

    # Gazebo Sim does not enforce the URDF mimic relation for the parallel hand.
    robot_xml = ET.fromstring(description)
    finger_joint = robot_xml.find(".//joint[@name='fr3_finger_joint2']")
    mimic = robot_xml.find(".//joint[@name='fr3_finger_joint2']/mimic")
    if finger_joint is not None and mimic is not None:
        finger_joint.remove(mimic)
    ros2_control = robot_xml.find('.//ros2_control')
    if ros2_control is not None and ros2_control.find("joint[@name='fr3_finger_joint2']") is None:
        finger = ET.SubElement(ros2_control, 'joint', {'name': 'fr3_finger_joint2'})
        ET.SubElement(finger, 'command_interface', {'name': 'position'})
        state = ET.SubElement(finger, 'state_interface', {'name': 'position'})
        ET.SubElement(state, 'param', {'name': 'initial_value'}).text = '0.0'
        ET.SubElement(finger, 'state_interface', {'name': 'velocity'})
    gazebo_plugin = robot_xml.find(
        ".//plugin[@name='gz_ros2_control::GazeboSimROS2ControlPlugin']")
    if gazebo_plugin is not None:
        parameters = gazebo_plugin.find('parameters')
        if parameters is not None:
            parameters.text = os.path.join(
                simulation_share, 'config', 'sim_controllers.yaml')
    description = ET.tostring(robot_xml, encoding='unicode')

    use_sim_time = True
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'{world_file} -r'}.items(),
    )
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': description, 'use_sim_time': use_sim_time}],
        output='screen',
    )
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/scene_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/scene_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/scene_camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
        ],
        output='screen',
    )
    camera_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=[
            '--x', '0.40', '--y', '-0.45', '--z', '0.45',
            '--qx', '-0.883', '--qy', '0.0', '--qz', '0.0', '--qw', '0.470',
            '--frame-id', 'fr3_link0',
            '--child-frame-id', 'overhead_rgbd_camera/camera_link/scene_camera',
        ],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )
    moveit_base_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=[
            '--x', '0.0', '--y', '0.0', '--z', '0.75',
            '--qx', '0.0', '--qy', '0.0', '--qz', '0.0', '--qw', '1.0',
            '--frame-id', 'world', '--child-frame-id', 'base',
        ],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', '/robot_description', '-name', 'fr3'],
        output='screen',
    )
    spawn_cup = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'fr3_table_cup', '-file', cup_model_file,
            '-name', 'plastic_cup', '-x', f'{cup_x:.3f}',
            '-y', f'{cup_y:.3f}', '-z', '0.75',
        ],
        output='screen',
    )
    spawn_controllers = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster', 'fr3_arm_controller',
            'fr3_hand_controller', '--controller-manager-timeout', '60',
        ],
        output='screen',
    )
    move_group = GroupAction([
        SetParameter(name='use_sim_time', value=True),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(
                    get_package_share_directory('franka_fr3_moveit_config'),
                    'launch', 'move_group.launch.py')),
            launch_arguments={
                'robot_type': 'fr3',
                'load_gripper': 'true',
                'use_fake_hardware': 'true',
                'fake_sensor_commands': 'true',
                'robot_ip': 'sim',
                'namespace': '',
                'arm_prefix': '',
            }.items(),
        ),
    ])

    def include(launch_name, arguments):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(simulation_share, 'launch', launch_name)),
            launch_arguments=arguments.items(),
        )

    return LaunchDescription([
        LogInfo(msg=f'Random cup spawn in FR3 base plane: x={cup_x:.3f}, y={cup_y:.3f}'),
        DeclareLaunchArgument('auto_start', default_value='true'),
        gazebo,
        robot_state_publisher,
        bridge,
        camera_tf,
        moveit_base_tf,
        move_group,
        include('perception.launch.py', {
            'grasp_variant': 'sim',
            'use_sim_time': 'true',
            'image_topic': '/scene_camera/image',
            'depth_topic': '/scene_camera/depth_image',
            'camera_info_topic': '/scene_camera/camera_info',
            'depth_source': 'realsense',
        }),
        include('grasp_pose.launch.py', {'use_sim_time': 'true', 'grasp_variant': 'sim'}),
        include('sim_hardware.launch.py', {'use_sim_time': 'true'}),
        include('task_coordinator.launch.py', {
            'use_sim_time': 'true',
            'auto_start': LaunchConfiguration('auto_start'),
            'joint_state_topic': '/joint_states',
            'pose_timeout_seconds': '300.0',
            'grasp_planner': 'grasps_rrtstar',
        }),
        spawn_robot,
        spawn_cup,
        RegisterEventHandler(OnProcessExit(
            target_action=spawn_robot, on_exit=[spawn_controllers])),
    ])
