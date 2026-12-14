#!/usr/bin/env python3
"""Local web console for the running franka3 ROS graph."""

import argparse
import base64
import copy
import json
import math
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import message_filters
import numpy as np
import rclpy
import yaml
import zmq
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory, GripperCommand
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import (
    AttachedCollisionObject,
    BoundingVolume,
    CollisionObject,
    Constraints,
    JointConstraint,
    OrientationConstraint,
    PlanningSceneComponents,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetCartesianPath,
    GetMotionPlan,
    GetPlanningScene,
    GetPositionFK,
)
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import SetParameters
from sensor_msgs.msg import CameraInfo, Image, JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

UI_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = (UI_DIR.parent if (UI_DIR.parent / 'vision').is_dir()
               else UI_DIR.parents[1] / 'config' / 'grasp_simulation')
sys.path.insert(0, str(PACKAGE_DIR / 'vision'))
from object_geometry import UncertainCrucible, crucible_geometry, mask_points, table_plane

BASE_FRAME = 'fr3_link0'
DETECTOR_ADDRESS = 'tcp://127.0.0.1:5560'
VGGT_ADDRESS = 'tcp://127.0.0.1:5563'
CAMERA_ROLES = ('fixed', 'wrist')
ARM_JOINTS = tuple(f'fr3_joint{index}' for index in range(1, 8))
ROS_WARN, ROS_ERROR = (ord(level) if isinstance(level, bytes) else level
                       for level in (Log.WARN, Log.ERROR))
class Unavailable(ValueError):
    pass


def encode_image(image, extension='.jpg'):
    ok, buffer = cv2.imencode(extension, image)
    if not ok:
        raise Unavailable('图像编码失败')
    return buffer.tobytes()


def encoded_image(image):
    return base64.b64encode(encode_image(image)).decode('ascii')


def colorize_depth_mm(depth, low=50, high=2500):
    mask = np.isfinite(depth) & (depth > low) & (depth < high)
    valid = depth[mask]
    pixels = np.zeros(depth.shape, np.uint8)
    if valid.size > 100:
        near, far = np.percentile(valid, [5, 95])
        pixels[mask] = np.uint8(np.clip((valid - near) / (far - near + 1e-6), 0, 1) * 255)
    return encoded_image(cv2.applyColorMap(pixels, cv2.COLORMAP_TURBO))


def vggt_image(bgr):
    ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise Unavailable('VGGT 输入图像编码失败')
    return base64.b64encode(jpeg.tobytes()).decode('ascii')


def sensor_depth_z16(frame):
    meters = frame['depth']
    valid = np.where(np.isfinite(meters) & (meters > 0), meters, 0)
    return np.clip(np.rint(valid * 10000), 0, 65535).astype(np.uint16)


def region_point(frame, box, depth_mm, transform, source):
    x0, y0, x1, y1 = box
    region = depth_mm[y0:y1, x0:x1]
    valid = region[np.isfinite(region) & (region > 50) & (region < 2000)]
    if valid.size < 20:
        return None
    u, v = (x0 + x1) // 2, (y0 + y1) // 2
    k = frame['k']
    if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise Unavailable('相机内参不可用')
    z = float(np.median(valid))
    camera_mm = [(u - k[0, 2]) / k[0, 0] * z, (v - k[1, 2]) / k[1, 1] * z, z, 1.0]
    xyz_mm = (transform_in_mm(transform) @ camera_mm)[:3]
    xyz_mm = np.round(xyz_mm, 1)
    return {'u': u, 'v': v, 'xyz': (xyz_mm / 1000).tolist(), 'frame': BASE_FRAME,
            'image_frame': frame['id'], 'box': box, 'depth_source': source}


def transform_in_mm(transform):
    result = transform.copy()
    result[:3, 3] *= 1000
    return result


def vggt_request(request, reset=False):
    with zmq.Context.instance().socket(zmq.REQ) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.IMMEDIATE, 1)
        socket.setsockopt(zmq.RCVTIMEO, 60000)
        socket.setsockopt(zmq.SNDTIMEO, 1500)
        socket.connect(VGGT_ADDRESS)
        try:
            socket.send_json({'command': 'reset'} if reset else request)
        except zmq.Again as exc:
            raise Unavailable('VGGT 服务未连接，请先启动 VGGT') from exc
        try:
            if reset:
                socket.recv_json()
                socket.send_json(request)
            return socket.recv_json()
        except zmq.Again as exc:
            raise Unavailable('等待 VGGT 服务响应超时') from exc


def stamp_key(stamp):
    return f'{stamp.sec}-{stamp.nanosec}'


def rotation_matrix(q):
    q = np.array(q, dtype=float)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


class Console(Node):
    def __init__(self, config, crucible_vision_mode='dual'):
        super().__init__('franka_web_console')
        camera = config['camera']
        wrist = config.get('wrist_camera')
        self.gripper_config = config['gripper']
        self.tcp_config = config['workcell'].get('tcp_and_payload')
        self.moveit_config = config.get('moveit', {})
        self.cup_config = config['workcell']['cup_geometry']
        chips_profile_path = PACKAGE_DIR / 'config' / 'chips_grasp.yaml'
        self.chips_config = yaml.safe_load(chips_profile_path.read_text(encoding='utf-8'))
        crucible_profile_path = PACKAGE_DIR / 'config' / 'crucible_grasp.yaml'
        self.crucible_config = yaml.safe_load(crucible_profile_path.read_text(encoding='utf-8'))
        if crucible_vision_mode not in ('single', 'dual'):
            raise ValueError('坩埚视觉模式必须是 single 或 dual')
        self.crucible_vision_mode = crucible_vision_mode
        self.bridge = CvBridge()
        self.frames = deque(maxlen=75)
        self.wrist_frames = deque(maxlen=8)
        self.ee_poses = deque(maxlen=500)
        self.multi_result = None
        self.cloud_clicks = []
        self.wrist_handeye = None
        calibration = PACKAGE_DIR / 'vision' / 'handeye' / 'hand_eye_wrist.npy'
        if wrist and calibration.is_file():
            self.wrist_handeye = np.load(calibration, allow_pickle=False)
            self.wrist_handeye[:3, 3] /= 1000
        self.selected_frames = deque(maxlen=6)
        self.text_frames = deque(maxlen=6)
        self.lock = threading.Lock()
        self.gripper_lock = threading.Lock()
        self.pose = None
        self.cup = None
        self.chips = None
        self.cup_task = None
        self.chips_task = None
        self.crucible_task = None
        self.cup_run = None
        self.chips_run = None
        self.crucible_run = None
        self.cup_start_requested = False
        self.chips_start_requested = False
        self.crucible_start_requested = False
        self.emergency_stop_latched = False
        self.emergency_stop_operation_lock = threading.Lock()
        self.cup_scan = None
        self.crucible_scan = None
        self.crucible_localization = {
            'mode': crucible_vision_mode, 'state': 'idle', 'objects': [], 'error': None,
        }
        self.chips_scan = None
        self.joints = None
        self.recovery_joint_positions = None
        self.masks = deque(maxlen=12)
        self.chips_masks = deque(maxlen=12)
        self.logs = deque(maxlen=400)
        self.log_id = 0
        self.last_status = None
        self.detector_process = None
        self.detector_lock = threading.Lock()
        self.pickplace_lock = threading.Lock()
        self.pickplace_abort = threading.Event()
        self.target_motion_abort = threading.Event()
        self.target_motion_state = {'running': False, 'error': None, 'finished': None}
        self.target_motion_run = None
        self.target_motion_previews = {}
        self.pickplace_state = {'running': False, 'phases': [], 'preview': None}
        self.pickplace_run = None
        self.pickplace_previews = {}
        self.active_arm_goal = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.camera_syncs = []
        self.subscribe_camera(camera, self.frames)
        if wrist:
            self.subscribe_camera(wrist, self.wrist_frames)
        self.create_subscription(PoseStamped, '/perception/cup_pose', self.on_cup, 10)
        self.create_subscription(PoseStamped, '/perception/chips_pose', self.on_chips, 10)
        self.create_subscription(String, '/perception/cup_detection_status',
                                 self.on_cup_scan_status, 10)
        self.create_subscription(String, '/perception/chips_detection_status',
                                 self.on_chips_scan_status, 10)
        self.create_subscription(String, '/cup_grasp_executor/status', self.on_cup_task, 1)
        self.create_subscription(String, '/chips_grasp_executor/status', self.on_chips_task, 1)
        self.create_subscription(
            String, '/crucible_grasp_executor/status', self.on_crucible_task, 1)
        self.cup_start = self.create_client(Trigger, '/cup_grasp_executor/start')
        self.cup_reset = self.create_client(Trigger, '/cup_grasp_executor/reset')
        self.chips_start = self.create_client(Trigger, '/chips_grasp_executor/start')
        self.chips_reset = self.create_client(Trigger, '/chips_grasp_executor/reset')
        self.crucible_start = self.create_client(Trigger, '/crucible_grasp_executor/start')
        self.crucible_reset = self.create_client(Trigger, '/crucible_grasp_executor/reset')
        self.cup_emergency_stop = self.create_client(
            Trigger, '/cup_grasp_executor/emergency_stop')
        self.chips_emergency_stop = self.create_client(
            Trigger, '/chips_grasp_executor/emergency_stop')
        self.crucible_emergency_stop = self.create_client(
            Trigger, '/crucible_grasp_executor/emergency_stop')
        self.cup_resume_after_stop = self.create_client(
            Trigger, '/cup_grasp_executor/resume_after_emergency_stop')
        self.chips_resume_after_stop = self.create_client(
            Trigger, '/chips_grasp_executor/resume_after_emergency_stop')
        self.crucible_resume_after_stop = self.create_client(
            Trigger, '/crucible_grasp_executor/resume_after_emergency_stop')
        self.emergency_stop_client = self.create_client(Trigger, '/robot/emergency_stop')
        self.emergency_stop_reset_client = self.create_client(
            Trigger, '/robot/emergency_stop/reset')
        self.cup_parameters = self.create_client(
            SetParameters, '/cup_grasp_executor/set_parameters')
        self.chips_parameters = self.create_client(
            SetParameters, '/chips_grasp_executor/set_parameters')
        self.crucible_parameters = self.create_client(
            SetParameters, '/crucible_grasp_executor/set_parameters')
        self.crucible_pose_parameters = self.create_client(
            SetParameters, '/crucible_grasp_pose_generator/set_parameters')
        self.crucible_pose_pub = self.create_publisher(
            PoseStamped, '/perception/crucible_pose', 10)
        self.cup_scan_client = self.create_client(Trigger, '/vision_ros_bridge/detect_cup')
        self.chips_scan_client = self.create_client(Trigger, '/vision_ros_bridge/detect_chips')
        self.create_subscription(Image, '/perception/cup_mask', self.on_mask, 5)
        self.create_subscription(Image, '/perception/chips_mask', self.on_chips_mask, 5)
        self.create_subscription(PoseStamped, '/franka_robot_state_broadcaster/current_pose',
                                 self.on_pose, qos_profile_sensor_data)
        self.create_subscription(JointState, '/franka/joint_states', self.on_joints,
                                 qos_profile_sensor_data)
        self.create_subscription(Log, '/rosout', self.on_ros_log, 100)
        self.hand = ActionClient(self, GripperCommand, '/robot/gripper_command')
        self.hand_move = ActionClient(self, GripperCommand, '/robot/gripper_move')
        self.gripper_stop = self.create_client(Trigger, '/robot/gripper_stop')
        self.arm = ActionClient(self, FollowJointTrajectory, '/robot/execute_trajectory')
        self.planner = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.cartesian_planner = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.forward_kinematics = self.create_client(GetPositionFK, '/compute_fk')
        self.apply_planning_scene = self.create_client(
            ApplyPlanningScene, '/apply_planning_scene')
        self.get_planning_scene = self.create_client(
            GetPlanningScene, '/get_planning_scene')
        self.add_log('FR3 工作台服务已启动')

    def add_log(self, message, level='INFO', source='ui'):
        with self.lock:
            self.log_id += 1
            entry = {'id': self.log_id, 'time': time.strftime('%H:%M:%S'),
                     'level': level, 'source': source, 'message': str(message)}
            self.logs.append(entry)
        return entry

    def on_ros_log(self, msg):
        if msg.level >= ROS_WARN:
            level = 'ERROR' if msg.level >= ROS_ERROR else 'WARN'
            self.add_log(msg.msg, level, msg.name or 'ROS')

    def subscribe_camera(self, camera, frames):
        subscribers = [message_filters.Subscriber(self, kind, camera[key], qos_profile=qos_profile_sensor_data)
                       for kind, key in ((Image, 'image_topic'), (Image, 'aligned_depth_topic'),
                                         (CameraInfo, 'camera_info_topic'))]
        sync = message_filters.TimeSynchronizer(subscribers, 6)
        sync.registerCallback(self.on_frame, frames)
        self.camera_syncs.append((subscribers, sync))

    def on_frame(self, color, depth, info, frames):
        if (color.header.frame_id != depth.header.frame_id or
                color.header.frame_id != info.header.frame_id or
                (color.width, color.height) != (depth.width, depth.height) or
                (color.width, color.height) != (info.width, info.height)):
            return
        if depth.encoding not in ('16UC1', '32FC1'):
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(color, 'bgr8')
            meters = self.bridge.imgmsg_to_cv2(depth).astype(np.float32)
            jpeg = encode_image(bgr)
        except (CvBridgeError, cv2.error, Unavailable) as exc:
            self.get_logger().warning(f'RGB-D frame rejected: {exc}', throttle_duration_sec=4)
            return
        if depth.encoding == '16UC1':
            meters *= 0.001
        camera = 'fixed' if frames is self.frames else 'wrist'
        stamp = stamp_key(color.header.stamp)
        frame = {
            'id': stamp if camera == 'fixed' else f'{camera}-{stamp}',
            'stamp_id': stamp, 'camera': camera, 'stamp': color.header.stamp,
            'source': color.header.frame_id, 'received': time.monotonic(),
            'jpeg': jpeg, 'bgr': bgr, 'depth': meters,
            'k': np.asarray(info.k).reshape(3, 3), 'd': np.asarray(info.d),
            'model': info.distortion_model,
        }
        with self.lock:
            frames.append(frame)

    def on_pose(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        self.pose = (time.monotonic(), [p.x, p.y, p.z], msg.header.frame_id,
                     [q.x, q.y, q.z, q.w])
        if msg.header.frame_id.lstrip('/') in ('base', 'base_link', BASE_FRAME):
            values = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            if np.isfinite(values).all() and np.linalg.norm(values[3:]) > 0:
                transform = np.eye(4)
                transform[:3, :3] = rotation_matrix(values[3:])
                transform[:3, 3] = values[:3]
                with self.lock:
                    self.ee_poses.append((Time.from_msg(msg.header.stamp).nanoseconds, transform))

    def on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions and np.isfinite(float(positions[name]))
               for name in ARM_JOINTS):
            with self.lock:
                self.joints = (time.monotonic(), positions)
                if self.recovery_joint_positions is None:
                    self.recovery_joint_positions = {
                        name: float(positions[name]) for name in ARM_JOINTS}

    def on_cup(self, msg):
        self.cup = (time.monotonic(), msg)

    def on_chips(self, msg):
        self.chips = (time.monotonic(), msg)

    def _on_object_task(self, msg, target):
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(state, dict) or 'phase' not in state or 'automatic' not in state:
            return
        with self.lock:
            setattr(self, f'{target}_task', (time.monotonic(), state))
            if state['phase'] != 'WAIT_POSES':
                setattr(self, f'{target}_start_requested', False)
            if target == 'crucible' and state['phase'] == 'DONE':
                self.crucible_localization.update({'state': 'completed', 'error': None})
            elif (target == 'crucible' and state['phase'] == 'FAILED' and
                  self.crucible_localization.get('state') == 'grasping'):
                self.crucible_localization.update({'state': 'refined', 'error': None})
            if target == 'crucible' and state['phase'] == 'DONE':
                self.crucible_scan = None
            run = getattr(self, f'{target}_run')
            if run and state['phase'] in ('DONE', 'FAILED') and not run.get('logged'):
                run['logged'] = True
                initial_pose = run['initial_pose']
                elapsed = time.monotonic() - run['started']
                setattr(self, f'{target}_run', None)
            else:
                run = None
        if run:
            try:
                final_pose, _ = self.current_flange_pose()
                final_text = ', '.join(f'{value * 1000:.1f}' for value in final_pose)
            except Unavailable:
                final_text = '不可用'
            initial_text = ', '.join(f'{value * 1000:.1f}' for value in initial_pose)
            succeeded = state['phase'] == 'DONE'
            outcome = '完成' if succeeded else f"失败：{state.get('reason', '')}"
            label = {'cup': '抓杯', 'chips': '抓薯片', 'crucible': '抓坩埚'}[target]
            self.add_log(
                f'{label}任务{outcome} · 末端初始 XYZ [{initial_text}] mm · '
                f'末端结束 XYZ [{final_text}] mm · 用时 {elapsed:.1f} s',
                'INFO' if succeeded else 'ERROR')

    def on_cup_task(self, msg):
        self._on_object_task(msg, 'cup')

    def on_chips_task(self, msg):
        self._on_object_task(msg, 'chips')

    def on_crucible_task(self, msg):
        self._on_object_task(msg, 'crucible')

    def on_cup_scan_status(self, msg):
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(state, dict) or 'request_id' not in state or 'state' not in state:
            return
        with self.lock:
            self.cup_scan = (time.monotonic(), state)

    def on_chips_scan_status(self, msg):
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(state, dict) or 'request_id' not in state or 'state' not in state:
            return
        with self.lock:
            self.chips_scan = (time.monotonic(), state)

    def on_mask(self, msg):
        with self.lock:
            self.masks.append(msg)

    def on_chips_mask(self, msg):
        with self.lock:
            self.chips_masks.append(msg)

    def frame(self, frame_id=None, max_age=4, allow_text_frame=False):
        with self.lock:
            if frame_id is not None:
                if allow_text_frame:
                    snapshot = next((item for item in reversed(self.text_frames)
                                     if item['id'] == frame_id), None)
                    if snapshot is not None:
                        return snapshot
                selected = next((item for item in self.selected_frames
                                 if item['id'] == frame_id), None)
                if selected is not None and time.monotonic() - selected['received'] < 30:
                    return selected
                wrist = next((item for item in reversed(self.wrist_frames)
                              if item['id'] == frame_id), None)
                if wrist is not None:
                    return wrist
            match = next((item for item in reversed(self.frames)
                          if frame_id is None or item['id'] == frame_id), None)
        if match is None or time.monotonic() - match['received'] > max_age:
            raise Unavailable('画面已过期或没有同步的 RGB-D 数据，请刷新画面后重试')
        return match

    def transform(self, frame):
        try:
            transform = self.buffer.lookup_transform(
                BASE_FRAME, frame['source'], Time.from_msg(frame['stamp']),
                timeout=Duration(seconds=0.15)).transform
        except TransformException as exc:
            raise Unavailable(f'相机到 {BASE_FRAME} 的变换不可用') from exc
        q, t = transform.rotation, transform.translation
        return rotation_matrix([q.x, q.y, q.z, q.w]), np.array([t.x, t.y, t.z])

    def camera_frame(self, camera):
        if camera == 'fixed':
            return self.frame()
        if camera != 'wrist':
            raise ValueError('未知相机')
        with self.lock:
            frame = self.wrist_frames[-1] if self.wrist_frames else None
        if frame is None or time.monotonic() - frame['received'] > 4:
            raise Unavailable('腕部相机没有同步的 RGB-D 数据，请启动腕部相机')
        return frame

    def camera_to_base(self, camera, frame):
        if camera == 'wrist':
            timestamp = Time.from_msg(frame['stamp']).nanoseconds
            with self.lock:
                nearest = min(self.ee_poses, key=lambda item: abs(item[0] - timestamp), default=None)
            if self.wrist_handeye is None or nearest is None or abs(nearest[0] - timestamp) > 250_000_000:
                return None
            return nearest[1] @ self.wrist_handeye
        try:
            rotation, translation = self.transform(frame)
        except Unavailable:
            return None
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, translation
        return transform

    @staticmethod
    def rays(frame, pixels):
        k = frame['k']
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise Unavailable('相机内参不可用')
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        if frame['model'] == 'equidistant':
            rays = cv2.fisheye.undistortPoints(pixels, k, frame['d'])
        elif frame['model'] in ('plumb_bob', 'rational_polynomial', ''):
            rays = cv2.undistortPoints(pixels, k, frame['d'])
        else:
            raise Unavailable('当前相机的畸变模型暂不支持')
        return np.column_stack((rays.reshape(-1, 2), np.ones(len(pixels))))

    def point(self, body):
        if body.get('source', 'rs') not in ('rs', 'vggt'):
            raise ValueError('未知定位深度源')
        frame = self.frame(body['frame'], allow_text_frame=body.get('text_frame') is True)
        camera = body.get('camera', frame.get('camera', 'fixed'))
        if camera not in CAMERA_ROLES or camera != frame.get('camera', camera):
            raise ValueError('定位相机与图像不一致')
        h, w = frame['depth'].shape
        box = body.get('box')
        if box is None:
            u, v = int(body['u']), int(body['v'])
            if not 0 <= u < w or not 0 <= v < h:
                raise ValueError('点位超出画面')
            box = [max(0, u - 10), max(0, v - 10), min(w - 1, u + 11), min(h - 1, v + 11)]
        if not isinstance(box, list) or len(box) != 4 or any(type(value) is not int for value in box):
            raise ValueError('框选坐标无效')
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 < w and 0 <= y0 < y1 < h):
            raise ValueError('框选超出画面或面积过小')
        transform = self.camera_to_base(camera, frame)
        if transform is None:
            raise Unavailable(f'{camera} 相机到 {BASE_FRAME} 的变换不可用')
        model = None
        error = None
        try:
            scales = json.loads((PACKAGE_DIR / 'vision' / 'vggt_scale.json').read_text())
            depth, status, _ = self.model_depth_mm(frame, float(scales[camera]))
            if depth is None:
                error = f'VGGT 深度不可用（{status or "无状态"}）'
            else:
                model = region_point(frame, box, depth, transform, 'vggt')
        except Unavailable as exc:
            error = str(exc)
        sensor = region_point(frame, box, sensor_depth_z16(frame).astype(np.float32) * 0.1,
                              transform, 'rs')
        distance = round(float(np.linalg.norm(np.subtract(model['xyz'], sensor['xyz']))) * 1000, 1) if model and sensor else None
        with self.lock:
            if all(item['id'] != frame['id'] for item in self.selected_frames):
                self.selected_frames.append(frame)
        coordinates = {'rs': sensor, 'vggt': model, 'delta_mm': distance, 'model_error': error}
        primary = model if body.get('source') == 'vggt' else sensor
        if primary is not None:
            coordinates_mm = [value * 1000 for value in primary['xyz']]
            self.add_log(
                f'{camera} 框选定位 {body.get("source", "rs")} · 基座 XYZ '
                f'{coordinates_mm[0]:.1f}, {coordinates_mm[1]:.1f}, {coordinates_mm[2]:.1f} mm')
        return {**(primary or {}), 'coordinates': coordinates, 'camera': camera, 'box': box,
                'image_frame': frame['id']}

    def locate_text(self, phrase, source='rs', camera='fixed',
                    box_threshold=0.30, text_threshold=0.25,
                    frame=None, include_model_depth=True, return_masks=False):
        if not isinstance(phrase, str) or not 0 < len(phrase.strip()) <= 200:
            raise ValueError('请输入 1–200 字符的目标描述')
        if source not in ('rs', 'vggt'):
            raise ValueError('未知定位深度源')
        if camera not in CAMERA_ROLES:
            raise ValueError('未知定位相机')
        frame = frame or self.camera_frame(camera)
        if frame.get('camera') != camera:
            raise ValueError('定位图像与指定相机不一致')
        self.add_log(f'{camera} 相机开始文本定位：{phrase.strip()}')
        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.setsockopt(zmq.SNDTIMEO, 1500)
            socket.setsockopt(zmq.RCVTIMEO, 18000)
            socket.connect(DETECTOR_ADDRESS)
            try:
                socket.send_json({
                    'command': 'locate_text',
                    'phrase': phrase.strip(),
                    'box_threshold': float(box_threshold),
                    'text_threshold': float(text_threshold),
                    'return_masks': return_masks,
                    'color': base64.b64encode(frame['jpeg']).decode('ascii'),
                })
            except zmq.Again as exc:
                self.add_log('文本定位服务未响应', 'WARN')
                raise Unavailable('GroundingDINO 服务离线，请启动服务') from exc
            try:
                result = socket.recv_json()
            except zmq.Again as exc:
                self.add_log('文本定位等待超时', 'ERROR')
                raise Unavailable('GroundingDINO 响应超时，请稍后重试') from exc
        if not isinstance(result, dict) or result.get('status') != 'OK':
            self.get_logger().warning(f'Text localization failed: {result!r}')
            raise Unavailable('文本定位失败，请确认 GroundingDINO 已用新版感知代码启动')

        width = frame['depth'].shape[1]
        height = frame['depth'].shape[0]
        detections = []
        for item in result['detections']:
            box = np.asarray(item['box'], dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all():
                continue
            x0, y0, x1, y1 = np.clip(np.rint(box), [0, 0, 0, 0], [width - 1, height - 1] * 2).astype(int).tolist()
            if x1 <= x0 or y1 <= y0:
                continue
            u, v = (x0 + x1) // 2, (y0 + y1) // 2
            detections.append({'label': item['label'], 'box': [x0, y0, x1 - x0, y1 - y0],
                               'u': u, 'v': v, 'point': None})
            if return_masks:
                detections[-1]['mask'] = item.get('mask')
        detections.sort(key=lambda item: (item['u'], item['v']))
        position_error = None
        if detections and not return_masks:
            try:
                transform = self.camera_to_base(camera, frame)
                if transform is None:
                    raise Unavailable(f'相机到 {BASE_FRAME} 的变换不可用')
            except Unavailable as exc:
                position_error = str(exc)
                transform = None
            sensor_depth = sensor_depth_z16(frame).astype(np.float32) * 0.1
            if include_model_depth:
                try:
                    model_depth = self.localization_model_depth(frame, camera)
                    model_error = None
                except Unavailable as exc:
                    model_depth, model_error = None, str(exc)
            else:
                model_depth, model_error = None, None
            for item in detections:
                x, y, w, h = item['box']
                box = [x, y, x + w, y + h]
                sensor = region_point(frame, box, sensor_depth, transform, 'rs') if transform is not None else None
                model = region_point(frame, box, model_depth, transform, 'vggt') if model_depth is not None and transform is not None else None
                delta = (round(float(np.linalg.norm(np.subtract(model['xyz'], sensor['xyz']))) * 1000, 1)
                         if model and sensor else None)
                item['coordinates'] = {'rs': sensor, 'vggt': model, 'delta_mm': delta,
                                       'model_error': model_error}
                item['point'] = item['coordinates'][source]
                item['point_source'] = source
        for number, item in enumerate(detections, 1):
            item['number'] = number
        with self.lock:
            self.text_frames.append(frame)
        self.add_log(f'{camera} 文本定位完成，检出 {len(detections)} 个目标')
        return {'id': frame['id'], 'camera': camera, 'width': width, 'height': height,
                'jpeg': '/frame/' + frame['id'], 'targets': detections,
                'position_error': position_error}

    @staticmethod
    def cloud(frame, depth_mm, transform, diagnostic):
        height, width = depth_mm.shape
        stride = max(1, int(np.sqrt(height * width / 12000)))
        v, u = np.mgrid[0:height:stride, 0:width:stride]
        depth = depth_mm[v, u]
        upper_mm = 8000 if diagnostic else 2500
        mask = np.isfinite(depth) & (depth > 50) & (depth < upper_mm)
        k = frame['k']
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise Unavailable('相机内参不可用')
        z = depth[mask] * 0.001
        x = (u[mask] - k[0, 2]) / k[0, 0] * z
        y = (v[mask] - k[1, 2]) / k[1, 1] * z
        camera_points = np.stack((x, y, z), axis=1).round(4)
        colors = frame['bgr'][v, u][mask][:, ::-1]
        if transform is None:
            display_points, display_frame = camera_points, frame['source']
        else:
            # The reference snapshot rounds the mm transform to two decimals before display.
            rounded = transform_in_mm(transform).round(2)
            display_points = camera_points @ rounded[:3, :3].T + rounded[:3, 3] / 1000
            display_frame = BASE_FRAME
        return {'frame': display_frame, 'camera_frame': frame['source'],
                'points': display_points.tolist(), 'camera_points': camera_points.tolist(),
                'colors': colors.tolist()}

    def capture_multi(self, options):
        selected = options.get('cams')
        if not isinstance(selected, list) or not selected or any(cam not in CAMERA_ROLES for cam in selected):
            raise ValueError('至少选择一个相机')
        cameras = [camera for camera in CAMERA_ROLES if camera in selected]
        stride = int(options.get('stride', 1))
        low = float(options.get('z_min_m', 0.1))
        high = float(options.get('z_max_m', 2.5))
        if stride < 1 or not (np.isfinite(low) and np.isfinite(high) and 0 <= low < high):
            raise ValueError('步长或深度范围无效')
        frames = [self.camera_frame(camera) for camera in cameras]
        transforms = [self.camera_to_base(camera, frame) for camera, frame in zip(cameras, frames)]
        views = [{'image_b64': vggt_image(frame['bgr']),
                  'sensor_depth_b64': base64.b64encode(sensor_depth_z16(frame).tobytes()).decode('ascii'),
                  'sensor_depth_scale': 0.1} for frame in frames]
        result = vggt_request({'command': 'perceive_multi', 'views': views, 'stride': stride,
                               'z_min_m': low, 'z_max_m': high})
        if result.get('status') != 'OK' or not result.get('points'):
            raise Unavailable(result.get('error') or '该深度范围内没有重建点，请调整范围')
        view_frames = {camera: transform_in_mm(transform).round(2).tolist()
                       for camera, transform in zip(cameras, transforms) if transform is not None}
        candidates = {i: transform_in_mm(transform @ np.linalg.inv(pose))
                      for i, (transform, pose) in enumerate(zip(transforms, result['cam_poses']))
                      if transform is not None}
        world_points = result['points']
        anchor = result['anchor']['view']
        world_to_base = consistency = base_view = None
        display_points = world_points
        if candidates:
            index = anchor if anchor in candidates else next(iter(candidates))
            chosen = candidates[index]
            world_to_base = chosen.round(3)
            base_view = cameras[index]
            consistency = round(max(float(np.linalg.norm(other[:3, 3] - chosen[:3, 3]))
                                    for other in candidates.values()), 1)
            display_points = (np.asarray(world_points) @ world_to_base[:3, :3].T +
                              world_to_base[:3, 3] / 1000).tolist()
        response = {'points': display_points, 'world_points': world_points, 'colors': result['colors'],
                    'frame': BASE_FRAME if candidates else 'vggt_world', 'cams': cameras,
                    'view_frames': view_frames, 'anchor': result['anchor'], 'base_view': base_view,
                    'consistency_mm': consistency, 'stride': stride, 'z_min_m': low, 'z_max_m': high}
        with self.lock:
            self.multi_result = response
        return response

    def record_cloud_click(self, body):
        xyz = body.get('xyz')
        frame = body.get('frame')
        view = body.get('view')
        if (not isinstance(xyz, list) or len(xyz) != 3 or not all(
                type(value) in (float, int) and np.isfinite(float(value)) for value in xyz)
                or view not in (*CAMERA_ROLES, 'multi') or not isinstance(frame, str)):
            raise ValueError('点云坐标无效')
        with self.lock:
            self.cloud_clicks.append({'id': len(self.cloud_clicks) + 1, 'time': time.strftime('%H:%M:%S'),
                                      'xyz_mm': [v * 1000 for v in xyz], 'frame': frame, 'view': view})
            return {'count': len(self.cloud_clicks)}

    def detection(self, target='cup'):
        if target not in ('cup', 'chips'):
            raise ValueError('未知抓取目标')
        detected = self.cup if target == 'cup' else self.chips
        target_label = '杯子' if target == 'cup' else '薯片'
        if not detected or time.monotonic() - detected[0] > 30:
            raise Unavailable(f'正在等待{target_label}定位和分割数据')
        msg = detected[1]
        frame_id = stamp_key(msg.header.stamp)
        with self.lock:
            masks = self.masks if target == 'cup' else self.chips_masks
            scan_entry = self.cup_scan if target == 'cup' else self.chips_scan
            scan = scan_entry[1] if scan_entry else None
        if (not scan or scan.get('state') != 'detected' or
                scan.get('image_frame') != frame_id):
            raise Unavailable(f'正在等待本次{target_label}识别对应的最新位姿')
        image = next((mask for mask in reversed(masks)
                      if stamp_key(mask.header.stamp) == frame_id), None)
        if image is None:
            raise Unavailable(f'{target_label}定位和分割帧尚未对齐，请重试')
        frame = self.frame(frame_id)
        if msg.header.frame_id != BASE_FRAME:
            raise Unavailable('检测坐标系与机械臂基座不一致')
        mono = self.bridge.imgmsg_to_cv2(image, 'mono8')
        if mono.shape != frame['depth'].shape:
            raise Unavailable('掩码和画面尺寸不一致')
        x, y, w, h = cv2.boundingRect(mono)
        if not w or not h:
            raise Unavailable('当前帧没有有效分割区域')
        p = msg.pose.position
        r, t = self.transform(frame)
        camera_point = r.T @ (np.array([p.x, p.y, p.z]) - t)
        if camera_point[2] <= 0:
            raise Unavailable('抓取点位于相机视野外')
        args = (camera_point.reshape(1, 1, 3), np.zeros(3), np.zeros(3),
                frame['k'], frame['d'])
        projector = cv2.fisheye.projectPoints if frame['model'] == 'equidistant' else cv2.projectPoints
        uv, _ = projector(*args)
        u, v = uv.reshape(2)
        if not (0 <= u < mono.shape[1] and 0 <= v < mono.shape[0]):
            raise Unavailable('抓取点投影超出画面')
        return {'id': frame_id, 'width': mono.shape[1], 'height': mono.shape[0],
                'box': [x, y, w, h],
                'mask': base64.b64encode(encode_image(mono, '.png')).decode('ascii'),
                'jpeg': '/frame/' + frame_id, 'point': {
                    'u': float(u), 'v': float(v), 'xyz': [p.x, p.y, p.z],
                    'frame': BASE_FRAME, 'image_frame': frame_id}}

    def status(self):
        now = time.monotonic()
        cameras = {}
        for role in CAMERA_ROLES:
            try:
                frame = self.camera_frame(role)
                if now - frame['received'] > 2:
                    raise Unavailable('相机帧已过期')
                cameras[role] = {'id': frame['id'], 'camera': role,
                                 'width': frame['depth'].shape[1],
                                 'height': frame['depth'].shape[0],
                                 'jpeg': '/frame/' + frame['id']}
            except Unavailable:
                cameras[role] = None
        nodes = {name for name, _ in self.get_node_names_and_namespaces()}
        joint_state = self.joints
        pose = self.pose
        cup = self.cup
        with self.lock:
            pickplace = json.loads(json.dumps(self.pickplace_state))
            cup_task = self.cup_task
            chips_task = self.chips_task
            crucible_task = self.crucible_task
            cup_start_requested = self.cup_start_requested
            chips_start_requested = self.chips_start_requested
            crucible_start_requested = self.crucible_start_requested
            cup_scan = self.cup_scan
            chips_scan = self.chips_scan
            crucible_scan = self.crucible_scan
            crucible_localization = json.loads(json.dumps(self.crucible_localization))
        cup_state = cup_task[1] if cup_task and now - cup_task[0] < 2 else None
        chips_state = chips_task[1] if chips_task and now - chips_task[0] < 2 else None
        crucible_state = (crucible_task[1]
                          if crucible_task and now - crucible_task[0] < 2 else None)
        cup_active = cup_start_requested or (
            (cup_state['phase'] not in ('WAIT_POSES', 'DONE', 'FAILED')) if cup_state
            else 'cup_grasp_executor' in nodes)
        chips_active = chips_start_requested or (
            (chips_state['phase'] not in ('WAIT_POSES', 'DONE', 'FAILED')) if chips_state
            else 'chips_grasp_executor' in nodes)
        crucible_active = crucible_start_requested or (
            (crucible_state['phase'] not in ('WAIT_POSES', 'DONE', 'FAILED'))
            if crucible_state else 'crucible_grasp_executor' in nodes)
        cup_scan_state = cup_scan[1] if cup_scan and now - cup_scan[0] < 120 else None
        chips_scan_state = chips_scan[1] if chips_scan and now - chips_scan[0] < 120 else None
        crucible_scan_state = (crucible_scan[1]
                               if crucible_scan and now - crucible_scan[0] < 600
                               else None)
        chips_object = self.chips_config['object']
        chips_grasp = self.chips_config['grasp']
        state = {'camera': cameras['fixed'], 'cameras': cameras,
                'detection': bool((cup and now - cup[0] < 30) or
                                  (self.chips and now - self.chips[0] < 30) or
                                  crucible_scan_state),
                'arm': bool(joint_state and now - joint_state[0] < 2),
                'moveit': self.planner.service_is_ready(), 'gripper': self.hand.server_is_ready(),
                'gripper_move': self.hand_move.server_is_ready(),
                'task_active': (cup_active or chips_active or crucible_active or
                                crucible_localization.get('state') in
                                ('observing', 'starting', 'refined')),
                'cup_task': cup_state,
                'chips_task': chips_state,
                'crucible_task': crucible_state,
                'cup_reset_ready': self.cup_reset.service_is_ready(),
                'chips_reset_ready': self.chips_reset.service_is_ready(),
                'crucible_reset_ready': self.crucible_reset.service_is_ready(),
                'chips_scan_ready': self.chips_scan_client.service_is_ready(),
                'crucible_executor_ready': (
                    self.crucible_start.service_is_ready() and
                    self.crucible_parameters.service_is_ready() and
                    self.crucible_pose_parameters.service_is_ready()),
                'emergency_stop_latched': self.emergency_stop_latched,
                'emergency_stop_ready': self.emergency_stop_client.service_is_ready(),
                'cup_scan': cup_scan_state,
                'chips_scan': chips_scan_state,
                'crucible_scan': crucible_scan_state,
                'crucible_vision_mode': self.crucible_vision_mode,
                'crucible_localization': crucible_localization,
                'cup_defaults': {
                    'height_mm': float(self.cup_config['height_m']) * 1000,
                    'diameter_mm': float(self.cup_config['diameter_m']) * 1000,
                    'orientation_xyzw': self.cup_config['grasp_orientation_xyzw'],
                    'pregrasp_height_mm': float(self.cup_config['pregrasp_height_m']) * 1000,
                    'lift_height_mm': float(self.cup_config['lift_height_m']) * 1000,
                    'gripper_width_mm': float(self.cup_config['grasp_width_m']) * 1000,
                },
                'chips_defaults': {
                    'length_mm': round(float(chips_object['length_m']) * 1000, 1),
                    'width_mm': round(float(chips_object['width_m']) * 1000, 1),
                    'thickness_mm': round(float(chips_object['thickness_m']) * 1000, 1),
                    'gripper_width_mm': round(float(chips_grasp['opening_m']) * 1000, 1),
                    'pregrasp_distance_mm': round(
                        float(chips_grasp['pregrasp_distance_m']) * 1000, 1),
                    'lift_height_mm': round(float(chips_grasp['lift_height_m']) * 1000, 1),
                },
                'crucible_defaults': {
                    'sizes': {
                        name: {
                            'diameter_mm': round(float(size['diameter_m']) * 1000, 1),
                            'height_mm': round(float(size['height_m']) * 1000, 1),
                        }
                        for name, size in self.crucible_config['sizes'].items()
                    },
                    'gripper_force_raw': int(
                        self.crucible_config['grasp']['gripper']['force_raw']),
                    'direction_yaws_deg': list(
                        self.crucible_config['grasp']['yaw_angles_deg']),
                },
                'pickplace_active': pickplace.get('running', False),
                'pickplace': pickplace,
                'target_motion_active': self.target_motion_state.get('running', False),
                'orientation_planner': (self.cartesian_planner.service_is_ready()
                                        and self.forward_kinematics.service_is_ready()),
                'target_motion': json.loads(json.dumps(self.target_motion_state)),
                'joints': joint_state[1] if joint_state and now - joint_state[0] < 2 else {},
                'recovery_available': self.recovery_joint_positions is not None,
                'tcp': {'xyz': pose[1], 'frame': pose[2]} if pose and now - pose[0] < 2 else None}
        current = {key: bool(state[key]) for key in ('camera', 'detection', 'arm', 'moveit', 'gripper')}
        if self.tcp_config and pose and now - pose[0] < 2:
            try:
                flange_xyz, flange_quaternion = self.current_flange_pose()
                tcp_translation = np.asarray(self.tcp_config['translation_m'], dtype=float)
                tcp_orientation = np.asarray(self.tcp_config['quaternion_xyzw'], dtype=float)
                tcp_xyz = flange_xyz + rotation_matrix(flange_quaternion) @ tcp_translation
                tcp_quaternion = np.asarray(self.quaternion_product(
                    flange_quaternion.tolist(), tcp_orientation.tolist()), dtype=float)
                tcp_quaternion /= np.linalg.norm(tcp_quaternion)
                state['tcp_target'] = {
                    'xyz': tcp_xyz.tolist(), 'orientation_xyzw': tcp_quaternion.tolist(),
                    'frame': BASE_FRAME,
                }
            except (Unavailable, ValueError, TypeError):
                state['tcp_target'] = None
        else:
            state['tcp_target'] = None
        if current != self.last_status:
            if self.last_status is not None:
                for name, key in [('固定相机', 'camera'), ('杯子感知', 'detection'),
                                  ('FR3', 'arm'), ('MoveIt', 'moveit'), ('Robotiq', 'gripper')]:
                    if current[key] != self.last_status[key]:
                        self.add_log(f'{name}状态变为{"在线" if current[key] else "离线"}',
                                     'INFO' if current[key] else 'WARN')
            self.last_status = current
        return state

    def request_cup_scan(self, target='cup'):
        if target not in ('cup', 'chips'):
            raise ValueError('未知抓取目标')
        target_label = '杯子' if target == 'cup' else '薯片'
        status = self.status()
        if status['task_active'] or status['pickplace_active']:
            raise Unavailable('抓取任务进行中，不能重新扫描')
        task_key = 'chips_task' if target == 'chips' else 'cup_task'
        task_state = status.get(task_key)
        if task_state and task_state.get('phase') in ('DONE', 'FAILED'):
            if status['emergency_stop_latched']:
                raise Unavailable('急停期间不能重新开始识别')
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                task_state = self.status().get(task_key)
                if task_state and task_state.get('phase') == 'WAIT_POSES':
                    break
                time.sleep(0.05)
            else:
                raise Unavailable(f'{target_label}执行器仍在清理上次任务，请稍后重试')
        if not status['camera']:
            raise Unavailable('固定相机没有新鲜 RGB-D 画面')
        scan_client = self.cup_scan_client if target == 'cup' else self.chips_scan_client
        if not scan_client.service_is_ready():
            raise Unavailable(f'{target_label}检测服务尚未就绪')
        future = scan_client.call_async(Trigger.Request())
        response = self.wait(future, 4)
        if not response.success:
            raise Unavailable(response.message)
        try:
            request_id = int(response.message)
        except ValueError as exc:
            raise Unavailable(f'{target_label}检测服务返回了无效请求编号') from exc
        self.add_log(f'收到手动识别{target_label}请求')
        return {'request_id': request_id, 'state': 'queued',
                'message': f'已请求下一帧固定相机画面进行{target_label}检测'}

    def _locate_crucible_candidates(self, candidates, frame, base_from_camera=None):
        if not candidates:
            return [], []
        if base_from_camera is None:
            if frame.get('camera') == 'wrist':
                base_from_camera = self.camera_to_base('wrist', frame)
                if base_from_camera is None:
                    raise Unavailable('腕部相机图像时间戳缺少有效的手眼变换')
            else:
                rotation, translation = self.transform(frame)
                base_from_camera = np.eye(4)
                base_from_camera[:3, :3] = rotation
                base_from_camera[:3, 3] = translation
        rotation = np.asarray(base_from_camera[:3, :3], dtype=float)
        translation = np.asarray(base_from_camera[:3, 3], dtype=float)
        camera = (frame['k'], frame['d'], frame['model'], rotation, translation)
        depth = frame['depth']
        detection = self.crucible_config['detection']
        foreground = np.zeros(depth.shape, dtype=bool)
        instances = []
        unresolved = []
        for item in candidates:
            number = item['number']
            x, y, width, height = item['box']
            region = depth[y:y + height, x:x + width]
            valid = region[np.isfinite(region) & (region > 0.05) & (region < 2.0)]
            if valid.size >= 20:
                scale = float(np.median(valid))
                diagonal = scale * math.hypot(width / frame['k'][0, 0],
                                              height / frame['k'][1, 1])
                if not detection['min_projected_diagonal_m'] <= diagonal <= detection['max_projected_diagonal_m']:
                    self.add_log(f'坩埚候选 #{number} 排除，投影对角线 {diagonal * 1000:.1f} mm')
                    continue
            encoded = item.get('mask')
            mono = (cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8),
                                 cv2.IMREAD_GRAYSCALE) if encoded else None)
            if mono is None or mono.shape != depth.shape:
                unresolved.append(number)
                self.add_log(f'坩埚候选 #{number} 分割点不足', 'WARN')
                continue
            x0, y0, box_width, box_height = item['box']
            box_mask = np.zeros(depth.shape, dtype=np.uint8)
            box_mask[y0:y0 + box_height, x0:x0 + box_width] = (
                mono[y0:y0 + box_height, x0:x0 + box_width] > 0)
            if np.count_nonzero(box_mask) < 45:
                unresolved.append(number)
                self.add_log(f'坩埚候选 #{number} 分割点不足', 'WARN')
                continue
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
                box_mask, connectivity=8)
            if component_count > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = labels == largest
            else:
                mask = box_mask.astype(bool)
            if mask.sum() < 45:
                unresolved.append(number)
                continue
            foreground |= mask
            instances.append((item, mask))
        if not instances:
            return [], unresolved
        plane = table_plane(depth, foreground, *camera,
                            seed_z=float(self.crucible_config['grasp']['table_z_hint_m']))
        accepted = []
        for item, mask in instances:
            try:
                geometry = crucible_geometry(mask_points(depth, mask, *camera), plane,
                                             self.crucible_config['sizes'])
            except ValueError as exc:
                self.add_log(f"坩埚候选 #{item['number']} 排除 · {exc}", 'WARN')
                if isinstance(exc, UncertainCrucible):
                    unresolved.append(item['number'])
                continue
            point = {'u': item['u'], 'v': item['v'], 'xyz': geometry['xyz'],
                     'frame': BASE_FRAME, 'image_frame': frame['id']}
            label = '小坩埚' if geometry['size'] == 'small' else '大坩埚'
            self.add_log(
                f"坩埚候选 #{item['number']} · {label} · "
                f"拟合直径 {geometry['radius_m'] * 2000:.1f} mm · "
                f"实测高度 {geometry['measured_height_m'] * 1000:.1f} mm · "
                f"桌面 Z {geometry['table_z'] * 1000:.1f} mm")
            accepted.append({**{key: value for key, value in item.items() if key != 'mask'},
                             'point': point, 'coordinates': {'rs': point},
                             'geometry': geometry, 'label': label})
        for number, item in enumerate(accepted, 1):
            item['number'] = number
        return accepted, unresolved

    def _detect_crucibles_in_frame(self, frame):
        detection = self.crucible_config['detection']
        try:
            camera = frame.get('camera', 'fixed')
            crucible_result = self.locate_text(
                detection['prompt'], 'rs', camera,
                detection['box_threshold'], detection['text_threshold'],
                frame=frame, include_model_depth=False, return_masks=True)
            cup_result = self.locate_text(
                detection['fallback_prompt'], 'rs', camera,
                detection['fallback_box_threshold'],
                detection['fallback_text_threshold'],
                frame=frame, include_model_depth=False, return_masks=True)
            result = {**crucible_result, 'targets': []}
            candidates = []
            for item in crucible_result.get('targets', []) + cup_result.get('targets', []):
                box = item['box']
                x, y, width, height = box
                duplicate = False
                for previous in candidates:
                    px, py, pwidth, pheight = previous['box']
                    left, top = max(x, px), max(y, py)
                    right = min(x + width, px + pwidth)
                    bottom = min(y + height, py + pheight)
                    intersection = max(0, right - left) * max(0, bottom - top)
                    union = width * height + pwidth * pheight - intersection
                    if union and intersection / union >= 0.35:
                        duplicate = True
                        break
                if not duplicate:
                    candidates.append(item)
            candidates.sort(key=lambda item: (item['u'], item['v']))
            for number, item in enumerate(candidates, 1):
                item['number'] = number
            result['targets'], result['unresolved'] = self._locate_crucible_candidates(
                candidates, frame)
        except Unavailable:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise Unavailable(f'坩埚识别失败：{exc}') from exc
        count = len(result.get('targets', []))
        self.add_log(f'{frame.get("camera", "fixed")} 相机坩埚识别完成，发现 {count} 个候选目标')
        return {
            **result,
            'target': 'crucible',
            'message': f'已识别 {count} 个坩埚候选，请按序号选择目标',
        }

    def scan_crucibles(self):
        status = self.status()
        if status['task_active'] or status['pickplace_active']:
            raise Unavailable('当前有抓取任务正在执行，不能识别坩埚')
        if not status['camera']:
            raise Unavailable('固定相机没有新鲜 RGB-D 画面')
        with self.lock:
            self.crucible_scan = None
            self.crucible_localization = {
                'mode': self.crucible_vision_mode,
                'state': 'coarse',
                'objects': [],
                'error': None,
            }
        result = self._detect_crucibles_in_frame(self.camera_frame('fixed'))
        with self.lock:
            self.crucible_scan = (time.monotonic(), result)
            self.crucible_localization = {
                'mode': self.crucible_vision_mode,
                'state': 'coarse', 'objects': [], 'error': None,
                'fixed_frame': result['id'],
            }
        return result

    def _observation_scene(self, detections, target_number):
        sizes = self.crucible_config['sizes']
        geometries = []
        for item in detections:
            geometry = item['geometry']
            size = sizes[geometry['size']]
            height = max(float(size['height_m']),
                         float(geometry['measured_height_m']))
            radius = max(float(size['diameter_m']) * 0.5,
                         float(geometry['radius_m']))
            center = [float(geometry['xyz'][0]), float(geometry['xyz'][1]),
                      float(geometry['table_z']) + height * 0.5]
            geometries.append((item['number'], center, radius, height))

        table_z = float(np.median([
            item['geometry']['table_z'] for item in detections]))
        table = CollisionObject()
        table.header.frame_id = BASE_FRAME
        table.id = 'work_table_top'
        table.operation = CollisionObject.ADD
        table_shape = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[1.5, 1.0, 0.06])
        table_pose = PoseStamped().pose
        table_pose.position.z = table_z - 0.03
        table_pose.orientation.w = 1.0
        table.primitives = [table_shape]
        table.primitive_poses = [table_pose]

        world_objects = [table]
        obstacle_index = 0
        for number, center, radius, height in geometries:
            collision = CollisionObject()
            collision.header.frame_id = BASE_FRAME
            if number == target_number:
                collision.id = 'selected_crucible'
            else:
                collision.id = f'crucible_obstacle_{obstacle_index}'
                obstacle_index += 1
            collision.operation = CollisionObject.ADD
            cylinder = SolidPrimitive(
                type=SolidPrimitive.CYLINDER, dimensions=[height, radius])
            pose = PoseStamped().pose
            pose.position.x, pose.position.y, pose.position.z = center
            pose.orientation.w = 1.0
            collision.primitives = [cylinder]
            collision.primitive_poses = [pose]
            world_objects.append(collision)

        attached = AttachedCollisionObject()
        attached.link_name = self.moveit_config.get('attachment_link', 'fr3_link8')
        configured_touch_links = self.moveit_config.get('touch_links', attached.link_name)
        attached.touch_links = ([link.strip() for link in configured_touch_links.split(',')
                                 if link.strip()] if isinstance(configured_touch_links, str)
                                else list(configured_touch_links))
        proxy = CollisionObject()
        proxy.header.frame_id = attached.link_name
        proxy.id = 'crucible_gripper_proxy'
        proxy.operation = CollisionObject.ADD
        tcp = self.tcp_config
        tcp_q = np.asarray(tcp['quaternion_xyzw'], dtype=float)
        tcp_t = np.asarray(tcp['translation_m'], dtype=float)
        rotation = rotation_matrix(tcp_q)
        open_width = float(self.gripper_config['maximum_width'])
        for box in self.crucible_config['grasp']['gripper_collision_boxes_tcp']:
            shape = SolidPrimitive(type=SolidPrimitive.BOX,
                                   dimensions=list(map(float, box['size_m'])))
            pose = PoseStamped().pose
            local_center = np.asarray(box['center_m'], dtype=float).copy()
            if abs(local_center[1]) > 1e-9:
                local_center[1] = math.copysign(
                    open_width * 0.5 + float(box['size_m'][1]) * 0.5,
                    local_center[1])
            center = tcp_t + rotation @ local_center
            pose.position.x, pose.position.y, pose.position.z = center.tolist()
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
                tcp_q.tolist())
            proxy.primitives.append(shape)
            proxy.primitive_poses.append(pose)
        attached.object = proxy

        query = GetPlanningScene.Request()
        query.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        scene = self.wait(self.get_planning_scene.call_async(query), 4).scene
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        desired_world = {item.id for item in world_objects}
        for item in scene.world.collision_objects:
            if (item.id in {'work_table_top', 'selected_crucible',
                            'crucible_gripper_proxy'} or
                    item.id.startswith('crucible_obstacle_')) and item.id not in desired_world:
                removed = CollisionObject()
                removed.id = item.id
                removed.operation = CollisionObject.REMOVE
                request.scene.world.collision_objects.append(removed)
        request.scene.world.collision_objects.extend(world_objects)
        for item in scene.robot_state.attached_collision_objects:
            if item.object.id in {'selected_crucible', 'crucible_gripper_proxy'}:
                removed = AttachedCollisionObject()
                removed.link_name = item.link_name
                removed.object.id = item.object.id
                removed.object.operation = CollisionObject.REMOVE
                request.scene.robot_state.attached_collision_objects.append(removed)
        request.scene.robot_state.attached_collision_objects.append(attached)
        response = self.wait(self.apply_planning_scene.call_async(request), 4)
        if not response.success:
            raise Unavailable('MoveIt未能建立腕部观察位姿的坩埚碰撞场景')
        return geometries, table_z

    def _clear_observation_scene(self):
        if not (self.apply_planning_scene.service_is_ready() and
                self.get_planning_scene.service_is_ready()):
            raise Unavailable('无法确认腕部观察碰撞场景已清理')
        query = GetPlanningScene.Request()
        query.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_NAMES |
            PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)
        scene = self.wait(self.get_planning_scene.call_async(query), 4).scene
        temporary_ids = {'work_table_top', 'selected_crucible'}
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        for item in scene.world.collision_objects:
            if item.id in temporary_ids or item.id.startswith('crucible_obstacle_'):
                removed = CollisionObject()
                removed.id = item.id
                removed.operation = CollisionObject.REMOVE
                request.scene.world.collision_objects.append(removed)
        for item in scene.robot_state.attached_collision_objects:
            if item.object.id == 'crucible_gripper_proxy':
                removed = AttachedCollisionObject()
                removed.link_name = item.link_name
                removed.object.id = item.object.id
                removed.object.operation = CollisionObject.REMOVE
                request.scene.robot_state.attached_collision_objects.append(removed)
        if request.scene.world.collision_objects or request.scene.robot_state.attached_collision_objects:
            response = self.wait(self.apply_planning_scene.call_async(request), 4)
            if not response.success:
                raise Unavailable('MoveIt未能清理腕部观察阶段的临时碰撞场景')

        verification = self.wait(self.get_planning_scene.call_async(query), 4).scene
        remaining_world = [
            item.id for item in verification.world.collision_objects
            if item.id in temporary_ids or item.id.startswith('crucible_obstacle_')]
        remaining_attached = [
            item.object.id for item in verification.robot_state.attached_collision_objects
            if item.object.id == 'crucible_gripper_proxy']
        if remaining_world or remaining_attached:
            raise Unavailable('腕部观察阶段的临时碰撞物仍残留在MoveIt场景中')

    def _execute_observation_trajectory(self, trajectory):
        with self.lock:
            if self.emergency_stop_latched:
                raise Unavailable('腕部观察移动前检测到软件急停锁定')
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        handle = self.wait(self.arm.send_goal_async(goal), 5)
        if not handle.accepted:
            raise Unavailable('机械臂控制器拒绝腕部观察位姿轨迹')
        with self.lock:
            self.active_arm_goal = handle
        duration = trajectory.points[-1].time_from_start
        timeout = max(15.0, duration.sec + duration.nanosec * 1e-9 + 10.0)
        try:
            result = self.wait(handle.get_result_async(), timeout)
        finally:
            with self.lock:
                self.active_arm_goal = None
        with self.lock:
            if self.emergency_stop_latched:
                raise Unavailable('腕部观察移动期间触发软件急停')
        if (result.status != GoalStatus.STATUS_SUCCEEDED or
                result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
            raise Unavailable('机械臂未能到达腕部观察位姿')

    def _move_to_crucible_observation(self, target_geometry, detections, target_number):
        if self.wrist_handeye is None:
            raise Unavailable('腕部相机手眼标定文件不可用')
        if (self.wrist_handeye.shape != (4, 4) or
                not np.isfinite(self.wrist_handeye).all() or
                not np.allclose(self.wrist_handeye[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6) or
                not np.allclose(self.wrist_handeye[:3, :3].T @
                                self.wrist_handeye[:3, :3], np.eye(3), atol=1e-4) or
                np.linalg.det(self.wrist_handeye[:3, :3]) < 0.999):
            raise Unavailable('腕部相机手眼矩阵格式或旋转正交性无效')
        if not (self.wrist_frames and self.apply_planning_scene.service_is_ready() and
                self.get_planning_scene.service_is_ready() and
                self.planner.service_is_ready() and self.arm.server_is_ready()):
            raise Unavailable('腕部RGB-D、MoveIt场景或机械臂接口未就绪')
        geometries, table_z = self._observation_scene(
            detections, int(target_number))
        status = self.status()
        if not status['arm']:
            raise Unavailable('腕部观察位姿规划需要新鲜的关节状态')
        joints = status['joints']
        start_state = RobotState(is_diff=True)
        start_state.joint_state.name = list(ARM_JOINTS)
        start_state.joint_state.position = [float(joints[name]) for name in ARM_JOINTS]

        tcp_q = np.asarray([1.0, 0.0, 0.0, 0.0])
        calibrated_tcp_q = np.asarray(self.tcp_config['quaternion_xyzw'], dtype=float)
        tcp_inverse = calibrated_tcp_q.copy()
        tcp_inverse[:3] *= -1
        flange_q = np.asarray(self.quaternion_product(
            tcp_q.tolist(), tcp_inverse.tolist()), dtype=float)
        flange_q /= np.linalg.norm(flange_q)
        clearance = float(self.crucible_config['grasp']['wrist_observation_clearance_m'])
        if not math.isfinite(clearance) or not 0.15 <= clearance <= 0.50:
            raise Unavailable('腕部观察安全高度配置必须在150–500 mm之间')
        highest = max(center[2] + height * 0.5
                      for _, center, _, height in geometries)
        observation_xyz = [float(target_geometry['xyz'][0]),
                           float(target_geometry['xyz'][1]),
                           max(highest, table_z) + clearance]
        trajectory, _, _ = self.plan_pickplace_target(
            np.asarray(observation_xyz) * 1000.0, flange_q, start_state, 0.10)
        latest = self.status()['joints']
        if any(abs(float(latest.get(name, math.nan)) - float(joints[name])) > 0.03
               for name in ARM_JOINTS):
            raise Unavailable('腕部观察位姿规划期间机械臂状态变化，请停稳后重试')
        self.add_log('双相机定位：MoveIt已检查桌面、目标坩埚、邻锅及夹爪代理，开始移动到安全观察位姿')
        self._execute_observation_trajectory(trajectory)
        settled_after = time.monotonic()
        deadline = settled_after + 4.0
        frame = None
        while time.monotonic() < deadline:
            time.sleep(0.35)
            with self.lock:
                candidates = [item for item in self.wrist_frames
                              if item['received'] > settled_after]
            if candidates:
                frame = candidates[-1]
                break
        if frame is None:
            raise Unavailable('机械臂到位后没有收到新的腕部RGB-D帧')
        if self.camera_to_base('wrist', frame) is None:
            raise Unavailable('腕部RGB-D帧没有匹配的手眼变换和末端位姿')
        return frame

    def _refine_crucible_scan(self, scan_result, target_number):
        scan_result = copy.deepcopy(scan_result)
        coarse = scan_result.get('targets', [])
        selected = next((item for item in coarse if item.get('number') == target_number), None)
        if selected is None:
            raise Unavailable('固定相机全局结果中找不到所选坩埚')
        try:
            frame = self._move_to_crucible_observation(
                selected['geometry'], coarse, target_number)
            refined_result = self._detect_crucibles_in_frame(frame)
        finally:
            self._clear_observation_scene()
        local = refined_result.get('targets', [])
        if refined_result.get('unresolved'):
            raise Unavailable(
                '腕部相机附近存在定位不可靠的坩埚候选，停止下降：' +
                ', '.join(map(str, refined_result['unresolved'])))
        if not local:
            raise Unavailable('腕部相机没有可靠识别到目标坩埚')

        def distances_to(geometry):
            point = np.asarray(geometry['xyz'][:2], dtype=float)
            return sorted(
                ((float(np.linalg.norm(
                    np.asarray(item['geometry']['xyz'][:2], dtype=float) - point)), item)
                 for item in local), key=lambda entry: entry[0])

        nearest = distances_to(selected['geometry'])
        max_match = float(self.crucible_config['grasp']['wrist_match_max_distance_m'])
        ambiguity = float(
            self.crucible_config['grasp']['wrist_match_ambiguity_margin_m'])
        if (not math.isfinite(max_match) or max_match <= 0.0 or
                not math.isfinite(ambiguity) or ambiguity < 0.0):
            raise Unavailable('腕部相机目标关联距离配置无效')
        if nearest[0][0] > max_match:
            raise Unavailable(
                f'腕部相机目标匹配偏差过大：{nearest[0][0] * 1000:.1f} mm')
        if len(nearest) > 1 and nearest[1][0] - nearest[0][0] < ambiguity:
            raise Unavailable('腕部相机无法唯一匹配固定相机选中的坩埚')
        refined_target = nearest[0][1]
        coarse_target_distances = sorted(
            [(float(np.linalg.norm(
                np.asarray(item['geometry']['xyz'][:2], dtype=float) -
                np.asarray(refined_target['geometry']['xyz'][:2], dtype=float))), item)
             for item in coarse], key=lambda entry: entry[0])
        if (len(coarse_target_distances) > 1 and
                coarse_target_distances[1][0] - coarse_target_distances[0][0] < ambiguity):
            raise Unavailable('腕部目标对应多个固定相机候选，无法安全确认目标身份')
        if refined_target['geometry']['size'] != selected['geometry']['size']:
            raise Unavailable(
                '固定相机与腕部相机判断的坩埚型号不一致，停止抓取以避免使用错误尺寸')

        used_local = {id(refined_target)}
        updated = []
        localization = []
        for item in coarse:
            match_list = distances_to(item['geometry'])
            match = None
            if item['number'] == target_number:
                match = (nearest[0][0], refined_target)
            elif match_list and match_list[0][0] <= max_match:
                candidate = match_list[0][1]
                coarse_distances = sorted(
                    [(float(np.linalg.norm(
                        np.asarray(other['geometry']['xyz'][:2], dtype=float) -
                        np.asarray(candidate['geometry']['xyz'][:2], dtype=float))), other)
                     for other in coarse], key=lambda entry: entry[0])
                candidate_is_unique = (
                    len(match_list) == 1 or
                    match_list[1][0] - match_list[0][0] >= ambiguity)
                coarse_is_unique = (
                    len(coarse_distances) == 1 or
                    coarse_distances[1][0] - coarse_distances[0][0] >= ambiguity)
                if (candidate_is_unique and coarse_is_unique and
                        coarse_distances[0][1]['number'] == item['number'] and
                        id(candidate) not in used_local):
                    match = match_list[0]
            if match is not None:
                distance, candidate = match
                used_local.add(id(candidate))
                old_xyz = np.asarray(item['geometry']['xyz'], dtype=float)
                new_xyz = np.asarray(candidate['geometry']['xyz'], dtype=float)
                item['geometry'] = candidate['geometry']
                corrected_point = {
                    'u': item['u'], 'v': item['v'], 'xyz': new_xyz.tolist(),
                    'frame': BASE_FRAME, 'image_frame': scan_result['id'],
                }
                item['point'] = corrected_point
                item['coordinates'] = {'rs': corrected_point}
                item['label'] = candidate['label']
                localization.append({
                    'number': item['number'],
                    'coarse_xyz': old_xyz.tolist(),
                    'refined_xyz': new_xyz.tolist(),
                    'delta_xyz_mm': ((new_xyz - old_xyz) * 1000.0).tolist(),
                    'distance_mm': distance * 1000.0,
                    'camera': 'wrist',
                })
            updated.append(item)

        extra_obstacles = []
        for candidate in local:
            if id(candidate) in used_local:
                continue
            extra_obstacles.append(candidate['geometry'])
            localization.append({
                'number': None, 'coarse_xyz': None,
                'refined_xyz': candidate['geometry']['xyz'],
                'delta_xyz_mm': None, 'distance_mm': None, 'camera': 'wrist',
                'status': '腕部相机新增邻锅',
            })

        scan_result['targets'] = updated
        scan_result['refined_obstacles'] = extra_obstacles
        scan_result['unresolved'] = []
        scan_result['localization'] = localization
        scan_result['refined_frame'] = frame['id']
        with self.lock:
            self.crucible_scan = (time.monotonic(), scan_result)
            self.crucible_localization = {
                'mode': 'dual', 'state': 'refined', 'objects': localization,
                'error': None, 'fixed_frame': scan_result['id'],
                'wrist_frame': frame['id'],
            }
        self.add_log(
            f'双相机定位完成：腕部相机修正目标坩埚位置，关联并更新邻锅场景 '
            f'({len(updated)} 个障碍/目标)')
        return updated

    def _run_dual_crucible_localization(self, scan_result, target_number):
        with self.lock:
            self.crucible_localization = {
                'mode': 'dual', 'state': 'observing', 'objects': [], 'error': None,
            }
        try:
            return self._refine_crucible_scan(scan_result, target_number)
        except Exception as exc:
            with self.lock:
                self.crucible_localization = {
                    'mode': 'dual', 'state': 'failed', 'objects': [], 'error': str(exc),
                }
            self.add_log(f'腕部局部精定位失败，阻止坩埚下降：{exc}', 'ERROR')
            raise

    def start_crucible_task(self, body):
        if body.get('target') != 'crucible':
            raise ValueError('坩埚任务目标无效')
        if not self.crucible_config['grasp'].get('execution_enabled', False):
            raise Unavailable('坩埚抓取配置当前已禁用执行')
        task_mode = str(body.get('task_mode', '')).strip().lower()
        if task_mode not in ('pick', 'return', 'place'):
            raise ValueError('未知坩埚任务模式')
        if task_mode == 'place':
            point = body.get('placement_xyz')
            if (not isinstance(point, list) or len(point) != 3 or
                    not np.isfinite(np.asarray(point, dtype=float)).all()):
                raise ValueError('坩埚任务所需的目标坐标无效')
        sizes = self.crucible_config['sizes']
        target_number = body.get('target_number')
        if type(target_number) is not int or target_number < 1:
            raise ValueError('请从本次识别结果中选择一个坩埚序号')
        with self.lock:
            scan = self.crucible_scan
        maximum_scan_age = 60.0 if self.crucible_vision_mode == 'dual' else 600.0
        if not scan or time.monotonic() - scan[0] > maximum_scan_age:
            raise Unavailable('坩埚识别结果已过期，请重新识别')
        if body.get('image_frame') != scan[1]['id']:
            raise Unavailable('坩埚选择与当前识别帧不一致，请重新选择')
        if scan[1].get('unresolved'):
            raise Unavailable('有尺寸接近坩埚的候选未能可靠定位，请重新识别')
        detections = scan[1].get('targets', [])
        selected = next((item for item in detections
                         if item.get('number') == target_number), None)
        if selected is None:
            raise ValueError('所选坩埚序号不在当前识别结果中')
        if not self.pickplace_lock.acquire(blocking=False):
            raise Unavailable('另一个抓放任务正在执行')
        try:
            if not self.gripper_lock.acquire(blocking=False):
                raise Unavailable('夹爪正在处理其他请求')
            try:
                status = self.status()
                if status['task_active']:
                    raise Unavailable('已有抓取任务正在执行')
                if status.get('target_motion_active') or status.get('pickplace_active'):
                    raise Unavailable('机械臂正执行其他运动任务')
                if status['emergency_stop_latched']:
                    raise Unavailable('全局急停仍处于锁定状态')
                if not status['arm']:
                    raise Unavailable('等待新鲜的机械臂关节状态')
                if not (self.crucible_start.service_is_ready() and
                        self.crucible_parameters.service_is_ready() and
                        self.crucible_pose_parameters.service_is_ready()):
                    raise Unavailable('坩埚抓取执行器接口离线')
                if not status['moveit'] or not status['gripper'] or not status['gripper_move']:
                    raise Unavailable('MoveIt 或夹爪动作接口尚未就绪')
                if not status['crucible_executor_ready']:
                    raise Unavailable('坩埚抓取执行器尚未就绪')
                initial_pose, _ = self.current_flange_pose()
                if self.crucible_vision_mode == 'dual':
                    with self.lock:
                        self.crucible_localization = {
                            'mode': 'dual', 'state': 'starting', 'objects': [], 'error': None,
                        }
                    self._run_dual_crucible_localization(scan[1], target_number)
                    with self.lock:
                        scan = self.crucible_scan
                    detections = scan[1].get('targets', [])
                    selected = next((item for item in detections
                                     if item.get('number') == target_number), None)
                    if selected is None:
                        raise Unavailable('腕部精定位后未能保留所选目标')
                geometry = selected['geometry']
                size_name = geometry['size']
                if body.get('crucible_size') != size_name:
                    raise ValueError('所选坩埚型号与点云测量不符，请核对')
                size = sizes[size_name]
                grasp = self.crucible_config['grasp']
                gripper = grasp['gripper']
                object_xyz = np.asarray(geometry['xyz'], dtype=float)
                placement = (np.asarray(body['placement_xyz'], dtype=float)
                             if task_mode == 'place' else None)
                if (not np.isfinite(object_xyz).all() or
                        np.max(np.abs(object_xyz)) > 2.0):
                    raise ValueError('坩埚抓取坐标必须是有效的基座系米制坐标')
                if placement is not None and (
                        not np.isfinite(placement).all() or np.max(np.abs(placement)) > 2.0):
                    raise ValueError('坩埚放置坐标必须是有效的基座系米制坐标')

                height = float(size['height_m'])
                diameter = float(size['diameter_m'])
                margin = float(grasp['scene_obstacle_margin_m'])
                obstacles = []
                for item in detections:
                    if item['number'] == target_number:
                        continue
                    neighbor = item['geometry']
                    nominal_radius = float(sizes[neighbor['size']]['diameter_m']) * 0.5
                    nominal_height = float(neighbor['height_m'])
                    top = max(nominal_height, float(neighbor['measured_height_m']))
                    center = [*neighbor['xyz'][:2], neighbor['table_z'] + top * 0.5]
                    obstacles.append({
                        'xyz': center,
                        'height_m': top,
                        'radius_m': max(nominal_radius, neighbor['radius_m']),
                        'number': item['number'],
                        'collision_id': f'crucible_obstacle_{len(obstacles)}',
                    })
                for neighbor in scan[1].get('refined_obstacles', []):
                    nominal_radius = float(sizes[neighbor['size']]['diameter_m']) * 0.5
                    nominal_height = float(neighbor['height_m'])
                    top = max(nominal_height, float(neighbor['measured_height_m']))
                    center = [*neighbor['xyz'][:2], neighbor['table_z'] + top * 0.5]
                    obstacles.append({
                        'xyz': center,
                        'height_m': top,
                        'radius_m': max(nominal_radius, neighbor['radius_m']),
                        'number': None,
                        'collision_id': f'crucible_obstacle_{len(obstacles)}',
                    })

                parameters = {
                    'cup_height': height,
                    'cup_radius': diameter * 0.5,
                    'grasp_width': diameter - 0.001,
                    'gripper_max_effort': float(gripper['ros_contact_effort']),
                    'gripper_close_mode': gripper['mode'],
                    'require_object_contact_feedback': bool(
                        gripper['require_contact_feedback']),
                    'grasp_direction_yaws_deg': ','.join(
                        str(value) for value in grasp['yaw_angles_deg']),
                    'scene_obstacles_json': json.dumps(obstacles),
                    'scene_obstacle_margin_m': margin,
                    'full_cartesian_grasp_evaluation': True,
                    'gripper_collision_boxes_json': json.dumps(
                        grasp['gripper_collision_boxes_tcp']),
                    'minimum_grasp_clearance_m': float(
                        grasp['minimum_clearance_m']),
                    'cartesian_path_max_step_m': float(
                        grasp['cartesian_max_step_m']),
                    'cartesian_revolute_jump_threshold_rad': float(
                        grasp['revolute_jump_threshold_rad']),
                    'pregrasp_joint_tolerance_rad': float(
                        grasp['pregrasp_joint_tolerance_rad']),
                    'validated_path_start_tolerance_rad': float(
                        grasp['validated_path_start_tolerance_rad']),
                    'manual_pose_enabled': False,
                    'manual_pregrasp_height': float(grasp['pregrasp_distance_m']),
                    'manual_lift_height': float(grasp['lift_height_m']),
                    'return_to_start': task_mode in ('return', 'place'),
                    'return_joint_positions_json': (
                        json.dumps({name: float(status['joints'][name])
                                    for name in ARM_JOINTS})
                        if self.crucible_vision_mode == 'dual' and
                        task_mode in ('return', 'place') else ''),
                    'manual_place_enabled': task_mode == 'place',
                    'manual_place_x': float(placement[0]) if placement is not None else 0.0,
                    'manual_place_y': float(placement[1]) if placement is not None else 0.0,
                    'manual_place_z': float(placement[2]) if placement is not None else 0.0,
                }

                def set_parameters(client, values, label):
                    request = SetParameters.Request()
                    request.parameters = [
                        Parameter(name=name, value=value).to_parameter_msg()
                        for name, value in values.items()]
                    response = self.wait(client.call_async(request), 4)
                    failed = next((result for result in response.results
                                   if not result.successful), None)
                    if failed:
                        raise Unavailable(f'{label}未接受参数：{failed.reason}')

                set_parameters(self.crucible_pose_parameters, {
                    'cup_height': height,
                    'pregrasp_distance': float(grasp['pregrasp_distance_m']),
                    'grasp_height_offset': float(
                        size['grasp_height_above_table_m']) - height * 0.5,
                }, '坩埚位姿生成器')
                set_parameters(self.crucible_parameters, parameters, '坩埚抓取执行器')

                reset_deadline = time.monotonic() + 5.0
                while time.monotonic() < reset_deadline:
                    executor_state = self.status().get('crucible_task')
                    if executor_state and executor_state.get('phase') == 'WAIT_POSES':
                        break
                    time.sleep(0.05)
                else:
                    raise Unavailable('坩埚执行器仍在收尾上次任务，请稍后重试')

                pose = PoseStamped()
                pose.header.stamp = self.get_clock().now().to_msg()
                pose.header.frame_id = BASE_FRAME
                pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(
                    float, object_xyz)
                pose.pose.orientation.w = 1.0
                for _ in range(4):
                    self.crucible_pose_pub.publish(pose)
                    time.sleep(0.08)

                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    with self.lock:
                        task_entry = self.crucible_task
                        task_state = task_entry[1] if task_entry else None
                    if (task_state and task_state.get('phase') == 'WAIT_POSES' and
                            task_state.get('ready') and task_state.get('point')):
                        received = np.asarray(task_state['point'].get('xyz', []), dtype=float)
                        if received.shape == (3,) and np.allclose(
                                received, object_xyz, atol=1e-4):
                            break
                    time.sleep(0.05)
                else:
                    raise Unavailable('坩埚抓取位姿未能送达执行器，请查看节点状态')

                with self.lock:
                    self.recovery_joint_positions = {
                        name: float(status['joints'][name]) for name in ARM_JOINTS}
                    self.crucible_start_requested = True
                    self.crucible_run = {
                        'started': time.monotonic(),
                        'initial_pose': initial_pose.copy(),
                        'logged': False,
                    }
                response = self.wait(
                    self.crucible_start.call_async(Trigger.Request()), 4)
                if not response.success:
                    with self.lock:
                        self.crucible_start_requested = False
                        self.crucible_run = None
                    raise Unavailable(response.message)
                with self.lock:
                    if self.crucible_vision_mode == 'dual':
                        self.crucible_localization['state'] = 'grasping'
                self.add_log(
                    f'坩埚 #{target_number} {"小" if size_name == "small" else "大"}型号任务已启动 · '
                    f'候选方向 {len(grasp["yaw_angles_deg"])} 个 · '
                    f'密集场景障碍物 {len(obstacles)} 个')
                return {'message': response.message}
            except Exception as exc:
                with self.lock:
                    if self.crucible_localization.get('state') in (
                            'observing', 'starting', 'refined', 'grasping'):
                        self.crucible_localization.update({
                            'state': 'failed', 'error': str(exc)})
                raise
            finally:
                self.gripper_lock.release()
        finally:
            self.pickplace_lock.release()

    def reset_crucible_grasp(self):
        if not self.crucible_reset.service_is_ready():
            raise Unavailable('坩埚抓取复位接口离线')
        response = self.wait(self.crucible_reset.call_async(Trigger.Request()), 4)
        if not response.success:
            raise Unavailable(response.message)
        with self.lock:
            self.crucible_run = None
            self.crucible_start_requested = False
            self.crucible_scan = None
            self.crucible_localization = {
                'mode': self.crucible_vision_mode,
                'state': 'idle', 'objects': [], 'error': None,
            }
        self.add_log(f'坩埚抓取任务已复位：{response.message}')
        return {'message': response.message}

    def reset_cup_grasp(self, target='cup'):
        if target not in ('cup', 'chips'):
            raise ValueError('未知抓取目标')
        target_label = '杯子' if target == 'cup' else '薯片'
        reset_client = self.cup_reset if target == 'cup' else self.chips_reset
        task_attr = f'{target}_task'
        run_attr = f'{target}_run'
        requested_attr = f'{target}_start_requested'
        if not reset_client.service_is_ready():
            raise Unavailable(f'{target_label}抓取复位接口离线')
        response = self.wait(reset_client.call_async(Trigger.Request()), 4)
        if not response.success:
            raise Unavailable(response.message)
        with self.lock:
            setattr(self, run_attr, None)
            setattr(self, requested_attr, False)
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            with self.lock:
                task_entry = getattr(self, task_attr)
                task = task_entry[1] if task_entry else None
            if task and task.get('phase') == 'WAIT_POSES':
                break
            time.sleep(0.05)
        request_id = None
        scan_error = None
        try:
            request_id = self.request_cup_scan(target)['request_id']
        except Unavailable as exc:
            scan_error = str(exc)
            self.add_log(f'{target_label}抓取已复位，但自动识别未启动：{exc}', 'WARN')
        else:
            self.add_log(f'{target_label}抓取执行器已复位，已自动刷新并识别')
        return {'message': response.message, 'request_id': request_id,
                'scan_error': scan_error}

    @staticmethod
    def _width_value(value, label):
        try:
            width = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label}必须是有限毫米数') from exc
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f'{label}必须是正数')
        return width

    def estimate_gripper_width_mm(self, body):
        """Estimate a parallel-jaw opening from a selected RGB-D box.

        Candidate generators can provide ``estimated_gripper_width_mm`` directly.
        The RGB-D fallback uses the robust planar extent of the selected object
        region and adds a small clearance margin.
        """
        supplied = body.get('estimated_gripper_width_mm')
        if supplied is not None:
            return self._width_value(supplied, '估计夹爪开口')
        box = body.get('box')
        frame_id = body.get('image_frame')
        mask_payload = body.get('mask_png_base64')
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not frame_id or not mask_payload:
            return None
        try:
            frame = self.frame(str(frame_id), max_age=30, allow_text_frame=True)
            transform = self.transform(frame)
            encoded_mask = base64.b64decode(mask_payload, validate=True)
            mask = cv2.imdecode(np.frombuffer(encoded_mask, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != frame['depth'].shape:
                return None
            x, y, width, height = [float(value) for value in box]
            if width <= 0 or height <= 0:
                return None
            x0 = max(0, int(round(x)))
            y0 = max(0, int(round(y)))
            x1 = min(frame['depth'].shape[1], int(round(x + width)))
            y1 = min(frame['depth'].shape[0], int(round(y + height)))
            if x1 <= x0 or y1 <= y0:
                return None
            depth_mm = frame['depth'][y0:y1, x0:x1] * 1000.0
            mask_region = mask[y0:y1, x0:x1] > 0
            valid = (mask_region & np.isfinite(depth_mm) &
                     (depth_mm > 50) & (depth_mm < 2000))
            rows, cols = np.where(valid)
            if len(rows) < 30:
                return None
            z = depth_mm[rows, cols]
            k = frame['k']
            u = cols + x0
            v = rows + y0
            camera = np.column_stack(((u - k[0, 2]) / k[0, 0] * z,
                                      (v - k[1, 2]) / k[1, 1] * z,
                                      z)) / 1000.0
            rotation, translation = transform
            points = camera @ rotation.T + translation
            planar = points[:, :2] - np.mean(points[:, :2], axis=0)
            _, _, axes = np.linalg.svd(planar, full_matrices=False)
            projected = planar @ axes.T
            spans = np.percentile(projected, 95, axis=0) - np.percentile(projected, 5, axis=0)
            estimate = float(np.min(spans) * 1000.0 + 8.0)
            self.add_log(f'根据目标 RGB-D 范围估计夹爪开口 {estimate:.1f} mm')
            return estimate
        except (Unavailable, ValueError, TypeError, IndexError, np.linalg.LinAlgError):
            return None

    def resolve_gripper_width_mm(self, body, target='cup'):
        explicit = body.get('gripper_width_mm')
        if explicit is not None:
            return self._width_value(explicit, '夹爪开口')
        if target == 'cup':
            return self._width_value(
                float(self.cup_config['grasp_width_m']) * 1000, '杯子默认开口')
        if target == 'chips':
            return self._width_value(
                float(self.chips_config['grasp']['opening_m']) * 1000,
                '薯片默认开口')
        estimated = self.estimate_gripper_width_mm(body)
        if estimated is not None:
            return estimated
        raise Unavailable('未提供夹爪开口，且当前目标没有可用的估计值')

    def estimate_gripper_width(self, body):
        width = self.resolve_gripper_width_mm(body, body.get('target', 'object'))
        maximum = float(self.gripper_config['maximum_width']) * 1000
        if width > maximum:
            raise Unavailable(f'估计夹爪开口 {width:.1f} mm 超过设备上限 {maximum:.1f} mm')
        if body.get('gripper_width_mm') is not None:
            source = 'specified'
        elif body.get('estimated_gripper_width_mm') is not None:
            source = 'candidate'
        elif body.get('target') == 'cup':
            source = 'cup_config'
        else:
            source = 'rgbd_mask'
        return {'width_mm': round(width, 1), 'source': source}

    def start_cup_grasp(self, body):
        target = str(body.get('target', 'cup'))
        if target not in ('cup', 'chips'):
            raise ValueError('未知抓取目标')
        target_label = '杯子' if target == 'cup' else '薯片'
        is_cup = target == 'cup'
        executor_start = self.cup_start if is_cup else self.chips_start
        executor_parameters = self.cup_parameters if is_cup else self.chips_parameters
        task_state_key = f'{target}_task'
        start_requested_key = f'{target}_start_requested'
        run_key = f'{target}_run'
        if is_cup:
            pregrasp_default = float(self.cup_config['pregrasp_height_m'])
            lift_default = float(self.cup_config['lift_height_m'])
        else:
            profile = self.chips_config['grasp']
            pregrasp_default = float(profile['pregrasp_distance_m'])
            lift_default = float(profile['lift_height_m'])
        task_mode = str(body.get('task_mode', '')).strip().lower()
        if not task_mode:
            task_mode = 'return' if body.get('return_to_start') else 'grasp'
        if task_mode not in ('grasp', 'return', 'place'):
            raise ValueError('未知抓取任务模式')
        try:
            current_task = self.status()[task_state_key]
            if not current_task or not current_task.get('point'):
                raise Unavailable('请先识别目标并生成抓取位姿')
            point = current_task['point']
            position_mm = np.asarray(point['xyz'], dtype=float) * 1000
            pregrasp_mm = float(body.get(
                'pregrasp_height_mm', pregrasp_default * 1000))
            lift_mm = float(body.get(
                'lift_height_mm', lift_default * 1000))
            gripper_width_mm = self.resolve_gripper_width_mm(body, target)
            placement_values = body.get('placement_mm')
            placement_mm = (np.asarray(placement_values, dtype=float)
                            if placement_values is not None else None)
        except Unavailable:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('抓取位姿或夹爪开口参数无效') from exc
        if position_mm.shape != (3,) or not np.isfinite(position_mm).all() or np.max(np.abs(position_mm)) > 2000:
            raise ValueError('抓取位置必须是有效的毫米坐标，且每轴绝对值不超过 2000 mm')
        if not 0 < pregrasp_mm <= 1000 or not 0 < lift_mm <= 1000:
            raise ValueError('预抓取和抬升高度须在 0–1000 mm 范围内')
        maximum_width_mm = float(self.gripper_config['maximum_width']) * 1000
        if not 0 < gripper_width_mm <= maximum_width_mm:
            raise ValueError(f'夹爪开口须在 0–{maximum_width_mm:.1f} mm 范围内')
        if task_mode == 'place':
            if (placement_mm is None or placement_mm.shape != (3,) or
                    not np.isfinite(placement_mm).all() or np.max(np.abs(placement_mm)) > 2000):
                raise ValueError('放置任务需要有效的基座系 XYZ 目标位置')
        if not self.pickplace_lock.acquire(blocking=False):
            raise Unavailable('A→B 抓放正在执行')
        try:
            if not self.gripper_lock.acquire(blocking=False):
                raise Unavailable('夹爪正在处理其他请求')
            try:
                status = self.status()
                if status['emergency_stop_latched']:
                    raise Unavailable('全局急停尚未解除')
                if status['task_active']:
                    raise Unavailable(f'{target_label}抓取任务已启动')
                if status.get('target_motion_active'):
                    raise Unavailable('指定末端位姿运动占用机械臂')
                if not status['arm']:
                    raise Unavailable('等待机械臂关节状态')
                if not executor_start.service_is_ready():
                    raise Unavailable(f'{target_label}抓取执行器离线')
                if not executor_parameters.service_is_ready():
                    raise Unavailable(f'{target_label}抓取参数接口离线')
                object_task = status[task_state_key]
                if not object_task or not object_task['ready']:
                    raise Unavailable(
                        (object_task and object_task['reason']) or
                        f'{target_label}抓取执行器未就绪')
                parameters = {
                    'manual_pose_enabled': False,
                    'manual_pregrasp_height': pregrasp_mm / 1000,
                    'manual_lift_height': lift_mm / 1000,
                    'grasp_width': gripper_width_mm / 1000,
                    'return_to_start': task_mode == 'return',
                    'manual_place_enabled': task_mode == 'place',
                    'attach_object_for_planning': target != 'cup',
                    'manual_place_x': float(placement_mm[0]) / 1000 if placement_mm is not None else 0.0,
                    'manual_place_y': float(placement_mm[1]) / 1000 if placement_mm is not None else 0.0,
                    'manual_place_z': float(placement_mm[2]) / 1000 if placement_mm is not None else 0.0,
                }
                parameter_request = SetParameters.Request()
                parameter_request.parameters = [
                    Parameter(name=name, value=value).to_parameter_msg()
                    for name, value in parameters.items()]
                parameter_response = self.wait(
                    executor_parameters.call_async(parameter_request), 4)
                failed = next((result for result in parameter_response.results
                               if not result.successful), None)
                if failed:
                    raise Unavailable(f'抓取位姿配置未被执行器接受：{failed.reason}')
                initial_pose, _ = self.current_flange_pose()
                with self.lock:
                    self.recovery_joint_positions = {
                        name: float(status['joints'][name]) for name in ARM_JOINTS}
                    setattr(self, start_requested_key, True)
                    setattr(self, run_key, {
                        'started': time.monotonic(),
                        'initial_pose': initial_pose.copy(),
                        'logged': False,
                    })
                try:
                    future = executor_start.call_async(Trigger.Request())
                except Exception:
                    with self.lock:
                        setattr(self, start_requested_key, False)
                    raise
                future.add_done_callback(
                    lambda result: self._object_start_result(result, target))
                response = self.wait(future, 4)
                if not response.success:
                    with self.lock:
                        setattr(self, start_requested_key, False)
                        setattr(self, run_key, None)
                    raise Unavailable(response.message)
                initial_text = ', '.join(f'{value * 1000:.1f}' for value in initial_pose)
                return_text = f'，抓取后将携{target_label}返回初始末端位置' if parameters['return_to_start'] else ''
                self.add_log(
                    f'抓取{target_label}任务开始 · 末端初始 XYZ '
                    f'[{initial_text}] mm{return_text}')
                return {'message': response.message}
            finally:
                self.gripper_lock.release()
        finally:
            self.pickplace_lock.release()

    def _object_start_result(self, future, target):
        try:
            response = future.result()
            if response.success:
                self.add_log(response.message)
                return
        except Exception:
            pass
        with self.lock:
            setattr(self, f'{target}_start_requested', False)

    def detector_is_up(self, timeout_ms=600):
        with zmq.Context.instance().socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            socket.connect(DETECTOR_ADDRESS)
            try:
                socket.send_json({'camera': 'fixed', 'targets': [],
                                  'intrinsics': [1.0, 1.0, 0.0, 0.0]})
                socket.recv_json()
                return True
            except zmq.Again:
                return False

    def detector_process_ids(self):
        script = (PACKAGE_DIR / 'vision' / 'detect_server.py').resolve()
        process_ids = []
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                arguments = (entry / 'cmdline').read_bytes().split(b'\0')
                paths = [os.fsdecode(argument) for argument in arguments if argument]
                if any(Path(argument).name == script.name and
                       os.path.realpath(argument) == str(script) for argument in paths):
                    process_ids.append(int(entry.name))
            except (OSError, PermissionError):
                continue
        return process_ids

    def detector_service_status(self):
        process = self.detector_process
        child_running = process is not None and process.poll() is None
        if process is not None and not child_running:
            self.detector_process = None
        process_ids = self.detector_process_ids()
        running = self.detector_is_up()
        managed = child_running or bool(process_ids)
        return {'running': running, 'managed': managed,
                'starting': bool(managed and not running),
                'owner': '工作台' if child_running else ('franka3' if process_ids else None)}

    def detector_service(self, action):
        if action not in ('start', 'stop'):
            raise ValueError('服务操作必须是 start 或 stop')
        with self.detector_lock:
            status = self.detector_service_status()
            if action == 'start':
                if status['running']:
                    self.add_log('检测服务已在线，未重复启动')
                    return {**status, 'message': '检测服务已经在线'}
                if status['managed']:
                    return {**status, 'message': '检测服务仍在加载，请稍候'}
                host, port = DETECTOR_ADDRESS.removeprefix('tcp://').rsplit(':', 1)
                with socket.socket() as probe:
                    if probe.connect_ex((host, int(port))) == 0:
                        raise Unavailable('检测服务端口已被占用但没有响应，避免重复启动')
                vision_dir = PACKAGE_DIR / 'vision'
                python = os.environ.get(
                    'FRANKA3_GSAM_PYTHON',
                    '/home/fudan/Softwares/miniconda3/envs/zyc_gsam2/bin/python')
                script = vision_dir / 'detect_server.py'
                if not Path(python).is_file() or not script.is_file():
                    raise Unavailable('检测服务 Python 环境或脚本路径未配置')
                environment = os.environ.copy()
                environment.update({
                    'PYTHONUNBUFFERED': '1',
                    'MA_DEPTH_SOURCE': 'realsense',
                    'DS_ZMQ_ADDR': 'tcp://*:5560',
                    'VGGT_SERVER': VGGT_ADDRESS,
                })
                self.detector_process = subprocess.Popen(
                    [python, str(script)], cwd=vision_dir, env=environment,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, start_new_session=True)
                threading.Thread(target=self._read_detector_log,
                                 args=(self.detector_process,), daemon=True).start()
                self.add_log('正在启动 GroundingDINO/SAM2 检测服务')
                return {'running': False, 'managed': True, 'starting': True,
                        'message': '服务正在加载模型'}
            process = self.detector_process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
                self.detector_process = None
            else:
                process_ids = self.detector_process_ids()
                if not process_ids:
                    raise Unavailable(
                        '在线服务不是 franka3 启动的 detect_server.py，工作台不会终止其他进程')
                for process_id in process_ids:
                    try:
                        os.kill(process_id, signal.SIGINT)
                    except ProcessLookupError:
                        continue
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and any(
                        Path(f'/proc/{process_id}').exists() for process_id in process_ids):
                    time.sleep(0.1)
                for process_id in process_ids:
                    if Path(f'/proc/{process_id}').exists():
                        try:
                            os.kill(process_id, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
            self.add_log('检测服务已停止', 'WARN')
            return {'running': False, 'managed': False, 'message': '服务已停止'}

    def _read_detector_log(self, process):
        if process.stdout is None:
            return
        for line in process.stdout:
            self.add_log(line.rstrip(), 'INFO', 'detect_server')

    @staticmethod
    def wait(future, timeout):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(timeout):
            raise Unavailable('ROS 请求超时，请检查控制节点状态')
        return future.result()

    def hover(self, selected):
        height_mm = selected.get('height_mm', 150)
        if type(height_mm) not in (int, float) or not np.isfinite(float(height_mm)) or height_mm <= 0:
            raise ValueError('悬停高度必须为正数')
        if not self.planner.service_is_ready():
            raise Unavailable('MoveIt 规划服务离线')
        if not self.status()['arm']:
            raise Unavailable('缺少新鲜的 FR3 关节状态')
        if not isinstance(self.tcp_config, dict):
            raise Unavailable('缺少法兰到 TCP 的标定')
        if 'image_frame' in selected:
            self.frame(selected['image_frame'])
        point = selected
        xyz = point['xyz']
        if (point['frame'] != BASE_FRAME or not isinstance(xyz, list) or len(xyz) != 3 or
                any(type(axis) not in (int, float) or not np.isfinite(float(axis)) for axis in xyz)):
            raise ValueError('点位需要包含基座系的三个有效坐标')
        x, y, z, w = np.asarray(self.tcp_config['quaternion_xyzw'], dtype=float)
        # R_base_flange = R_base_tcp (tool down) * inverse(R_flange_tcp).
        flange_q = np.array([w, z, -y, x])
        flange_q /= np.linalg.norm(flange_q)
        target = np.asarray(xyz, dtype=float) + np.array([0., 0., height_mm / 1000])
        target -= rotation_matrix(flange_q) @ self.tcp_config['translation_m']
        if not np.isfinite(target).all():
            raise ValueError('悬停目标坐标无效')
        position = PositionConstraint()
        position.header.frame_id = BASE_FRAME
        position.link_name = self.tcp_config['flange_frame']
        position.weight = 1.0
        region = BoundingVolume()
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.012])
        center = PoseStamped().pose
        center.position.x, center.position.y, center.position.z = target.tolist()
        center.orientation.w = 1.0
        region.primitives = [sphere]
        region.primitive_poses = [center]
        position.constraint_region = region
        orientation = OrientationConstraint()
        orientation.header.frame_id = BASE_FRAME
        orientation.link_name = position.link_name
        (orientation.orientation.x, orientation.orientation.y,
         orientation.orientation.z, orientation.orientation.w) = flange_q.tolist()
        orientation.absolute_x_axis_tolerance = 0.12
        orientation.absolute_y_axis_tolerance = 0.12
        orientation.absolute_z_axis_tolerance = 0.20
        orientation.weight = 1.0
        request = GetMotionPlan.Request()
        plan = request.motion_plan_request
        plan.group_name = 'fr3_arm'
        plan.pipeline_id = 'move_group'
        plan.planner_id = 'RRTConnectkConfigDefault'
        plan.allowed_planning_time = 5.0
        plan.max_velocity_scaling_factor = 0.10
        plan.max_acceleration_scaling_factor = 0.10
        plan.start_state.is_diff = True
        plan.goal_constraints = [Constraints(position_constraints=[position],
                                             orientation_constraints=[orientation])]
        response = self.wait(self.planner.call_async(request), 8).motion_plan_response
        points = response.trajectory.joint_trajectory.points
        if response.error_code.val != response.error_code.SUCCESS or not points:
            raise Unavailable(f'MoveIt 没有生成轨迹（{response.error_code.val}）')
        duration = points[-1].time_from_start
        self.add_log(f'悬停规划完成，共 {len(points)} 个关节轨迹点')
        return {'points': len(points), 'seconds': duration.sec + duration.nanosec * 1e-9}

    def preview_target_motion(self, body):
        orientation_only = body.get('orientation_only') is True
        try:
            position = None if orientation_only else np.asarray(body['position_mm'], dtype=float)
            quaternion = np.asarray(body['orientation_xyzw'], dtype=float)
            speed = float(body.get('speed_scale', 0.10))
        except (KeyError, TypeError, ValueError) as exc:
            fields = 'XYZW 四元数和速度比例' if orientation_only else '末端 XYZ、XYZW 四元数和速度比例'
            raise ValueError(f'请填写{fields}') from exc
        if position is not None and (position.shape != (3,) or not np.isfinite(position).all()
                                     or np.max(np.abs(position)) > 2000):
            raise ValueError('末端 XYZ 必须是有效毫米坐标，且每轴绝对值不超过 2000 mm')
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
            raise ValueError('方向必须是有限的 XYZW 四元数')
        quaternion_norm = np.linalg.norm(quaternion)
        if not np.isfinite(quaternion_norm) or quaternion_norm < 1e-6:
            raise ValueError('末端四元数的模长必须有限且大于零')
        quaternion /= quaternion_norm
        if not 0.03 <= speed <= 0.25:
            raise ValueError('速度比例须在 0.03–0.25 之间')
        status = self.validate_arm_motion_readiness()
        if not orientation_only:
            self.current_flange_pose()
        joints = dict(status['joints'])
        start_state = RobotState()
        start_state.is_diff = True
        start_state.joint_state.name = list(ARM_JOINTS)
        start_state.joint_state.position = [joints[name] for name in ARM_JOINTS]
        tcp_quaternion, _ = self.tool_transform()
        tcp_inverse = [-tcp_quaternion[0], -tcp_quaternion[1],
                       -tcp_quaternion[2], tcp_quaternion[3]]
        flange_quaternion = np.asarray(self.quaternion_product(
            quaternion.tolist(), tcp_inverse), dtype=float)
        norm = np.linalg.norm(flange_quaternion)
        if not np.isfinite(flange_quaternion).all() or norm < 1e-6:
            raise Unavailable('法兰到 TCP 的旋转标定无效')
        flange_quaternion /= norm
        joint_tolerance = 0.005 if orientation_only else 0.05
        if orientation_only:
            position, trajectory, duration = self.plan_tcp_rotation(
                flange_quaternion, start_state, speed)
        else:
            trajectory, _, duration = self.plan_pickplace_target(
                position, flange_quaternion, start_state, speed)
        latest_joints = self.validate_arm_motion_readiness()['joints']
        if any(abs(latest_joints[name] - joints[name]) > joint_tolerance
               for name in ARM_JOINTS):
            raise Unavailable('规划期间机械臂关节位置发生变化，请停稳后重新规划')
        token = secrets.token_urlsafe(24)
        self.target_motion_previews[token] = {
            'created': time.monotonic(), 'trajectory': trajectory,
            'joints': joints, 'position_mm': position.tolist(),
            'orientation_xyzw': quaternion.tolist(), 'speed_scale': speed,
            'orientation_only': orientation_only, 'joint_tolerance': joint_tolerance,
            'seconds': duration,
        }
        now = time.monotonic()
        for old_token, preview in list(self.target_motion_previews.items()):
            if now - preview['created'] > 180:
                self.target_motion_previews.pop(old_token, None)
        self.add_log('TCP 定点旋转的 MoveIt 规划预览已生成' if orientation_only else
                     '指定末端位姿的 MoveIt 规划预览已生成')
        return {key: value for key, value in self.target_motion_previews[token].items()
                if key not in ('trajectory', 'joints', 'created', 'joint_tolerance')} | {
                    'token': token, 'points': len(trajectory.points)}

    def execute_target_motion(self, body):
        if body.get('confirmed') is not True or body.get('go') != 'GO':
            raise ValueError('需要确认目标位姿并输入 GO')
        token = body.get('token')
        preview = self.target_motion_previews.get(token)
        if preview is None or time.monotonic() - preview['created'] > 180:
            raise Unavailable('位姿规划预览不存在或已过期，请重新规划')
        status = self.validate_arm_motion_readiness()
        initial_pose, _ = self.current_flange_pose()
        if status.get('target_motion_active'):
            raise Unavailable('已有末端位姿任务正在执行')
        if any(abs(status['joints'][name] - preview['joints'][name]) > preview['joint_tolerance']
               for name in ARM_JOINTS):
            self.target_motion_previews.pop(token, None)
            raise Unavailable('预览后机械臂关节位置已变化，请重新规划')
        if not self.pickplace_lock.acquire(blocking=False):
            raise Unavailable('机械臂正在执行其他任务')
        with self.lock:
            if self.emergency_stop_latched:
                self.pickplace_lock.release()
                raise Unavailable('全局软件急停已锁定')
            if self.target_motion_previews.pop(token, None) is None:
                self.pickplace_lock.release()
                raise Unavailable('位姿规划预览已失效，请重新规划')
            self.target_motion_abort.clear()
            self.target_motion_run = {
                'started': time.monotonic(), 'initial_pose': initial_pose.copy()}
            self.target_motion_state = {
                'running': True, 'error': None, 'finished': None,
                'target_mm': preview['position_mm'],
                'orientation_only': preview['orientation_only'],
            }
        try:
            threading.Thread(target=self._run_target_motion,
                             args=(preview['trajectory'],), daemon=True).start()
        except Exception:
            with self.lock:
                self.target_motion_state['running'] = False
            self.pickplace_lock.release()
            raise
        self.add_log('开始执行已确认的末端位姿轨迹', 'WARN')
        return {'started': True}

    def _run_target_motion(self, trajectory):
        error = None
        try:
            if not self.target_motion_abort.is_set():
                goal = FollowJointTrajectory.Goal()
                goal.trajectory = trajectory
                handle = self.wait(self.arm.send_goal_async(goal), 5)
                if not handle.accepted:
                    raise Unavailable('机械臂控制器拒绝目标位姿轨迹')
                with self.lock:
                    self.active_arm_goal = handle
                if self.target_motion_abort.is_set():
                    self.wait(handle.cancel_goal_async(), 2)
                final = trajectory.points[-1].time_from_start
                timeout = max(10, final.sec + final.nanosec * 1e-9 + 8)
                try:
                    result = self.wait(handle.get_result_async(), timeout)
                finally:
                    with self.lock:
                        self.active_arm_goal = None
                if self.target_motion_abort.is_set():
                    return
                if result.status != GoalStatus.STATUS_SUCCEEDED or \
                        result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                    raise Unavailable('机械臂未能到达指定末端位姿')
        except Exception as exc:
            error = str(exc)
        finally:
            with self.lock:
                self.target_motion_state.update({
                    'running': False, 'error': error,
                    'aborted': self.target_motion_abort.is_set(),
                    'finished': time.strftime('%H:%M:%S'),
                })
            if error:
                outcome = f'指定末端位姿执行失败：{error}'
            elif self.target_motion_abort.is_set():
                outcome = '指定末端位姿运动已中止'
            else:
                outcome = '指定末端位姿运动完成'
            run = self.target_motion_run
            try:
                final_pose, _ = self.current_flange_pose()
                final_text = ', '.join(f'{value * 1000:.1f}' for value in final_pose)
            except Unavailable:
                final_text = '不可用'
            if run:
                initial_text = ', '.join(
                    f'{value * 1000:.1f}' for value in run['initial_pose'])
                elapsed = time.monotonic() - run['started']
                self.add_log(
                    f'{outcome} · 末端初始 XYZ [{initial_text}] mm · '
                    f'末端结束 XYZ [{final_text}] mm · 用时 {elapsed:.1f} s',
                    'ERROR' if error else 'WARN' if self.target_motion_abort.is_set() else 'INFO')
            self.pickplace_lock.release()

    @staticmethod
    def quaternion_product(left, right):
        ax, ay, az, aw = left
        bx, by, bz, bw = right
        return [aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz]

    def current_flange_pose(self):
        state = self.pose
        if not state or time.monotonic() - state[0] > 2:
            raise Unavailable('没有新鲜的 FR3 末端位姿')
        xyz = np.asarray(state[1], dtype=float)
        quaternion = np.asarray(state[3], dtype=float)
        norm = np.linalg.norm(quaternion)
        if not np.isfinite(xyz).all() or not np.isfinite(quaternion).all() or norm < 1e-6:
            raise Unavailable('FR3 末端位姿无效')
        quaternion /= norm
        frame = state[2].lstrip('/')
        if frame in ('base', 'base_link'):
            frame = BASE_FRAME
        if frame != BASE_FRAME:
            try:
                transform = self.buffer.lookup_transform(
                    BASE_FRAME, frame, Time(), timeout=Duration(seconds=0.2)).transform
            except TransformException as exc:
                raise Unavailable(f'无法将末端位姿从 {frame} 转到 {BASE_FRAME}') from exc
            transform_q = [transform.rotation.x, transform.rotation.y,
                            transform.rotation.z, transform.rotation.w]
            xyz = rotation_matrix(transform_q) @ xyz + np.array([
                transform.translation.x, transform.translation.y,
                transform.translation.z])
            quaternion = np.asarray(self.quaternion_product(transform_q, quaternion))
            quaternion /= np.linalg.norm(quaternion)
        return xyz, quaternion

    @staticmethod
    def validate_pickplace_values(body, maximum_force):
        try:
            points = {'A': np.asarray(body['a_mm'], dtype=float),
                      'B': np.asarray(body['b_mm'], dtype=float)}
            grasp_z = float(body['grasp_z_mm'])
            lift_z = float(body['lift_z_mm'])
            place_z = float(body['place_z_mm'])
            force = float(body['grip_force_n'])
            speed = float(body.get('speed_scale', 0.1))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('请填写 A/B 坐标、抓取/抬升/放置高度和夹持力') from exc
        for label, point in points.items():
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError(f'{label} 坐标必须是有限的 X/Y/Z 毫米数')
            if np.max(np.abs(point)) > 2000:
                raise ValueError(f'{label} 坐标超出可规划范围')
        if not np.isfinite([grasp_z, lift_z, place_z, force, speed]).all():
            raise ValueError('抓放参数必须是有限数值')
        if max(abs(grasp_z), abs(lift_z), abs(place_z)) > 2000:
            raise ValueError('抓放 Z 高度超出可规划范围')
        if not 1 <= force <= maximum_force:
            raise ValueError(f'夹持力必须在 1–{maximum_force:.1f} N 范围内')
        if not 0.03 <= speed <= 0.25:
            raise ValueError('轨迹速度比例必须在 0.03–0.25 之间')
        if lift_z <= grasp_z or lift_z <= place_z:
            raise ValueError('转移高度必须高于抓取高度和放置高度')
        return {'A': points['A'], 'B': points['B'], 'grasp_z': grasp_z,
                'lift_z': lift_z, 'place_z': place_z, 'force': force,
                'speed': speed}

    def validate_arm_motion_readiness(self):
        status = self.status()
        if status['emergency_stop_latched']:
            raise Unavailable('全局软件急停已锁定')
        if status['task_active']:
            raise Unavailable('杯子抓取流程占用机械臂')
        if status.get('target_motion_active'):
            raise Unavailable('指定末端位姿运动占用机械臂')
        if status.get('pickplace_active'):
            raise Unavailable('A→B 抓放任务正在执行')
        if not status['arm']:
            raise Unavailable('FR3 关节状态离线或已过期')
        if any(not math.isfinite(status['joints'].get(name, math.nan)) for name in ARM_JOINTS):
            raise Unavailable('FR3 关节状态不完整或无效')
        if not status['moveit']:
            raise Unavailable('MoveIt 规划服务离线')
        if not self.arm.server_is_ready():
            raise Unavailable('机械臂轨迹执行接口 /robot/execute_trajectory 离线')
        return status

    def validate_pickplace_readiness(self):
        status = self.validate_arm_motion_readiness()
        if status['pickplace_active']:
            raise Unavailable('A→B 抓放任务正在执行')
        if not status['gripper'] or not status['gripper_move']:
            raise Unavailable('夹爪动作接口离线')
        return status

    def tool_transform(self):
        if not isinstance(self.tcp_config, dict):
            raise Unavailable('缺少 TCP 标定')
        quaternion = np.asarray(self.tcp_config['quaternion_xyzw'], dtype=float)
        translation = np.asarray(self.tcp_config['translation_m'], dtype=float)
        norm = np.linalg.norm(quaternion)
        if (quaternion.shape != (4,) or not np.isfinite(norm) or norm < 1e-6 or
                translation.shape != (3,) or not np.isfinite(translation).all()):
            raise Unavailable('TCP 标定无效')
        return quaternion / norm, translation

    def flange_pose_from_joints(self, start_state):
        if not self.forward_kinematics.service_is_ready():
            raise Unavailable('MoveIt 正运动学服务离线')
        fk = GetPositionFK.Request()
        fk.header.frame_id = BASE_FRAME
        fk.fk_link_names = [self.tcp_config['flange_frame']]
        fk.robot_state = start_state
        result = self.wait(self.forward_kinematics.call_async(fk), 3)
        if result.error_code.val != result.error_code.SUCCESS or len(result.pose_stamped) != 1:
            raise Unavailable(f'MoveIt 无法计算当前法兰位姿 ({result.error_code.val})')
        flange = result.pose_stamped[0]
        if flange.header.frame_id.lstrip('/') != BASE_FRAME:
            raise Unavailable('MoveIt 正运动学返回的位姿坐标系与基座不一致')
        p, q = flange.pose.position, flange.pose.orientation
        initial_quaternion = np.array([q.x, q.y, q.z, q.w])
        xyz = np.array([p.x, p.y, p.z])
        norm = np.linalg.norm(initial_quaternion)
        if not np.isfinite(xyz).all() or not np.isfinite(norm) or norm < 1e-6:
            raise Unavailable('MoveIt 返回的法兰位姿无效')
        return xyz, initial_quaternion / norm

    def current_rotation_tcp(self):
        joints = self.joints
        if (not joints or time.monotonic() - joints[0] > 2 or
                any(not math.isfinite(joints[1].get(name, math.nan)) for name in ARM_JOINTS)):
            raise Unavailable('等待完整的 FR3 关节状态')
        state = RobotState(is_diff=True)
        state.joint_state.name = list(ARM_JOINTS)
        state.joint_state.position = [joints[1][name] for name in ARM_JOINTS]
        tool_q, translation = self.tool_transform()
        xyz, flange_q = self.flange_pose_from_joints(state)
        return {'xyz': (xyz + rotation_matrix(flange_q) @ translation).tolist(),
                'orientation_xyzw': self.quaternion_product(flange_q, tool_q),
                'frame': BASE_FRAME}

    def plan_tcp_rotation(self, target_quaternion, start_state, speed):
        if not self.cartesian_planner.service_is_ready():
            raise Unavailable('MoveIt 笛卡尔规划服务离线')
        _, translation = self.tool_transform()
        flange_xyz, initial_quaternion = self.flange_pose_from_joints(start_state)
        tcp_xyz = flange_xyz + rotation_matrix(initial_quaternion) @ translation

        dot = float(initial_quaternion @ target_quaternion)
        if dot < 0:
            target_quaternion = -target_quaternion
        half_angle = math.acos(min(abs(dot), 1.0))
        if half_angle < 1e-5:
            raise Unavailable('目标方向与当前方向相同')
        steps = math.ceil(2 * half_angle / math.radians(2))
        cartesian = GetCartesianPath.Request()
        cartesian.header.frame_id = BASE_FRAME
        cartesian.start_state = start_state
        cartesian.group_name = 'fr3_arm'
        cartesian.link_name = self.tcp_config['flange_frame']
        cartesian.max_step = 0.005
        cartesian.jump_threshold = 5.0
        cartesian.avoid_collisions = True
        for index in range(1, steps + 1):
            fraction = index / steps
            quaternion = (math.sin((1 - fraction) * half_angle) * initial_quaternion +
                          math.sin(fraction * half_angle) * target_quaternion) / math.sin(half_angle)
            xyz = tcp_xyz - rotation_matrix(quaternion) @ translation
            pose = PoseStamped().pose
            pose.position.x, pose.position.y, pose.position.z = xyz.tolist()
            (pose.orientation.x, pose.orientation.y,
             pose.orientation.z, pose.orientation.w) = quaternion.tolist()
            cartesian.waypoints.append(pose)

        result = self.wait(self.cartesian_planner.call_async(cartesian), 15)
        trajectory = result.solution.joint_trajectory
        if result.error_code.val != result.error_code.SUCCESS:
            raise Unavailable(f'MoveIt 无法规划定点旋转 ({result.error_code.val})')
        if not math.isclose(result.fraction, 1.0, abs_tol=1e-9) or len(trajectory.points) < 2:
            raise Unavailable(f'定点旋转路径只完成 {result.fraction:.1%}，请调整目标方向')
        previous = -1
        for point in trajectory.points:
            nanoseconds = point.time_from_start.sec * 10**9 + point.time_from_start.nanosec
            if nanoseconds <= previous:
                raise Unavailable('MoveIt 定点旋转轨迹没有有效的时间参数')
            previous = nanoseconds
            seconds, nanos = divmod(round(nanoseconds / speed), 10**9)
            point.time_from_start.sec = seconds
            point.time_from_start.nanosec = nanos
            point.velocities = [value * speed for value in point.velocities]
            point.accelerations = [value * speed**2 for value in point.accelerations]
        return tcp_xyz * 1000, trajectory, previous / (10**9 * speed)

    def plan_pickplace_target(self, tcp_xyz_mm, flange_quaternion, start_state, speed):
        translation = np.asarray(self.tcp_config['translation_m'], dtype=float)
        flange_xyz = (np.asarray(tcp_xyz_mm, dtype=float) / 1000.0 -
                      rotation_matrix(flange_quaternion) @ translation)
        position = PositionConstraint()
        position.header.frame_id = BASE_FRAME
        position.link_name = self.tcp_config['flange_frame']
        position.weight = 1.0
        volume = BoundingVolume()
        volume.primitives = [SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.012])]
        center = PoseStamped().pose
        center.position.x, center.position.y, center.position.z = flange_xyz.tolist()
        (center.orientation.x, center.orientation.y,
         center.orientation.z, center.orientation.w) = flange_quaternion.tolist()
        volume.primitive_poses = [center]
        position.constraint_region = volume
        orientation = OrientationConstraint()
        orientation.header.frame_id = BASE_FRAME
        orientation.link_name = position.link_name
        (orientation.orientation.x, orientation.orientation.y,
         orientation.orientation.z, orientation.orientation.w) = flange_quaternion.tolist()
        orientation.absolute_x_axis_tolerance = 0.12
        orientation.absolute_y_axis_tolerance = 0.12
        orientation.absolute_z_axis_tolerance = 0.20
        orientation.weight = 1.0

        request = GetMotionPlan.Request()
        plan = request.motion_plan_request
        plan.group_name = 'fr3_arm'
        plan.pipeline_id = 'move_group'
        plan.planner_id = 'RRTConnectkConfigDefault'
        plan.allowed_planning_time = 4.0
        plan.num_planning_attempts = 3
        plan.max_velocity_scaling_factor = speed
        plan.max_acceleration_scaling_factor = min(speed, 0.2)
        plan.start_state = start_state
        plan.goal_constraints = [Constraints(
            position_constraints=[position], orientation_constraints=[orientation])]
        result = self.wait(self.planner.call_async(request), 7).motion_plan_response
        trajectory = result.trajectory.joint_trajectory
        if result.error_code.val != result.error_code.SUCCESS or not trajectory.points:
            raise Unavailable(f'MoveIt 未能规划目标 ({result.error_code.val})')
        final = trajectory.points[-1]
        next_state = RobotState()
        next_state.is_diff = True
        next_state.joint_state.name = list(trajectory.joint_names)
        next_state.joint_state.position = list(final.positions)
        duration = final.time_from_start.sec + final.time_from_start.nanosec * 1e-9
        return trajectory, next_state, duration

    def preview_pickplace(self, body):
        values = self.validate_pickplace_values(
            body, float(self.gripper_config['maximum_force']))
        initial_status = self.validate_pickplace_readiness()
        initial_joints = dict(initial_status['joints'])
        current_flange, quaternion = self.current_flange_pose()
        translation = np.asarray(self.tcp_config['translation_m'], dtype=float)
        current_tcp = (current_flange + rotation_matrix(quaternion) @ translation) * 1000
        approach_z = max(float(current_tcp[2]), values['lift_z'])
        targets = [
            ('抬升到转移高度', [current_tcp[0], current_tcp[1], approach_z]),
            ('移动到 A 上方', [values['A'][0], values['A'][1], approach_z]),
            ('下降到抓取高度', [values['A'][0], values['A'][1], values['grasp_z']]),
            ('抬升目标', [values['A'][0], values['A'][1], values['lift_z']]),
            ('移动到 B 上方', [values['B'][0], values['B'][1], values['lift_z']]),
            ('下降到放置高度', [values['B'][0], values['B'][1], values['place_z']]),
            ('抬升撤离', [values['B'][0], values['B'][1], values['lift_z']]),
        ]
        start_state = RobotState()
        start_state.is_diff = True
        start_state.joint_state.name = list(ARM_JOINTS)
        start_state.joint_state.position = [initial_joints[name] for name in ARM_JOINTS]
        phases = [{'name': '预张开夹爪', 'kind': 'open', 'target_mm': None}]
        for name, target in targets:
            trajectory, start_state, duration = self.plan_pickplace_target(
                target, quaternion, start_state, values['speed'])
            phases.append({'name': name, 'kind': 'arm',
                           'target_mm': [round(float(v), 1) for v in target],
                           'points': len(trajectory.points), 'seconds': round(duration, 2),
                           'trajectory': trajectory})
            if name == '下降到抓取高度':
                phases.append({'name': '夹紧目标', 'kind': 'grasp', 'target_mm': None})
            elif name == '下降到放置高度':
                phases.append({'name': '松开放置', 'kind': 'open', 'target_mm': None})
        latest_joints = self.status()['joints']
        if any(name not in latest_joints or
               abs(latest_joints[name] - initial_joints[name]) > 0.05
               for name in ARM_JOINTS):
            raise Unavailable('规划期间机械臂关节位置发生变化，请停稳后重新规划')
        token = secrets.token_urlsafe(24)
        self.pickplace_previews[token] = {
            'created': time.monotonic(), 'values': values,
            'initial_joints': initial_joints, 'phases': phases,
        }
        for old_token, preview in list(self.pickplace_previews.items()):
            if time.monotonic() - preview['created'] > 180:
                self.pickplace_previews.pop(old_token, None)
        public_phases = [{key: value for key, value in phase.items() if key != 'trajectory'}
                         for phase in phases]
        self.add_log(f'A→B 轨迹预览生成完成，共 {len(targets)} 段机械臂路径')
        return {'token': token, 'phases': public_phases,
                'A_mm': values['A'].tolist(), 'B_mm': values['B'].tolist(),
                'current_tcp_mm': np.round(current_tcp, 1).tolist(),
                'approach_z_mm': round(approach_z, 1), 'speed_scale': values['speed']}

    def execute_pickplace(self, body):
        if body.get('go') != 'GO' or body.get('confirmed') is not True:
            raise ValueError('需要完成双确认并提交 GO')
        token = body.get('token')
        preview = self.pickplace_previews.get(token)
        if preview is None or time.monotonic() - preview['created'] > 180:
            raise Unavailable('轨迹预览不存在或已过期，请重新规划')
        if not self.pickplace_lock.acquire(blocking=False):
            raise Unavailable('机械臂正在执行其他任务')
        lock_acquired = True
        try:
            status = self.validate_pickplace_readiness()
            delta = max(abs(status['joints'][name] - preview['initial_joints'][name])
                        for name in ARM_JOINTS)
            if delta > 0.05:
                self.pickplace_previews.pop(token, None)
                raise Unavailable('预览后机械臂关节位置已变化，请重新生成并核对轨迹')
            self.pickplace_abort.clear()
            initial_pose, _ = self.current_flange_pose()
            self.pickplace_run = {
                'started': time.monotonic(), 'initial_pose': initial_pose.copy()}
            with self.lock:
                self.pickplace_state = {
                    'running': True,
                    'phases': [{'name': phase['name'], 'status': '待执行'}
                               for phase in preview['phases']],
                    'error': None, 'aborted': False, 'started': time.strftime('%H:%M:%S'),
                }
            self.pickplace_previews.pop(token, None)
            threading.Thread(target=self._run_pickplace, args=(preview,), daemon=True).start()
            lock_acquired = False
        except Exception:
            if self.pickplace_state.get('running'):
                with self.lock:
                    self.pickplace_state['running'] = False
            raise
        finally:
            if lock_acquired:
                self.pickplace_lock.release()
        self.add_log('A→B 抓放开始执行', 'WARN')
        return {'started': True, 'phases': len(preview['phases'])}

    def _run_arm_trajectory(self, phase, trajectory):
        if self.pickplace_abort.is_set():
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        handle = self.wait(self.arm.send_goal_async(goal), 5)
        if not handle.accepted:
            raise Unavailable(f'机械臂控制器拒绝阶段“{phase}”')
        with self.lock:
            self.active_arm_goal = handle
        if self.pickplace_abort.is_set():
            self.wait(handle.cancel_goal_async(), 2)
        final_time = trajectory.points[-1].time_from_start
        timeout = max(10, final_time.sec + final_time.nanosec * 1e-9 + 8)
        try:
            result = self.wait(handle.get_result_async(), timeout)
        finally:
            with self.lock:
                self.active_arm_goal = None
        if self.pickplace_abort.is_set():
            return False
        if result.status != GoalStatus.STATUS_SUCCEEDED or \
                result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            raise Unavailable(f'机械臂阶段“{phase}”执行失败')
        return True

    def _run_gripper_action(self, command, position, effort):
        if not self.gripper_lock.acquire(blocking=False):
            raise Unavailable('夹爪正在处理其他请求')
        try:
            goal = GripperCommand.Goal()
            goal.command.position = float(position)
            goal.command.max_effort = float(effort)
            client = self.hand if command == 'grasp' else self.hand_move
            handle = self.wait(client.send_goal_async(goal), 4)
            if not handle.accepted:
                raise Unavailable('夹爪适配器拒绝动作')
            response = self.wait(handle.get_result_async(), 14)
            if response.status != GoalStatus.STATUS_SUCCEEDED:
                raise Unavailable('夹爪动作失败，请检查夹爪状态和日志')
            return response.result.position * 1000
        finally:
            self.gripper_lock.release()

    def _run_pickplace(self, preview):
        error = None
        aborted = False
        try:
            values = preview['values']
            maximum_width = float(self.gripper_config['maximum_width'])
            for index, phase in enumerate(preview['phases']):
                if self.pickplace_abort.is_set():
                    aborted = True
                    break
                with self.lock:
                    self.pickplace_state['phases'][index]['status'] = '执行中'
                if phase['kind'] == 'arm':
                    complete = self._run_arm_trajectory(phase['name'], phase['trajectory'])
                    if not complete:
                        aborted = True
                        with self.lock:
                            self.pickplace_state['phases'][index]['status'] = '已中止'
                        break
                    with self.lock:
                        self.pickplace_state['phases'][index]['status'] = '完成'
                elif phase['kind'] == 'open':
                    width = self._run_gripper_action('move', maximum_width, 0.0)
                    with self.lock:
                        self.pickplace_state['phases'][index]['status'] = f'完成，开口 {width:.1f} mm'
                else:
                    width = self._run_gripper_action('grasp', 0.0, values['force'])
                    with self.lock:
                        self.pickplace_state['phases'][index]['status'] = f'完成，反馈开口 {width:.1f} mm'
                self.add_log(f"A→B 阶段完成：{phase['name']}")
        except Exception as exc:
            error = str(exc)
            self.add_log(f'A→B 抓放失败：{error}', 'ERROR')
        finally:
            with self.lock:
                self.pickplace_state['running'] = False
                self.pickplace_state['aborted'] = aborted or self.pickplace_abort.is_set()
                self.pickplace_state['error'] = error
                self.pickplace_state['finished'] = time.strftime('%H:%M:%S')
                was_aborted = self.pickplace_state['aborted']
            run = self.pickplace_run
            try:
                final_pose, _ = self.current_flange_pose()
                final_text = ', '.join(f'{value * 1000:.1f}' for value in final_pose)
            except Unavailable:
                final_text = '不可用'
            initial_text = ', '.join(
                f'{value * 1000:.1f}' for value in run['initial_pose']) if run else '不可用'
            elapsed = time.monotonic() - run['started'] if run else 0.0
            outcome = (f'失败：{error}' if error else
                       '已中止' if was_aborted else '全部阶段完成')
            self.add_log(
                f'A→B 抓放{outcome} · 末端初始 XYZ [{initial_text}] mm · '
                f'末端结束 XYZ [{final_text}] mm · 用时 {elapsed:.1f} s',
                'ERROR' if error else 'WARN' if was_aborted else 'INFO')
            self.pickplace_lock.release()

    def emergency_stop_pickplace(self):
        self.pickplace_abort.set()
        self.target_motion_abort.set()
        with self.lock:
            goal = self.active_arm_goal
        if goal is not None:
            goal.cancel_goal_async()
        stop_ready = self.gripper_stop.service_is_ready()
        if stop_ready:
            self.gripper_stop.call_async(Trigger.Request())
        self.add_log('收到软件急停请求', 'WARN')
        return {'ok': True, 'arm_cancel_requested': goal is not None,
                'gripper_stop_requested': stop_ready}

    def emergency_stop_all(self):
        with self.lock:
            self.emergency_stop_latched = True
            self.pickplace_abort.set()
            self.target_motion_abort.set()
            self.target_motion_previews.clear()
            self.pickplace_previews.clear()
            goal = self.active_arm_goal
        with self.emergency_stop_operation_lock:
            if goal is not None:
                goal.cancel_goal_async()
            if not self.emergency_stop_client.service_is_ready():
                self.add_log('全局急停失败：机械臂硬件适配器接口离线', 'ERROR')
                raise Unavailable('机械臂硬件适配器急停接口离线')
            response = self.wait(
                self.emergency_stop_client.call_async(Trigger.Request()), 3)
            if not response.success:
                self.add_log(f'全局急停请求失败：{response.message}', 'ERROR')
                raise Unavailable(response.message)
            if self.cup_emergency_stop.service_is_ready():
                cup_response = self.wait(
                    self.cup_emergency_stop.call_async(Trigger.Request()), 2)
                if not cup_response.success:
                    self.add_log(f'抓杯任务取消未确认：{cup_response.message}', 'ERROR')
            if self.chips_emergency_stop.service_is_ready():
                chips_response = self.wait(
                    self.chips_emergency_stop.call_async(Trigger.Request()), 2)
                if not chips_response.success:
                    self.add_log(f'薯片抓取任务取消未确认：{chips_response.message}', 'ERROR')
            if self.crucible_emergency_stop.service_is_ready():
                crucible_response = self.wait(
                    self.crucible_emergency_stop.call_async(Trigger.Request()), 2)
                if not crucible_response.success:
                    self.add_log(f'坩埚抓取任务取消未确认：{crucible_response.message}', 'ERROR')
        self.add_log(f'全局急停已触发：{response.message}', 'ERROR')
        return {'ok': True, 'message': response.message}

    def _clear_adapter_emergency_stop(self, timeout=15.0):
        deadline = time.monotonic() + timeout
        last_message = '机械臂硬件适配器急停复位接口离线'
        while time.monotonic() < deadline:
            if self.emergency_stop_reset_client.service_is_ready():
                remaining = deadline - time.monotonic()
                try:
                    response = self.wait(
                        self.emergency_stop_reset_client.call_async(Trigger.Request()),
                        min(3.0, remaining))
                except Exception as exc:
                    last_message = str(exc)
                else:
                    if response.success:
                        return response
                    last_message = response.message
                    if last_message != 'Robot trajectory cancellation is still in progress':
                        raise Unavailable(last_message)
            delay = min(0.25, max(0.0, deadline - time.monotonic()))
            time.sleep(delay)
        raise Unavailable(f'未能确认软件急停已解除：{last_message}')

    def reset_emergency_stop(self):
        with self.lock:
            self.emergency_stop_latched = True
        with self.emergency_stop_operation_lock:
            response = self._clear_adapter_emergency_stop(timeout=15.0)
            with self.lock:
                self.emergency_stop_latched = False
        cleanup_errors = self._resume_grasp_executors_after_estop()
        message = '软件急停已解除，其他操作已恢复'
        if cleanup_errors:
            message += '；部分抓取执行器仍在等待轨迹取消完成'
        self.add_log(message, 'WARN' if cleanup_errors else 'INFO')
        return {'ok': True, 'message': message,
                'cleanup_errors': cleanup_errors}

    def _resume_grasp_executors_after_estop(self):
        clients = (
            ('抓杯', self.cup_resume_after_stop),
            ('抓薯片', self.chips_resume_after_stop),
            ('抓坩埚', self.crucible_resume_after_stop),
        )
        errors = []
        for label, client in clients:
            deadline = time.monotonic() + 6.0
            last_message = '恢复接口离线'
            while time.monotonic() < deadline:
                if client.service_is_ready():
                    try:
                        result = self.wait(client.call_async(Trigger.Request()), 2.0)
                    except Exception as exc:
                        last_message = str(exc)
                    else:
                        if result.success:
                            break
                        last_message = result.message
                time.sleep(0.2)
            else:
                errors.append(f'{label}执行器：{last_message}')
                self.add_log(f'{label}执行器尚未恢复：{last_message}', 'WARN')
        return errors

    def _clear_grasp_scenes_before_recovery(self):
        executors = (
            ('抓杯', self.cup_reset, 'cup_task'),
            ('抓薯片', self.chips_reset, 'chips_task'),
            ('抓坩埚', self.crucible_reset, 'crucible_task'),
        )
        for label, client, task_key in executors:
            if not client.service_is_ready():
                continue
            retry_deadline = time.monotonic() + 8.0
            while True:
                response = self.wait(client.call_async(Trigger.Request()), 4.0)
                if response.success:
                    break
                if ('仍在清理' not in response.message or
                        time.monotonic() >= retry_deadline):
                    raise Unavailable(f'{label}规划场景清理失败：{response.message}')
                time.sleep(0.1)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                with self.lock:
                    task_entry = getattr(self, task_key)
                    task = task_entry[1] if task_entry else None
                    task_age = time.monotonic() - task_entry[0] if task_entry else math.inf
                if task is not None and task_age < 2.0:
                    reason = str(task.get('reason', ''))
                    if '清理上次抓取场景失败' in reason:
                        raise Unavailable(f'{label}规划场景清理失败：{reason}')
                    if task.get('phase') == 'WAIT_POSES' and '正在清理' not in reason:
                        break
                time.sleep(0.05)
            else:
                raise Unavailable(f'{label}规划场景清理超时，暂不执行恢复轨迹')

    def restore_initial_robot_pose(self):
        with self.lock:
            if self.emergency_stop_latched:
                raise Unavailable('请先解除软件急停，再恢复初始位姿')
            target_joints = (dict(self.recovery_joint_positions)
                             if self.recovery_joint_positions else None)
        if target_joints is None:
            raise Unavailable('尚未记录初始关节位姿，请等待 FR3 关节状态后重试')
        if not self.pickplace_lock.acquire(blocking=False):
            raise Unavailable('其他机械臂任务仍在执行，不能恢复初始位姿')
        try:
            state = self.status()
            if state['task_active'] or state['pickplace_active'] or state['target_motion_active']:
                raise Unavailable('抓取或运动任务仍在执行，等待其取消后再恢复')
            if not state['arm']:
                raise Unavailable('没有新鲜的 FR3 关节状态')
            if not all(np.isfinite(float(state['joints'][name])) for name in ARM_JOINTS):
                raise Unavailable('FR3 关节状态包含无效数值')
            if not self.planner.service_is_ready() or not self.arm.server_is_ready():
                raise Unavailable('MoveIt 规划或机械臂轨迹接口离线')
            if not self.hand_move.server_is_ready():
                raise Unavailable('Robotiq 张开动作接口离线')

            self._clear_grasp_scenes_before_recovery()
            state = self.status()
            if state['task_active'] or state['pickplace_active'] or state['target_motion_active']:
                raise Unavailable('抓取或运动任务仍在执行，等待场景清理完成后再恢复')

            request = GetMotionPlan.Request()
            plan = request.motion_plan_request
            plan.group_name = 'fr3_arm'
            plan.pipeline_id = 'move_group'
            plan.planner_id = 'RRTConnectkConfigDefault'
            plan.allowed_planning_time = 8.0
            plan.num_planning_attempts = 5
            plan.max_velocity_scaling_factor = 0.10
            plan.max_acceleration_scaling_factor = 0.10
            plan.start_state.is_diff = True
            plan.start_state.joint_state.name = list(ARM_JOINTS)
            plan.start_state.joint_state.position = [
                float(state['joints'][name]) for name in ARM_JOINTS]
            constraints = Constraints()
            constraints.name = 'restore_initial_fr3_joint_positions'
            for name in ARM_JOINTS:
                joint = JointConstraint()
                joint.joint_name = name
                joint.position = target_joints[name]
                joint.tolerance_above = 0.02
                joint.tolerance_below = 0.02
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)
            plan.goal_constraints = [constraints]
            result = self.wait(self.planner.call_async(request), 12).motion_plan_response
            trajectory = result.trajectory.joint_trajectory
            if result.error_code.val != result.error_code.SUCCESS or not trajectory.points:
                raise Unavailable(f'MoveIt 未能规划到初始关节位姿（{result.error_code.val}）')

            goal = FollowJointTrajectory.Goal()
            goal.trajectory = trajectory
            handle = self.wait(self.arm.send_goal_async(goal), 5)
            if not handle.accepted:
                raise Unavailable('机械臂控制器拒绝恢复初始位姿轨迹')
            with self.lock:
                self.active_arm_goal = handle
            duration = trajectory.points[-1].time_from_start
            timeout = max(15.0, duration.sec + duration.nanosec * 1e-9 + 10.0)
            try:
                action_result = self.wait(handle.get_result_async(), timeout)
            finally:
                with self.lock:
                    self.active_arm_goal = None
            if action_result.status != GoalStatus.STATUS_SUCCEEDED or \
                    action_result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                raise Unavailable('机械臂未能完成初始位姿恢复')
            with self.lock:
                if self.emergency_stop_latched:
                    raise Unavailable('恢复过程中触发了急停，夹爪保持当前状态')

            opened_width = self._run_gripper_action(
                'move', float(self.gripper_config['maximum_width']),
                float(self.gripper_config['maximum_force']))
            expected_width = float(self.gripper_config['maximum_width']) * 1000
            if opened_width < expected_width - 2.0:
                raise Unavailable(
                    f'恢复位姿已完成，但夹爪只张开到 {opened_width:.1f} mm，'
                    f'目标为 {expected_width:.1f} mm')
            self.add_log('机械臂已恢复到记录的初始关节位姿，夹爪已完全张开。', 'WARN')
            self.target_motion_previews.clear()
            self.pickplace_previews.clear()
            return {'message': '已恢复初始关节位姿并完全张开夹爪'}
        finally:
            self.pickplace_lock.release()

    def destroy_node(self):
        if (self.pickplace_state.get('running') or
                self.target_motion_state.get('running')):
            self.emergency_stop_pickplace()
        process = self.detector_process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
        return super().destroy_node()

    def gripper(self, command, position_mm=None, force_n=None):
        if command not in ('open', 'close', 'clamp', 'width'):
            raise ValueError('未知夹爪操作')
        if not self.gripper_lock.acquire(blocking=False):
            raise Unavailable('夹爪正在处理一个请求')
        started = None
        initial_text = '不可用'
        try:
            status = self.status()
            if status['emergency_stop_latched']:
                raise Unavailable('全局急停尚未解除')
            if (status['task_active'] or status['pickplace_active'] or
                    status.get('target_motion_active') or not status['gripper']):
                raise Unavailable('夹爪服务不可用，或杯子任务节点正在运行')
            goal = GripperCommand.Goal()
            if command == 'width':
                if position_mm is None or not np.isfinite(float(position_mm)):
                    raise ValueError('请输入有限的目标开口毫米数')
                position = float(position_mm) / 1000
                maximum = float(self.gripper_config['maximum_width'])
                if not 0 <= position <= maximum:
                    raise ValueError(f'目标开口必须在 0–{maximum * 1000:.1f} mm')
                if not self.hand_move.server_is_ready():
                    raise Unavailable('指定开口动作接口 /robot/gripper_move 离线')
                goal.command.position = position
                goal.command.max_effort = 0.0
                client = self.hand_move
            elif command == 'open':
                goal.command.position = float(self.gripper_config['maximum_width'])
                goal.command.max_effort = 0.0
                client = self.hand_move if self.hand_move.server_is_ready() else self.hand
            else:
                effort = (float(force_n) if force_n is not None else
                          float(self.gripper_config['maximum_force']))
                if not np.isfinite(effort) or not 1 <= effort <= float(self.gripper_config['maximum_force']):
                    raise ValueError('夹持力超出 real_robot.yaml 的配置范围')
                goal.command.position = 0.0
                goal.command.max_effort = effort
                client = self.hand
            try:
                initial_pose, _ = self.current_flange_pose()
                initial_text = ', '.join(f'{value * 1000:.1f}' for value in initial_pose)
            except Unavailable:
                initial_pose = None
                initial_text = '不可用'
            started = time.monotonic()
            self.add_log(
                f'夹爪动作 {command} 开始 · 末端初始 XYZ '
                f'[{initial_text}] mm')
            handle = self.wait(client.send_goal_async(goal), 4)
            if not handle.accepted:
                raise Unavailable('夹爪 adapter 拒绝目标，请检查夹爪是否已启用')
            response = self.wait(handle.get_result_async(), 14)
            if response.status != GoalStatus.STATUS_SUCCEEDED:
                raise Unavailable('夹爪动作未成功，请查看 adapter 日志')
            result = {'width_mm': response.result.position * 1000,
                      'stalled': bool(response.result.stalled)}
            try:
                final_pose, _ = self.current_flange_pose()
                final_text = ', '.join(f'{value * 1000:.1f}' for value in final_pose)
            except Unavailable:
                final_text = '不可用'
            self.add_log(
                f'夹爪动作 {command} 完成，反馈开口 {result["width_mm"]:.1f} mm · '
                f'末端初始 XYZ [{initial_text}] mm · 末端结束 XYZ [{final_text}] mm · '
                f'用时 {time.monotonic() - started:.1f} s')
            return result
        except Exception as exc:
            if started is not None:
                self.add_log(
                    f'夹爪动作 {command} 失败：{exc} · 末端初始 XYZ '
                    f'[{initial_text}] mm · 用时 {time.monotonic() - started:.1f} s',
                    'ERROR')
            raise
        finally:
            self.gripper_lock.release()

    @staticmethod
    def model_depth_mm(frame, scale, diagnostic=False):
        k = frame['k']
        request = {'command': 'perceive', 'pose_unit': 'mm',
                   'frame_id': 'diag' if diagnostic else 'client', 'views': [{
                       'image_b64': vggt_image(frame['bgr']),
                       'intrinsics': [[k[0, 0], 0, k[0, 2]], [0, k[1, 1], k[1, 2]], [0, 0, 1]],
                       'camera_pose': np.eye(4).tolist()}]}
        if diagnostic:
            request['diagnostic'] = True
        result = vggt_request(request, reset=True)
        status, ratio = result.get('status'), result.get('valid_ratio')
        if 'depth_mm' not in result or (not diagnostic and status != 'OK'):
            return None, status, ratio
        payload = result['depth_mm']
        depth = np.frombuffer(base64.b64decode(payload['data_b64']),
                              dtype=payload['dtype']).reshape(payload['shape']).astype(np.float32)
        scaled = cv2.resize(depth * scale, frame['bgr'].shape[1::-1], interpolation=cv2.INTER_LINEAR)
        return scaled, status, ratio

    def snapshot(self, camera, diagnostic=False):
        if camera not in CAMERA_ROLES:
            raise ValueError('未知相机')
        frame = self.camera_frame(camera)
        transform = self.camera_to_base(camera, frame)
        measured = sensor_depth_z16(frame).astype(np.float32) * 0.1
        scales = json.loads((PACKAGE_DIR / 'vision' / 'vggt_scale.json').read_text())
        scale = float(scales[camera])
        start = time.monotonic()
        error = None
        try:
            depth, status, ratio = self.model_depth_mm(frame, scale, diagnostic)
        except Unavailable as exc:
            depth, status, ratio, error = None, None, None, str(exc)
        valid_sensor = measured[(measured > 50) & (measured < 2500)]
        result = {'camera': camera, 'diagnostic': diagnostic, 'rgb': base64.b64encode(frame['jpeg']).decode('ascii'),
                  'measured': colorize_depth_mm(measured), 'model': None, 'scale': scale,
                  'sensor_median_mm': round(float(np.median(valid_sensor)), 1) if valid_sensor.size else None,
                  'median_mm': None, 'coverage': None, 'valid_ratio': ratio, 'model_status': status,
                  'latency_s': round(time.monotonic() - start, 2), 'time': time.strftime('%H:%M:%S')}
        if depth is None:
            result['model_error'] = error or f'VGGT 没有返回可用深度（{status or "无状态"}）'
            return result
        upper_mm = 8000 if diagnostic else 2500
        valid = depth[np.isfinite(depth) & (depth > 50) & (depth < upper_mm)]
        result.update(model=colorize_depth_mm(depth, 50, upper_mm),
                      median_mm=round(float(np.median(valid)), 1) if valid.size else None,
                      coverage=round(valid.size / depth.size, 3))
        result['cloud'] = self.cloud(frame, depth, transform, diagnostic)
        return result

    def localization_model_depth(self, frame, camera='fixed'):
        scales = json.loads((PACKAGE_DIR / 'vision' / 'vggt_scale.json').read_text())
        depth, status, _ = self.model_depth_mm(frame, float(scales[camera]))
        if depth is None:
            raise Unavailable(f'VGGT 没有返回可用深度（{status or "无状态"}）')
        return depth


class Handler(BaseHTTPRequestHandler):
    assets = {'/': ('index.html', 'text/html; charset=utf-8'),
              '/style.css': ('style.css', 'text/css'),
              '/app.js': ('app.js', 'text/javascript')}

    def write(self, status, content, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(content)

    def write_json(self, status, content):
        self.write(status, json.dumps(content, ensure_ascii=False, allow_nan=False).encode(),
                   'application/json; charset=utf-8')

    def dispatch(self, method):
        url = urlsplit(self.path)
        path = url.path
        node = self.server.node
        if method == 'GET':
            if path in self.assets:
                filename, content_type = self.assets[path]
                return self.write(200, (UI_DIR / filename).read_bytes(), content_type)
            if path.startswith('/frame/'):
                frame = node.frame(path.removeprefix('/frame/'), max_age=12, allow_text_frame=True)
                return self.write(200, frame['jpeg'], 'image/jpeg')
            if path == '/api/snapshot':
                query = parse_qs(url.query)
                camera = query.get('cam', ['fixed'])[0]
                diagnostic = query.get('diag', ['0'])[0] == '1'
                return self.write_json(200, node.snapshot(camera, diagnostic))
            if path == '/api/mv/last':
                return self.write_json(200, {'result': node.multi_result})
            if path == '/api/logs':
                after = int(parse_qs(url.query).get('after', ['0'])[0])
                with node.lock:
                    entries = [entry for entry in node.logs if entry['id'] > after]
                    last_id = node.log_id
                return self.write_json(200, {'entries': entries, 'last_id': last_id})
            if path == '/api/vision/status':
                return self.write_json(200, node.detector_service_status())
            if path == '/api/cup-grasp/scan-status':
                target = parse_qs(url.query).get('target', ['cup'])[0]
                key = 'chips_scan' if target == 'chips' else 'cup_scan'
                state = node.status()[key]
                return self.write_json(200, state or {'state': 'idle'})
            if path == '/api/pickplace/status':
                return self.write_json(200, node.pickplace_state)
            reads = {'/api/status': node.status,
                     '/api/target-motion/current-tcp': node.current_rotation_tcp}
            if path in reads:
                return self.write_json(200, reads[path]())
            if path == '/api/detection':
                target = parse_qs(url.query).get('target', ['cup'])[0]
                return self.write_json(200, node.detection(target))
        if method == 'POST':
            if self.headers.get('Origin') != f'http://{self.headers.get("Host")}':
                return self.write_json(403, {'error': '请从本机控制台页面发起操作'})
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 2_000_000:
                raise ValueError('请求数据长度无效')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('请求格式无效')
            if path == '/api/point':
                return self.write_json(200, node.point(body))
            if path == '/api/locate-text':
                return self.write_json(200, node.locate_text(
                    body.get('phrase'), body.get('source', 'rs'), body.get('camera', 'fixed')))
            if path == '/api/hover':
                return self.write_json(200, node.hover(body))
            if path == '/api/vision/service':
                return self.write_json(200, node.detector_service(body.get('action')))
            if path == '/api/pickplace/preview':
                return self.write_json(200, node.preview_pickplace(body))
            if path == '/api/target-motion/preview':
                return self.write_json(200, node.preview_target_motion(body))
            if path == '/api/target-motion/execute':
                return self.write_json(200, node.execute_target_motion(body))
            if path == '/api/cup-grasp/start':
                return self.write_json(200, node.start_cup_grasp(body))
            if path == '/api/cup-grasp/scan':
                return self.write_json(200, node.request_cup_scan(body.get('target', 'cup')))
            if path == '/api/cup-grasp/reset':
                return self.write_json(200, node.reset_cup_grasp(body.get('target', 'cup')))
            if path == '/api/crucible/scan':
                return self.write_json(200, node.scan_crucibles())
            if path == '/api/crucible/start':
                return self.write_json(200, node.start_crucible_task(body))
            if path == '/api/crucible/reset':
                return self.write_json(200, node.reset_crucible_grasp())
            if path == '/api/pickplace/execute':
                return self.write_json(200, node.execute_pickplace(body))
            if path == '/api/pickplace/estop':
                return self.write_json(200, node.emergency_stop_pickplace())
            if path == '/api/emergency-stop':
                return self.write_json(200, node.emergency_stop_all())
            if path == '/api/emergency-stop/reset':
                return self.write_json(200, node.reset_emergency_stop())
            if path == '/api/robot/restore-initial-pose':
                return self.write_json(200, node.restore_initial_robot_pose())
            if path == '/api/mv/capture':
                return self.write_json(200, node.capture_multi(body))
            if path == '/api/cloudclick':
                return self.write_json(200, node.record_cloud_click(body))
            if path == '/api/gripper':
                return self.write_json(200, node.gripper(
                    body['command'], body.get('position_mm'), body.get('force_n')))
            if path == '/api/gripper/estimate-width':
                return self.write_json(200, node.estimate_gripper_width(body))
        return self.write_json(404, {'error': '接口不存在'})

    def handle_request(self, method):
        try:
            try:
                request_host = urlsplit(
                    f"//{self.headers.get('Host', '')}").hostname
            except ValueError:
                request_host = None
            if request_host not in {'127.0.0.1', 'localhost', '::1'}:
                return self.write_json(403, {'error': '控制台仅接受本机地址'})
            self.dispatch(method)
        except Unavailable as exc:
            self.server.node.add_log(str(exc), 'WARN')
            self.write_json(409, {'error': str(exc)})
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.server.node.add_log(str(exc), 'WARN')
            self.write_json(400, {'error': str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.server.node.get_logger().error(str(exc))
            self.server.node.add_log(f'HTTP 请求失败：{exc}', 'ERROR')
            self.write_json(500, {'error': '处理失败，详情见控制台终端'})

    def do_GET(self):
        self.handle_request('GET')

    def do_POST(self):
        self.handle_request('POST')

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8090)
    parser.add_argument('--open-browser', choices=('true', 'false'), default='false')
    parser.add_argument('--profile', type=Path,
                        default=PACKAGE_DIR / 'config' / 'real_robot.yaml')
    parser.add_argument('--crucible-vision-mode', choices=('single', 'dual'), default='dual')
    args = parser.parse_args()
    config = yaml.safe_load(args.profile.read_text())
    rclpy.init()
    node = Console(config, args.crucible_vision_mode)

    def spin():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
            server.node = node
            port = server.server_port
            spinner = threading.Thread(target=spin, daemon=True)
            spinner.start()
            url = f'http://127.0.0.1:{port}'
            print(f'FR3 UI {url}', flush=True)
            if args.open_browser == 'true' and (
                    os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or
                    os.environ.get('BROWSER')):
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if rclpy.ok():
                    rclpy.shutdown()
                spinner.join(timeout=2)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
