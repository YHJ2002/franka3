"""
检测服务 (ZMQ REP) —— Franka/fudan 平台版（移植自 dobot mydemo，2026-11-03）
接收 GUI/客户端发来的彩色图 + 深度图 + 手眼信息 + 机械臂位姿 + 目标物品列表，
返回检测到物品的世界坐标（Franka 基座系, mm）。

启动: 由 stack/start_stack.sh 拉起（cwd 需在 Grounded-SAM-2，脚本内已自理）

与 dobot 版的差异:
  - 端口 5560（5555-5558 被 franka-interface / Robotiq 桥占用）
  - 相机寻址: "camera" ∈ {"fixed", "wrist"}（替代 dobot 双臂 "hand"）
      fixed = 固定支架相机(eye-to-hand), 外参文件直接是 T_cam2base, 不需要位姿
      wrist = 腕部相机(eye-in-hand), 外参文件是 T_cam2flange, 需当前 O_T_EE
  - 机械臂位姿: 新增 "T_gripper2base_m"（4x4, 米, 行主序, Franka last_eef_pose）
      兼容旧 "robot_pose" [X,Y,Z,Rx,Ry,Rz] mm+deg（dobot xtrainer 格式）
  - 物品注册: OBJECT_CONFIGS 之外可叠加 objects.json（无需改代码即可加新物品）

返回格式 (JSON):
    [["object name", x, y, z], ...]   坐标单位: mm，Franka 基座系
"""

import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import json
import base64
import time
from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2
import zmq
import torch
import supervision as sv
from pathlib import Path

# ── 路径设置 ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT   = SCRIPT_DIR / "third_party" / "Grounded-SAM-2"
HANDEYE_DIR = SCRIPT_DIR / "handeye"
OBJECTS_JSON = SCRIPT_DIR / "objects.json"   # 叠加式物品注册（优先于内置默认）

sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

from torchvision.ops import box_convert, nms as tv_nms
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from grounding_dino.groundingdino.util.inference import Model, load_model, load_image, predict

# ── 全局配置 ──────────────────────────────────────────────────────────────────
ZMQ_ADDR = os.environ.get("DS_ZMQ_ADDR", "tcp://*:5560")

SAM2_CHECKPOINT   = str(REPO_ROOT / "checkpoints" / "sam2.1_hiera_large.pt")
SAM2_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
GDINO_CONFIG      = "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CHECKPOINT  = str(REPO_ROOT / "gdino_checkpoints" / "groundingdino_swint_ogc.pth")

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = SCRIPT_DIR / "outputs" / "detect_server"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ── VGGT 深度源接入 ──────────────────────────────────────────────────────────
MA_DEPTH_SOURCE = os.environ.get("MA_DEPTH_SOURCE", "realsense")   # realsense | mapanything | vggt
MA_SERVER_ADDR  = os.environ.get("MA_SERVER", "tcp://localhost:5561")
MA_TIMEOUT_MS   = int(os.environ.get("MA_TIMEOUT_MS", "60000"))
_MA_SCALE_FILE  = SCRIPT_DIR / "ma_scale.json"     # sv_calibration.py 写入, 热读取


def _ma_scale() -> float:
    """优先 ma_scale.json（sv_calibration 热更新），缺省回退环境变量。"""
    try:
        return float(json.loads(_MA_SCALE_FILE.read_text())["scale"])
    except Exception:
        return float(os.environ.get("MA_SCALE", "1.0"))


VGGT_SERVER_ADDR = os.environ.get("VGGT_SERVER", "tcp://localhost:5563")
_VGGT_SCALE_FILE = SCRIPT_DIR / "vggt_scale.json"


def _vggt_scale(camera: str) -> float:
    """逐相机尺度: vggt_scale.json {"fixed": s, "wrist": s}，缺省 1.0。"""
    try:
        return float(json.loads(_VGGT_SCALE_FILE.read_text())[camera])
    except Exception:
        return 1.0


def _ma_query_depth(bgr, intrinsics_4, addr=None, scale=None, tag="MA", camera="fixed"):
    """向 perception 服务请求单视图深度（ma_server/vggt_server 同协议）。

    返回 z16 风格 uint16（0.1mm/unit，无效→0），与 D405 深度语义一致，
    可无缝替换 detect() 的 depth 输入；失败返回 None（调用方回退 RealSense）。
    """
    if addr is None:
        addr = MA_SERVER_ADDR
    if scale is None:
        scale = _ma_scale()
    try:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return None
        fx, fy, cx, cy = [float(v) for v in intrinsics_4]
        K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
        req = {
            "command": "perceive",
            "frame_id": "detect_server_ma",
            "pose_unit": "mm",
            "views": [{
                "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                "intrinsics": K,
                "camera_pose": np.eye(4).tolist(),   # images_only 不用位姿，恒等即可
            }],
        }
        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.RCVTIMEO, MA_TIMEOUT_MS)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(addr)
        try:
            sock.send_string(json.dumps({"command": "reset"}))   # 清跨帧一致性状态
            sock.recv_string()
            sock.send_string(json.dumps(req))
            resp = json.loads(sock.recv_string())
        finally:
            sock.close()
        if resp.get("status") != "OK":
            print(f"[{tag}] perceive={resp.get('status')} {str(resp.get('error'))[:80]}")
            return None
        dm = resp["depth_mm"]
        d = np.frombuffer(base64.b64decode(dm["data_b64"]),
                          dtype=dm["dtype"]).reshape(dm["shape"]).astype(np.float32)
        d = cv2.resize(d * scale, (bgr.shape[1], bgr.shape[0]),
                       interpolation=cv2.INTER_LINEAR)
        z16 = np.where(np.isfinite(d) & (d > 0),
                       np.clip(d * 10.0, 0, 65535), 0).astype(np.uint16)
        print(f"[{tag}] 深度就绪: 覆盖率 {(z16 > 0).mean() * 100:.0f}%  scale={scale:.4f} ({camera})")
        return z16
    except Exception as e:  # noqa: BLE001
        print(f"[{tag}] 深度获取失败，回退 RealSense: {type(e).__name__}: {e}")
        return None


# ── 物品配置注册表 ─────────────────────────────────────────────────────────────
# 新增物品：在此处添加一条 ObjectConfig，demo.py 的 TARGET_OBJECTS 里写上名字即可。

@dataclass
class ObjectConfig:
    text_prompt: str            # GroundingDINO 文本提示（末尾加句号）
    box_threshold: float        # 检测框置信度阈值
    text_threshold: float       # 文本匹配阈值
    grasp_top_ratio: float      # top_centroid 策略：取顶部此比例像素的质心
    instances: int = 1          # 场景中预期的实例数
    grasp_strategy: str = "top_centroid"  # "top_centroid" | "dropper_bulb" | "top_face"
    min_aspect_ratio: float = 0.0         # >0 时过滤高/宽比不足的检测框（用于细长物体）
    edge_margin: float = 0.0              # 拒绝贴近图像边缘、可能被截断的检测框
    color_hsv: Optional[tuple] = None     # ((H,S,V)下限, (H,S,V)上限)：只用 mask 内该颜色的像素算抓取点
    min_color_ratio: float = 0.0          # mask 内该颜色像素占比低于此值则丢弃（排除其它颜色的同类物体）

OBJECT_CONFIGS: dict[str, ObjectConfig] = {
    "glass beaker": ObjectConfig(
        text_prompt     = "glass beaker.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 0.6,
        instances       = 2,
    ),
    "cup": ObjectConfig(
        text_prompt     = "cup.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 0.6,
        instances       = 1,
        edge_margin     = 0.03,
    ),
    "chips": ObjectConfig(
        text_prompt     = "bag of potato chips.",
        box_threshold   = 0.25,
        text_threshold  = 0.20,
        grasp_top_ratio = 1.0,
        instances       = 1,
    ),
    "blue cup": ObjectConfig(
        text_prompt     = "blue cup.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 0.6,
        instances       = 1,
        color_hsv       = ((100, 80, 60), (130, 255, 255)),   # 蓝色
        min_color_ratio = 0.30,
    ),
    "yellow cup": ObjectConfig(
        text_prompt     = "yellow cup.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 0.6,
        instances       = 1,
        color_hsv       = ((20, 80, 60), (35, 255, 255)),     # 黄色
        min_color_ratio = 0.30,
    ),
    "glass erlenmeyer flask": ObjectConfig(
        text_prompt     = "glass erlenmeyer flask.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 0.3,
    ),
    "disposable transfer pipette": ObjectConfig(
        text_prompt      = "disposable transfer pipette.",
        box_threshold    = 0.25,
        text_threshold   = 0.20,
        grasp_top_ratio  = 0.4,          
        grasp_strategy   = "dropper_bulb",
        min_aspect_ratio = 1.5,          # 滴管高/宽至少 1.5
    ),
    "plastic water bottle": ObjectConfig(
        text_prompt="plastic water bottle.",
        box_threshold=0.25,
        text_threshold=0.20,
        grasp_top_ratio=0.45,
        min_aspect_ratio=1.30,
    ),
    # 原瓶（氢氧化钠/葡萄糖）：瓶身透明难检测，检测蓝色瓶盖，返回瓶盖 3D 质心
    "blue bottle cap": ObjectConfig(
        text_prompt     = "blue bottle cap.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 1.0,           # 取整个瓶盖 mask 的质心
        instances       = 2,
        color_hsv       = ((95, 80, 30), (135, 255, 255)),   # 顶面背光亮度仅 ~55，V 下限需放到 30；背景 S≈11、黄盖 H≈23 不会混入
        min_color_ratio = 0.3,
    ),
    # 同上，但返回瓶盖顶面圆心：掩码内深度点转到基座系，取最高 TOP_FACE_BAND 内的点（顶面）求平均。
    # 相机从斜上方看时侧壁也在掩码里，整体质心会偏向侧壁一侧；只用顶面点可消除（用于右臂竖直夹瓶盖）
    "blue bottle cap top": ObjectConfig(
        text_prompt     = "blue bottle cap.",
        box_threshold   = 0.30,
        text_threshold  = 0.25,
        grasp_top_ratio = 1.0,
        instances       = 2,
        grasp_strategy  = "top_face",
        color_hsv       = ((95, 80, 30), (135, 255, 255)),
        min_color_ratio = 0.3,
    ),
}
TOP_FACE_BAND = 3.0   # mm

# ── 外置物品注册：objects.json 与内置注册叠加（同名覆盖，改数据不改代码）──────
if OBJECTS_JSON.exists():
    try:
        _ext = json.loads(OBJECTS_JSON.read_text(encoding="utf-8"))
        for _name, _fields in _ext.items():
            OBJECT_CONFIGS[_name] = ObjectConfig(**_fields)
        print(f"[INFO] objects.json 已叠加 {len(_ext)} 个物品: {list(_ext.keys())}")
    except Exception as _e:  # noqa: BLE001
        print(f"[WARN] objects.json 解析失败，忽略: {_e}")


def match_config(label: str, target_configs: dict) -> tuple[str, Optional[ObjectConfig]]:
    """将 GDino 返回的 label 匹配到本次请求的 target_configs 中。"""
    label_lower = label.strip().lower()
    for name, cfg in target_configs.items():
        prompt = cfg.text_prompt.rstrip(".").strip().lower()
        # GDino 对重复提示会返回 "blue bottle cap blue bottle cap" 这类拼接标签；按提示词匹配（同提示的多个配置不要同时请求）
        if name in label_lower or label_lower in name or prompt in label_lower:
            return name, cfg
    return label_lower, None


# ── 模型加载 ──────────────────────────────────────────────────────────────────

def build_models():
    print(f"[INFO] 设备: {DEVICE}")
    print("[INFO] 加载 SAM2...")
    sam2 = build_sam2(SAM2_MODEL_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
    predictor = SAM2ImagePredictor(sam2)
    print("[INFO] 加载 Grounding DINO...")
    gdino = load_model(GDINO_CONFIG, GDINO_CHECKPOINT, device=DEVICE)
    return predictor, gdino


# ── 手眼标定 ──────────────────────────────────────────────────────────────────

def load_handeye(camera: str) -> np.ndarray:
    """加载相机外参 4x4（单位 mm）。
    fixed → T_cam2base（固定支架相机，常量）
    wrist → T_cam2flange（腕部相机，随 O_T_EE 联立）
    """
    path = HANDEYE_DIR / f"hand_eye_{camera}.npy"
    if not path.exists():
        raise FileNotFoundError(f"外参文件不存在: {path}")
    return np.load(str(path))


def pose_to_matrix(pose) -> np.ndarray:
    """
    将机械臂末端位姿 [X, Y, Z, Rx, Ry, Rz]（mm + 度）转为 4x4 齐次矩阵 T_gripper2base。
    旋转顺序：Rz @ Ry @ Rx（固定轴外旋 XYZ，与 click_to_world.py 一致）。
    """
    x, y, z, rx, ry, rz = pose
    rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot = np.array([
        [cy*cz, cz*sx*sy - cx*sz, cx*cz*sy + sx*sz],
        [cy*sz, cx*cz + sx*sy*sz, cx*sy*sz - cz*sx],
        [-sy,   cy*sx,            cx*cy            ]
    ])
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3]  = [x, y, z]
    return T


# ── 抓取点计算 ────────────────────────────────────────────────────────────────

def grasp_point_top_centroid(mask: np.ndarray, depth: np.ndarray,
                              fx: float, fy: float, cx: float, cy: float,
                              top_ratio: float):
    """
    取 mask 顶部 top_ratio 比例区域内所有有效深度像素，
    计算 3D 点云质心作为抓取点。

    返回:
        cam_xyz: np.ndarray shape(3,)，相机坐标系下的 3D 坐标（mm）
        u, v:    对应的像素坐标（用于可视化）
        或 (None, None, None) 若无有效深度。
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None, None

    y_min, y_max = int(ys.min()), int(ys.max())
    y_cut = int(y_min + (y_max - y_min) * top_ratio)
    idx = ys <= y_cut
    top_xs, top_ys = xs[idx], ys[idx]
    if len(top_xs) == 0:
        return None, None, None

    pts_cam = []
    for px, py in zip(top_xs, top_ys):
        d = depth[py, px]
        if d == 0:
            continue
        d_mm = float(d) * 0.1
        pts_cam.append([
            (float(px) - cx) * d_mm / fx,
            (float(py) - cy) * d_mm / fy,
            d_mm,
        ])

    if len(pts_cam) == 0:
        return None, None, None

    cam_xyz = np.array(pts_cam).mean(axis=0)
    u = int(top_xs.mean())
    v = int(top_ys.mean())
    return cam_xyz, u, v


def grasp_point_top_face(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, dist: np.ndarray,
                         T_cam2base: np.ndarray, band: float = TOP_FACE_BAND):
    """顶面圆心：掩码内有效深度像素 -> 基座系 3D，取 z 在最高（95 分位）以下 band 内的点，求平均。
    返回 (cam_xyz, u, v, 顶面点数)。"""
    ys, xs = np.where(mask)
    d = depth[ys, xs].astype(np.float64) * 0.1
    ok = d > 0
    xs, ys, d = xs[ok], ys[ok], d[ok]
    if len(d) < 30:
        return None, None, None, 0
    n = cv2.undistortPoints(np.stack([xs, ys], 1).astype(np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    P = np.c_[n * d[:, None], d]
    Pb = P @ T_cam2base[:3, :3].T + T_cam2base[:3, 3]
    # 顶面可能随瓶子略微倾斜：先取最高 10mm 内的点做 RANSAC 平面拟合，再取离平面 band/2 内的点为顶面
    cand = Pb[Pb[:, 2] > np.percentile(Pb[:, 2], 95) - 10.0]
    rng = np.random.default_rng(0)
    best, best_n = None, -1
    for _ in range(200):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        nv = np.cross(b - a, c - a)
        if np.linalg.norm(nv) < 1e-6:
            continue
        nv /= np.linalg.norm(nv)
        if abs(nv[2]) < 0.94:                      # 顶面法向与竖直夹角 < 20°
            continue
        cnt = int((np.abs((cand - a) @ nv) < band / 2).sum())
        if cnt > best_n:
            best, best_n = (a, nv), cnt
    if best is None:
        z_top = np.percentile(Pb[:, 2], 95)
        sel = Pb[:, 2] > z_top - band
    else:
        sel = np.abs((Pb - best[0]) @ best[1]) < band / 2
    c_b = np.array([*Pb[sel, :2].mean(0), np.median(Pb[sel, 2])])
    c_cam = np.linalg.inv(T_cam2base) @ np.append(c_b, 1.0)
    uv = cv2.projectPoints(c_cam[:3].reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
    return c_cam[:3], int(round(uv[0])), int(round(uv[1])), int(sel.sum())


def grasp_point_dropper_bulb(mask: np.ndarray, depth: np.ndarray,
                              fx: float, fy: float, cx: float, cy: float,
                              top_ratio: float = 0.20):
    """
    滴管胶头抓取点：取 mask 顶部 top_ratio 比例区域内所有有效深度像素的质心。

    橡皮球位于滴管最顶端，直接截取顶部区域比"最宽行"判断更稳定，
    避免夹持架等中间结构干扰。top_ratio 由 ObjectConfig.grasp_top_ratio 传入。
    返回: cam_xyz, u, v  或  (None, None, None)
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None, None

    y_min, y_max = int(ys.min()), int(ys.max())
    y_cut = int(y_min + (y_max - y_min) * top_ratio)

    idx = ys <= y_cut
    top_xs, top_ys = xs[idx], ys[idx]
    if len(top_xs) == 0:
        return None, None, None

    pts_cam = []
    for px, py in zip(top_xs, top_ys):
        d = depth[py, px]
        if d == 0:
            continue
        d_mm = float(d) * 0.1
        pts_cam.append([
            (float(px) - cx) * d_mm / fx,
            (float(py) - cy) * d_mm / fy,
            d_mm,
        ])

    if not pts_cam:
        return None, None, None

    cam_xyz = np.array(pts_cam).mean(axis=0)
    u = int(top_xs.mean())
    v = int(top_ys.mean())
    return cam_xyz, u, v


# ── 检测推理 ──────────────────────────────────────────────────────────────────

def load_intrinsics(camera: str):
    """相机内参 (K, dist)。优先用棋盘格标定 npz；无则 None（调用方用请求内参）。
    文件名: handeye/intrinsics_{camera}_*.npz"""
    files = sorted(HANDEYE_DIR.glob(f"intrinsics_{camera}_*.npz"))
    if not files:
        return None
    d = np.load(str(files[-1]))
    print(f"[INFO] 相机内参已加载: {camera} <- {files[-1].name}  fx={d['K'][0, 0]:.1f}")
    return d["K"], d["dist"]


def locate_text(bgr, phrase, gdino):
    """Find image boxes for a text prompt independently of the grasp registry."""
    boxes, scores, labels = predict(
        model=gdino, image=Model.preprocess_image(bgr), caption=phrase,
        box_threshold=0.30, text_threshold=0.25, device=DEVICE,
    )
    if not len(boxes):
        return []
    h, w = bgr.shape[:2]
    xyxy = box_convert(boxes * torch.tensor([w, h, w, h]), 'cxcywh', 'xyxy')
    xyxy[:, ::2].clamp_(0, w - 1)
    xyxy[:, 1::2].clamp_(0, h - 1)
    return [{'label': labels[i].strip() or phrase, 'box': xyxy[i].tolist()}
            for i in tv_nms(xyxy, scores, iou_threshold=0.5).tolist()
            if xyxy[i, 2] > xyxy[i, 0] and xyxy[i, 3] > xyxy[i, 1]]


def detect(bgr: np.ndarray, depth: np.ndarray,
           intrinsics: list,
           predictor, gdino,
           T_cam2gripper: np.ndarray, T_gripper2base: np.ndarray,
           targets: list,
           save_stem: Path = None,
           return_masks: bool = False,
           cam_cal=None) -> list:
    """
    对一帧彩色图做检测+分割，返回 [["物品名", x_mm, y_mm, z_mm], ...] (世界坐标)。

    targets: 本次要检测的物品名列表，需在 OBJECT_CONFIGS 中注册，例如 ["glass beaker"]。
             多物品时 GroundingDINO 会在同一张图中同时检测。
    return_masks: 为 True 时每项追加第 5 个元素：分割掩码（PNG base64）；深度无效的目标也返回，坐标为 None。
    """
    fx, fy, cx, cy = intrinsics

    # 校验 targets，收集有效配置
    target_configs = {}
    for t in targets:
        if t in OBJECT_CONFIGS:
            target_configs[t] = OBJECT_CONFIGS[t]
        else:
            print(f"[WARN] 未知物品 '{t}'，请在 OBJECT_CONFIGS 中注册")
    if not target_configs:
        return []

    # 组合 GroundingDINO 文本提示
    # 同一物品重复 instances 次，让 GDino 为每个实例分配独立的检测槽位
    combined_prompt = " ".join(
        " ".join([cfg.text_prompt] * cfg.instances)
        for cfg in target_configs.values()
    )
    box_thresh  = min(cfg.box_threshold  for cfg in target_configs.values())
    text_thresh = min(cfg.text_threshold for cfg in target_configs.values())

    # 保存临时图片供 load_image 使用
    tmp = str(SCRIPT_DIR / "_tmp_detect.jpg")
    cv2.imwrite(tmp, bgr)
    image_source, image_tensor = load_image(tmp)
    os.remove(tmp)

    h, w = image_source.shape[:2]

    # GroundingDINO 检测
    boxes, confidences, labels = predict(
        model=gdino,
        image=image_tensor,
        caption=combined_prompt,
        box_threshold=box_thresh,
        text_threshold=text_thresh,
        device=DEVICE,
    )
    if len(boxes) == 0:
        return []

    boxes_px    = boxes * torch.tensor([w, h, w, h])
    input_boxes = box_convert(boxes_px, in_fmt="cxcywh", out_fmt="xyxy").numpy()

    # Reject truncated cups and apply optional object-specific shape filters.
    valid_idx = []
    for i, (box, label) in enumerate(zip(input_boxes, labels)):
        _, cfg_i = match_config(label, target_configs)
        if cfg_i is not None and cfg_i.edge_margin > 0:
            margin_x = w * cfg_i.edge_margin
            margin_y = h * cfg_i.edge_margin
            if (box[0] < margin_x or box[1] < margin_y
                    or box[2] > w - margin_x or box[3] > h - margin_y):
                print(f"  [SKIP] '{label}' detection touches the image boundary")
                continue
        if cfg_i is not None and cfg_i.min_aspect_ratio > 0:
            bw = float(box[2] - box[0])
            bh = float(box[3] - box[1])
            if bw > 0 and bh / bw < cfg_i.min_aspect_ratio:
                print(f"  [SKIP] '{label}' 高宽比 {bh/bw:.2f} < {cfg_i.min_aspect_ratio:.1f}，跳过")
                continue
        valid_idx.append(i)
    if not valid_idx:
        return []
    input_boxes = input_boxes[valid_idx]
    labels      = [labels[i] for i in valid_idx]

    # NMS：先做标准 IoU NMS，再用 IoMin 去除被大框包裹的小框
    if len(input_boxes) > 1:
        scores = confidences[torch.tensor(valid_idx)].float()
        boxes_t = torch.tensor(input_boxes, dtype=torch.float32)

        # 标准 IoU NMS
        keep = tv_nms(boxes_t, scores, iou_threshold=0.5).tolist()

        # IoMin 过滤：交集/较小框面积 > 0.8 则去除置信度低的
        keep_set = list(keep)
        i = 0
        while i < len(keep_set):
            j = i + 1
            while j < len(keep_set):
                bi = input_boxes[keep_set[i]]
                bj = input_boxes[keep_set[j]]
                ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area_i = (bi[2] - bi[0]) * (bi[3] - bi[1])
                area_j = (bj[2] - bj[0]) * (bj[3] - bj[1])
                io_min = inter / (min(area_i, area_j) + 1e-6)
                if io_min > 0.8:
                    # 去除置信度低的那个
                    if scores[keep_set[i]] >= scores[keep_set[j]]:
                        keep_set.pop(j)
                    else:
                        keep_set.pop(i)
                        j = i + 1
                        continue
                j += 1
            i += 1

        input_boxes = input_boxes[keep_set]
        labels      = [labels[i] for i in keep_set]

    # SAM2 分割
    with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16):
        predictor.set_image(image_source)
        masks, _, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_boxes,
            multimask_output=False,
        )
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    results      = []
    grasp_points = []   # [(u, v)] 用于可视化
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    for label, mask in zip(labels, masks):
        obj_name, cfg = match_config(label, target_configs)
        if cfg is None:
            print(f"  [SKIP] GDino 返回 '{label}'，不在本次目标列表中")
            continue

        # 颜色过滤：只保留 mask 内指定颜色的像素
        if cfg.color_hsv is not None:
            mask_bool = mask.astype(bool)
            color = cv2.inRange(hsv, np.array(cfg.color_hsv[0]), np.array(cfg.color_hsv[1])) > 0
            ratio = (mask_bool & color).sum() / max(mask_bool.sum(), 1)
            if ratio < cfg.min_color_ratio:
                print(f"  [SKIP] '{label}' 颜色像素占比 {ratio:.2f} < {cfg.min_color_ratio}，跳过")
                continue
            mask = mask_bool & color

        top_face = cfg.grasp_strategy == "top_face"
        if top_face:
            if cam_cal is not None:
                K_, dist_ = cam_cal
            else:
                K_, dist_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.zeros(5)
            cam_xyz, u, v, n_top = grasp_point_top_face(mask, depth, K_, dist_, T_gripper2base @ T_cam2gripper)
            print(f"  [顶面] 顶面点 {n_top} 个")
        elif cfg.grasp_strategy == "dropper_bulb":
            cam_xyz, u, v = grasp_point_dropper_bulb(mask, depth, fx, fy, cx, cy,
                                                      cfg.grasp_top_ratio)
        else:
            cam_xyz, u, v = grasp_point_top_centroid(
                mask, depth, fx, fy, cx, cy, cfg.grasp_top_ratio
            )
        if cam_xyz is None:
            if return_masks:
                ok_png, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
                results.append([obj_name, None, None, None, base64.b64encode(png.tobytes()).decode("ascii")])
                print(f"  [检测] {obj_name}  深度无效，仅返回掩码")
                continue
            print(f"  [WARN] {obj_name} 无有效抓取点（深度缺失或 mask 分析失败），跳过")
            continue

        if cam_cal is not None and not top_face:
            # 用标定内参（含畸变）重新反投影：像素 (u, v) + 深度 Z
            xn, yn = cv2.undistortPoints(np.array([[[float(u), float(v)]]]), cam_cal[0], cam_cal[1]).ravel()
            cam_xyz = np.array([xn * cam_xyz[2], yn * cam_xyz[2], cam_xyz[2]])
        P_cam     = np.append(cam_xyz, 1.0)
        P_gripper = T_cam2gripper @ P_cam
        P_base    = T_gripper2base @ P_gripper
        x, y, z   = P_base[:3]

        results.append([obj_name, round(float(x), 2), round(float(y), 2), round(float(z), 2)])
        if return_masks:
            ok_png, png = cv2.imencode(".png", mask.astype(np.uint8) * 255)
            results[-1].append(base64.b64encode(png.tobytes()).decode("ascii"))
        grasp_points.append((u, v))
        print(f"  [检测] {obj_name}  像素({u},{v})")
        print(f"    P_cam     = ({cam_xyz[0]:.1f}, {cam_xyz[1]:.1f}, {cam_xyz[2]:.1f}) mm")
        print(f"    P_gripper = ({P_gripper[0]:.1f}, {P_gripper[1]:.1f}, {P_gripper[2]:.1f}) mm")
        print(f"    P_base    = ({x:.1f}, {y:.1f}, {z:.1f}) mm")

    # ── 保存结果 ─────────────────────────────────────────────────────────────
    if save_stem is not None and len(results) > 0:
        ann_img = bgr.copy()
        det = sv.Detections(xyxy=input_boxes, mask=masks.astype(bool))
        ann_img = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(ann_img, det)
        ann_img = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX).annotate(ann_img, det)
        for (gu, gv), item in zip(grasp_points, [r for r in results if r[1] is not None]):
            cv2.drawMarker(ann_img, (gu, gv), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(ann_img,
                        f"{item[0]} ({item[1]:.0f},{item[2]:.0f},{item[3]:.0f})mm",
                        (gu + 6, gv - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(save_stem) + "_annotated.jpg", ann_img)

        valid = depth[depth > 0].astype(np.float32)
        if len(valid) > 0:
            lo = float(np.percentile(valid, 5))
            hi = float(np.percentile(valid, 95))
            hi = hi if hi > lo else lo + 1.0
            depth_norm = np.clip((depth.astype(np.float32) - lo) / (hi - lo), 0, 1)
            depth_vis  = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
            cv2.imwrite(str(save_stem) + "_depth.jpg", depth_vis)

        with open(str(save_stem) + "_result.json", "w", encoding="utf-8") as f:
            json.dump([r[:4] for r in results], f, ensure_ascii=False, indent=2)

        print(f"  [保存] {save_stem}_annotated.jpg / _depth.jpg / _result.json")

    return results


# ── ZMQ 服务主循环 ────────────────────────────────────────────────────────────

def main():
    predictor, gdino = build_models()

    handeye, cam_cal = {}, {}
    for camera in ("fixed", "wrist"):
        cam_cal[camera] = load_intrinsics(camera)
        try:
            handeye[camera] = load_handeye(camera)
            kind = "T_cam2base" if camera == "fixed" else "T_cam2flange"
            print(f"[INFO] 外参已加载: {camera} ({kind})")
        except FileNotFoundError as e:
            print(f"[WARN] {e}")

    context = zmq.Context()
    socket  = context.socket(zmq.REP)
    socket.bind(ZMQ_ADDR)
    print(f"[INFO] 检测服务已启动，监听 {ZMQ_ADDR}")
    print(f"[INFO] 已注册物品: {list(OBJECT_CONFIGS.keys())}")

    req_count = 0
    while True:
        try:
            msg = socket.recv()
            req = json.loads(msg.decode("utf-8"))

            if req.get("command") == "locate_text":
                phrase = req.get("phrase")
                if not isinstance(phrase, str) or not 0 < len(phrase.strip()) <= 200:
                    raise ValueError("请输入 1–200 字符的目标描述")
                color_bytes = base64.b64decode(req["color"], validate=True)
                bgr = cv2.imdecode(np.frombuffer(color_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("彩色图无法解码")
                socket.send_json({"status": "OK", "detections": locate_text(bgr, phrase, gdino)})
                continue

            camera      = req.get("camera", req.get("hand", "fixed"))
            intrinsics  = req["intrinsics"]
            targets     = req.get("targets", ["glass beaker"])

            if "color" in req:
                color_bytes = base64.b64decode(req["color"])
                bgr = cv2.imdecode(np.frombuffer(color_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            else:   # 探活请求（无图像）
                if not targets:
                    socket.send(json.dumps([]).encode("utf-8"))
                    continue
                raise ValueError("请求缺少 color 字段")

            if "depth" in req:   # 无深度帧也可（MA 深度源时）
                depth_bytes = base64.b64decode(req["depth"])
                depth       = np.frombuffer(depth_bytes, dtype=np.uint16).reshape(req["depth_shape"])
            else:
                depth = np.zeros(bgr.shape[:2], dtype=np.uint16)

            # VGGT depth is returned in 0.1 mm units for compatibility with the detector.
            if MA_DEPTH_SOURCE == "vggt":
                vg_depth = _ma_query_depth(bgr, intrinsics,
                                           addr=VGGT_SERVER_ADDR,
                                           scale=_vggt_scale(camera), tag="VGGT",
                                           camera=camera)
                if vg_depth is not None:
                    depth = vg_depth
            elif MA_DEPTH_SOURCE == "mapanything":
                ma_depth = _ma_query_depth(bgr, intrinsics)
                if ma_depth is not None:
                    depth = ma_depth

            if camera not in handeye:
                print(f"[WARN] 外参未加载: {camera}（先跑手眼标定）")
                socket.send(json.dumps([]).encode("utf-8"))
                continue

            T_cam2gripper = handeye[camera]

            # 位姿来源: ① Franka 4x4(米) ② dobot 兼容 [X,Y,Z,Rx,Ry,Rz] mm+deg ③ fixed 相机可省略
            if "T_gripper2base_m" in req:
                T_gripper2base = np.array(req["T_gripper2base_m"], dtype=np.float64).reshape(4, 4)
                T_gripper2base[:3, 3] *= 1000.0          # m → mm
            elif "robot_pose" in req:
                T_gripper2base = pose_to_matrix(req["robot_pose"])
            elif camera == "fixed":
                T_gripper2base = np.eye(4)               # T_cam2base 已含全部变换
            else:
                raise ValueError(f"wrist 相机需要 T_gripper2base_m 或 robot_pose")

            print(f"\n[INFO] 请求 #{req_count}  camera={camera}  targets={targets}")
            save_stem = None
            if (req.get("response_format") != "ros"
                    or bool(req.get("save_outputs", False))):
                save_stem = SAVE_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{req_count:04d}"
            req_count += 1

            result = detect(bgr, depth, intrinsics,
                            predictor, gdino,
                            T_cam2gripper, T_gripper2base,
                            targets=targets,
                            save_stem=save_stem,
                            return_masks=bool(req.get("return_masks", False)),
                            cam_cal=cam_cal.get(camera))

            if req.get("response_format") == "ros":
                depth_mm = np.where(
                    np.isfinite(depth) & (depth > 0),
                    np.clip(np.rint(depth.astype(np.float32) * 0.1), 0, 65535),
                    0,
                ).astype(np.uint16)
                response = {
                    "status": "OK",
                    "detections": result,
                    "depth_mm": {
                        "encoding": "16UC1",
                        "shape": list(depth_mm.shape),
                        "data_b64": base64.b64encode(
                            np.ascontiguousarray(depth_mm).tobytes()).decode("ascii"),
                    },
                }
                socket.send_json(response)
            else:
                socket.send(json.dumps(result).encode("utf-8"))

        except Exception as e:
            import traceback
            print(f"[ERROR] {e}\n{traceback.format_exc()}")
            socket.send(json.dumps({"error": str(e)}).encode("utf-8"))


if __name__ == "__main__":
    main()
