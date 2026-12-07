#!/usr/bin/env python
"""VGGT-Omega 1B-512 单目深度服务 —— 端口 5563。

协议与 ma_server(5561)/da3_server(5562) 兼容:
    {"command": "reset"}
    {"command": "perceive", "views": [{"image_b64", "intrinsics", "camera_pose"}], "diagnostic": bool}
        → {"status": "OK"/"UNSAFE", "valid_ratio": float,
           "depth_mm": {"data_b64", "dtype", "shape"}, "model": "vggt-omega-1b-512"}

语义同款: workspace_mm=(100,1500) 超范围置 NaN; valid_ratio<0.30 → UNSAFE。
深度单位 mm, float32, 尺寸与输入图一致。

VGGT_BF16=0（默认）: fp32 权重 + bf16 autocast 前向，常驻 ~4.5GB，
数值与离线评测一致。（整模型 .to(bf16) 不可用：模型内部有运行时生成的
fp32 张量，layer_norm 会报 dtype 错。）
"""
import base64
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

PORT = os.environ.get("VGGT_PORT", "5563")
VISION_DIR = Path(__file__).resolve().parent
WEIGHTS = os.environ.get(
    "VGGT_WEIGHTS", str(VISION_DIR / "weights" / "vggt_omega_1b_512.pt"))
sys.path.insert(0, str(VISION_DIR / "third_party" / "vggt-omega"))
WORKSPACE_MM = (100.0, 1500.0)
MIN_VALID_RATIO = 0.30
RES = 512

import cv2  # noqa: E402
import torch  # noqa: E402
import zmq  # noqa: E402
from vggt_omega.models import VGGTOmega  # noqa: E402
from vggt_omega.utils.load_fn import load_and_preprocess_images  # noqa: E402

print("[vggt_server] 加载模型...", flush=True)
_t0 = time.time()
_model = VGGTOmega().to("cuda").eval()
_sd = torch.load(WEIGHTS, map_location="cpu")
if isinstance(_sd, dict) and "model" in _sd:
    _sd = _sd["model"]
_model.load_state_dict(_sd)
del _sd
print(f"[vggt_server] 模型加载完成 ({time.time()-_t0:.0f}s, fp32+bf16-autocast)", flush=True)


def infer_depth_mm(bgr: np.ndarray) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        p = f.name
    cv2.imwrite(p, bgr)
    try:
        images = load_and_preprocess_images([p], image_resolution=RES).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = _model(images)
        d = pred["depth"][0, 0].float().cpu().numpy() * 1000.0  # m → mm, 参考视角
        if d.ndim == 3:  # (H,W,1) → (H,W)
            d = d[..., 0]
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
    finally:
        os.unlink(p)
    return cv2.resize(d, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


def handle_perceive(req: dict) -> dict:
    resp = {"model": "vggt-omega-1b-512"}
    try:
        views = req.get("views") or []
        if not views:
            return {"status": "ERROR", "error": "views 为空", **resp}
        v = views[0]
        buf = np.frombuffer(base64.b64decode(v["image_b64"]), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return {"status": "ERROR", "error": "image_b64 解码失败", **resp}
        depth = infer_depth_mm(img)
        if not bool(req.get("diagnostic", False)):
            lo, hi = WORKSPACE_MM
            bad = (depth < lo) | (depth > hi)
            depth = depth.copy()
            depth[bad & np.isfinite(depth)] = np.nan
        vr = float(np.isfinite(depth).mean()) if depth.size else 0.0
        ok = vr >= MIN_VALID_RATIO
        resp.update(
            status="OK" if ok else "UNSAFE",
            valid_ratio=vr,
            checks={"density": {"valid_ratio": round(vr, 4), "passed": ok}},
            diagnostic=bool(req.get("diagnostic", False)),
            depth_mm={
                "data_b64": base64.b64encode(
                    np.ascontiguousarray(depth, dtype=np.float32).tobytes()
                ).decode("ascii"),
                "dtype": "float32",
                "shape": list(depth.shape),
            },
        )
        return resp
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return {"status": "ERROR", "error": f"{type(e).__name__}: {e}", **resp}


def handle_perceive_multi(req: dict) -> dict:
    """多视角联合重建: N 帧一次前向 → 各视角深度 + 相机位姿 + 世界点云。

    views: [{"image_b64", 可选 "sensor_depth_b64"(z16) + "sensor_depth_scale(→mm)"}...]
    RS 锚定: 第一个带 RS 的视角共同有效域 k=median(RS/VGGT), 世界点/位姿平移 ×k。
    位姿方向(c2w/w2c)由两视角点云重叠度自动择优。仅可视化, 禁止运动。
    """
    resp = {"model": "vggt-omega-1b-512", "command": "perceive_multi"}
    views = req.get("views") or []
    if not views:
        return {"status": "ERROR", "error": "views 为空", **resp}
    import tempfile
    from vggt_omega.utils.pose_enc import encoding_to_camera
    imgs, tmps, rs_list = [], [], []
    try:
        for v in views:
            buf = np.frombuffer(base64.b64decode(v["image_b64"]), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                return {"status": "ERROR", "error": "image_b64 解码失败", **resp}
            imgs.append(img)
            fp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            cv2.imwrite(fp.name, img)
            tmps.append(fp.name)
            rs = None
            if v.get("sensor_depth_b64"):
                z16 = np.frombuffer(base64.b64decode(v["sensor_depth_b64"]), np.uint16)
                sc = float(v.get("sensor_depth_scale", 0.1))
                h, w = img.shape[:2]
                rs = z16.reshape(h, w).astype(np.float32) * sc
            rs_list.append(rs)
        images = load_and_preprocess_images(tmps, image_resolution=RES).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = _model(images)
        n = pred["depth"].shape[1]
        depths = []
        for i in range(n):
            d = pred["depth"][0, i].float().cpu().numpy() * 1000.0
            if d.ndim == 3:
                d = d[..., 0]
            depths.append(d)
        Hm, Wm = depths[0].shape
        extr, intr = encoding_to_camera(pred["pose_enc"], (Hm, Wm))
        extr = extr[0].float().cpu().numpy()       # (S,N,3,4) → (N,3,4)
        intr = intr[0].float().cpu().numpy()       # (S,N,3,3) → (N,3,3)

        stride_mul = max(1, int(req.get("stride", 1) or 1))
        z_min = float(req.get("z_min_m", 0.1) or 0.1)
        z_max = float(req.get("z_max_m", 2.5) or 2.5)

        def view_cloud(i, c2w):
            """该视角深度反投影到世界(米), 返回 (pts3, colors)。"""
            d = depths[i]
            K = intr[i]
            T = extr[i]
            if not c2w:
                R = T[:3, :3].T
                tt = -R @ T[:3, 3]
            else:
                R, tt = T[:3, :3], T[:3, 3]
            stride = max(1, int(np.sqrt(Hm * Wm / 9000))) * stride_mul
            ys, xs = np.mgrid[0:Hm:stride, 0:Wm:stride]
            z = d[ys, xs] * 0.001
            m = np.isfinite(z) & (z > z_min) & (z < z_max)
            zm = z[m]
            xm = (xs[m] + 0.5 - K[0, 2]) / K[0, 0] * zm
            ym = (ys[m] + 0.5 - K[1, 2]) / K[1, 1] * zm
            pc = np.stack([xm, ym, zm], 1)
            pw = pc @ R.T + tt
            col = cv2.resize(imgs[i], (Wm, Hm))[ys, xs][m][:, ::-1]
            return pw, col

        def overlap_score(clouds):
            """两视角世界云的中位最近邻距离(米)。"""
            if len(clouds) < 2 or not len(clouds[0]) or not len(clouds[1]):
                return 9.9
            a = clouds[0][np.random.choice(len(clouds[0]), min(800, len(clouds[0])), False)]
            b = clouds[1][np.random.choice(len(clouds[1]), min(800, len(clouds[1])), False)]
            dd = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            return float(np.median(dd.min(1)))

        rng = np.random.default_rng(0)
        clouds_c2w = [view_cloud(i, True) for i in range(n)]
        score_c2w = overlap_score([c for c, _ in clouds_c2w])
        c2w, clouds = True, clouds_c2w
        if n >= 2 and score_c2w > 0.12:
            clouds_w2c = [view_cloud(i, False) for i in range(n)]
            if overlap_score([c for c, _ in clouds_w2c]) < score_c2w:
                c2w, clouds = False, clouds_w2c
        points = np.concatenate([c for c, _ in clouds]) if clouds else np.zeros((0, 3))
        colors = np.concatenate([col for _, col in clouds])

        k_anchor, anchor_view = 1.0, None
        for i, rs in enumerate(rs_list):
            if rs is None:
                continue
            d = cv2.resize(depths[i], (rs.shape[1], rs.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
            m = (np.isfinite(d) & (d > 100) & (d < 2500)
                 & np.isfinite(rs) & (rs > 100) & (rs < 2500))
            if m.sum() > 2000:
                k_anchor = float(np.median(rs[m] / d[m]))
                anchor_view = i
            break
        points = points * k_anchor
        poses4 = []
        for i in range(n):
            T = np.eye(4)
            if c2w:
                T[:3, :4] = extr[i]
            else:
                R = extr[i][:3, :3].T
                T[:3, :3] = R
                T[:3, 3] = -R @ extr[i][:3, 3]
            T[:3, 3] *= k_anchor
            poses4.append(T.tolist())
        # 各视角深度(RS 锚定后的绝对 mm 尺度, 供 GUI 双视角精调使用)
        depths_anchored = []
        for i in range(n):
            d_scaled = np.asarray(depths[i], dtype=np.float32) * k_anchor
            depths_anchored.append({
                "data_b64": base64.b64encode(
                    np.ascontiguousarray(d_scaled).tobytes()).decode("ascii"),
                "dtype": "float32",
                "shape": list(d_scaled.shape),
            })
        resp.update(
            status="OK", n_views=n,
            depths_anchored=depths_anchored,
            points=points.astype(np.float32).round(4).tolist(),
            colors=colors.tolist(),
            cam_poses=poses4,
            anchor={"view": anchor_view, "k": round(k_anchor, 4)},
            pose_conv=("c2w" if c2w else "w2c→c2w"),
            overlap_m=round(min(score_c2w, 9.9), 3),
            per_view=[{"median_mm": (float(np.nanmedian(depths[i]))
                                     if np.isfinite(depths[i]).any() else None)}
                      for i in range(n)],
        )
        return resp
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return {"status": "ERROR", "error": f"{type(e).__name__}: {e}", **resp}
    finally:
        for p in tmps:
            try:
                os.unlink(p)
            except OSError:
                pass


def main():
    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(f"tcp://*:{PORT}")
    print(f"[vggt_server] 全部就绪，监听 tcp://*:{PORT}", flush=True)
    while True:
        try:
            req = sock.recv_json()
        except Exception as e:  # noqa: BLE001
            sock.send_json({"status": "ERROR", "error": f"bad request: {e}"})
            continue
        cmd = req.get("command")
        if cmd == "reset":
            sock.send_json({"status": "OK"})
        elif cmd == "perceive":
            t0 = time.time()
            r = handle_perceive(req)
            r["latency_s"] = round(time.time() - t0, 2)
            print(f"[vggt_server] perceive → {r.get('status')} vr={r.get('valid_ratio')} "
                  f"({r['latency_s']}s)", flush=True)
            sock.send_json(r)
        elif cmd == "perceive_multi":
            t0 = time.time()
            r = handle_perceive_multi(req)
            r["latency_s"] = round(time.time() - t0, 2)
            print(f"[vggt_server] perceive_multi({len(req.get('views') or [])}视图) → "
                  f"{r.get('status')} 点={len(r.get('points') or [])} "
                  f"anchor={r.get('anchor')} ({r['latency_s']}s)", flush=True)
            sock.send_json(r)
        else:
            sock.send_json({"status": "ERROR", "error": f"unknown command: {cmd}"})


if __name__ == "__main__":
    main()
