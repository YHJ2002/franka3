"""RGB-D geometry for objects resting on the workcell table (metres)."""

import math

import cv2
import numpy as np


class UncertainCrucible(ValueError):
    pass


def mask_points(depth, mask, k, distortion, model, rotation, translation, stride=1):
    if (depth.shape != mask.shape or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError('深度图、掩码或内参无效')
    rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > 0.05) & (depth < 2.0))
    if not len(rows):
        return np.empty((0, 3))
    rows, cols = rows[::stride], cols[::stride]
    pixels = np.column_stack((cols, rows)).astype(np.float64).reshape(-1, 1, 2)
    if model == 'equidistant':
        undistort = cv2.fisheye.undistortPoints
    elif model in ('plumb_bob', 'rational_polynomial', ''):
        undistort = cv2.undistortPoints
    else:
        raise ValueError(f'不支持的相机畸变模型 {model!r}')
    rays = undistort(pixels, k, distortion).reshape(-1, 2)
    z = depth[rows, cols]
    return np.column_stack((rays * z[:, None], z)) @ rotation.T + translation


def table_plane(depth, foreground, k, distortion, model, rotation, translation, seed_z):
    # Restrict the fit to the area around the detections and the known table elevation.
    x, y, width, height = cv2.boundingRect(foreground.astype(np.uint8))
    background = np.zeros_like(foreground, dtype=bool)
    pad = 65
    background[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad] = True
    excluded = cv2.dilate(foreground.astype(np.uint8), np.ones((7, 7), np.uint8))
    points = mask_points(depth, background & (excluded == 0), k, distortion, model,
                         rotation, translation, stride=4)
    points = points[np.abs(points[:, 2] - seed_z) <= 0.035]
    if len(points) < 60:
        raise ValueError('桌面附近有效深度点不足')
    rng = np.random.default_rng(0)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(100):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-7 or abs(normal[2]) / norm < math.cos(math.radians(10)):
            continue
        inliers = np.abs(np.sum((points - a) * (normal / norm), axis=1)) <= 0.004
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(50, len(points) * 0.35):
        raise ValueError('无法确认桌面平面')
    support = points[best]
    if min(np.ptp(support[:, :2], axis=0)) < 0.025:
        raise ValueError('桌面点覆盖范围不足')
    design = np.column_stack((support[:, :2], np.ones(len(support))))
    plane, _, _, _ = np.linalg.lstsq(design, support[:, 2], rcond=None)
    if np.linalg.norm(plane[:2]) > math.tan(math.radians(10)):
        raise ValueError('桌面法向与基座 Z 轴偏差过大')
    return plane


def height_above_table(points, plane):
    return points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])


def fit_circle(xy, nominal_radius, radius_tolerance):
    if len(xy) < 24:
        return None
    xy = xy[np.linspace(0, len(xy) - 1, min(len(xy), 1000), dtype=int)]
    origin = np.median(xy, axis=0)
    xy = xy - origin
    rng = np.random.default_rng(0)
    best = None
    for _ in range(240):
        a, b, c = xy[rng.choice(len(xy), 3, replace=False)]
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(determinant) < 1e-6:
            continue
        sb, sc = ab @ ab, ac @ ac
        center = a + np.array([sb * ac[1] - sc * ab[1],
                               ab[0] * sc - ac[0] * sb]) / (2 * determinant)
        radius = np.linalg.norm(center - a)
        if abs(radius - nominal_radius) > radius_tolerance:
            continue
        errors = np.abs(np.linalg.norm(xy - center, axis=1) - radius)
        inliers = errors < 0.003
        count = int(inliers.sum())
        if count < max(24, len(xy) * 0.38):
            continue
        support = xy[inliers] - center
        angles = np.sort(np.arctan2(support[:, 1], support[:, 0]))
        span = 2 * math.pi - np.diff(np.r_[angles, angles[0] + 2 * math.pi]).max()
        if span < math.radians(95):
            continue
        score = (count, -float(np.median(errors[inliers])))
        if best is None or score > best[0]:
            best = score, inliers
    if best is None:
        return None
    score, inliers = best
    support = xy[inliers]
    design = np.column_stack((2 * support, np.ones(len(support))))
    cx, cy, offset = np.linalg.lstsq(design, np.sum(support ** 2, axis=1), rcond=None)[0]
    center = np.array([cx, cy])
    radius = math.sqrt(max(0.0, offset + center @ center))
    if abs(radius - nominal_radius) > radius_tolerance:
        return None
    return (center + origin, radius, score[0])


def crucible_geometry(points, plane, sizes):
    heights = height_above_table(points, plane)
    above = (heights > 0.005) & (heights < 0.085)
    if above.sum() < 45:
        raise UncertainCrucible('桌面以上有效点不足')
    points, heights = points[above], heights[above]
    measured_height = float(np.percentile(heights, 97))
    matches = []
    for name, profile in sizes.items():
        height = float(profile['height_m'])
        radius = float(profile['diameter_m']) * 0.5
        if abs(measured_height - height) > 0.010:
            continue
        # Prefer the rim. A second slice can recover the centre if the rim is occluded.
        for low, high in ((height - 0.008, height + 0.007),
                          (height * 0.50, height * 0.85)):
            circle = fit_circle(points[(heights >= low) & (heights <= high), :2],
                                radius, 0.005)
            if circle is None:
                continue
            xy, fitted_radius, inliers = circle
            score = abs(measured_height - height) / 0.010 + abs(fitted_radius - radius) / 0.005
            matches.append((score, name, height, xy, fitted_radius, inliers))
            break
    if not matches and any(abs(measured_height - float(profile['height_m'])) <= 0.010
                           for profile in sizes.values()):
        raise UncertainCrucible('高度接近坩埚规格，但圆截面拟合不可靠')
    if not matches:
        raise ValueError(f'高度 {measured_height * 1000:.1f} mm 或圆截面与坩埚规格不符')
    matches.sort(key=lambda match: match[0])
    if len(matches) > 1 and matches[1][0] - matches[0][0] < 0.25:
        raise UncertainCrucible('两种型号的点云拟合结果接近')
    _, name, height, xy, radius, inliers = matches[0]
    table_z = float(xy @ plane[:2] + plane[2])
    return {'xyz': [*xy.tolist(), table_z + height * 0.5], 'table_z': table_z,
            'size': name, 'radius_m': radius, 'height_m': height,
            'measured_height_m': measured_height, 'circle_inliers': inliers}


def chips_geometry(points, plane, thickness):
    heights = height_above_table(points, plane)
    xy = points[(heights >= 0.004) & (heights <= thickness + 0.008), :2]
    if len(xy) < 45:
        raise ValueError('薯片袋桌面以上有效深度点不足')
    # Trim isolated XY points by their distance to a robust centre, then use
    # percentile bounds in the PCA frame to avoid bias from uneven point density.
    median = np.median(xy, axis=0)
    distance = np.linalg.norm(xy - median, axis=1)
    xy = xy[distance <= np.percentile(distance, 95)]
    _, variance, axes = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
    if variance[1] <= 1e-9 or variance[0] / variance[1] < 1.15:
        raise ValueError('薯片袋点云无法区分长轴和短轴')
    low, high = np.percentile((xy - median) @ axes.T, [5, 95], axis=0)
    if min(high - low) < 0.020:
        raise ValueError('薯片袋有效点云范围过小')
    center = median + ((low + high) * 0.5) @ axes
    yaw = (math.atan2(axes[0, 1], axes[0, 0]) + math.pi / 2) % math.pi - math.pi / 2
    table_z = float(center @ plane[:2] + plane[2])
    return np.r_[center, table_z + thickness * 0.5], yaw
