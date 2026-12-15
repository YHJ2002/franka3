"""RGB-D geometry for objects resting on the workcell table (metres)."""

import math

import cv2
import numpy as np


class UncertainCrucible(ValueError):
    def __init__(self, message, fits=(), diagnostics=None):
        super().__init__(message)
        self.fits = fits
        self.diagnostics = diagnostics or {}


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


def table_plane(depth, foreground, k, distortion, model, rotation, translation, seed_z,
                diagnostics=None):
    def fail(message, **metrics):
        if isinstance(diagnostics, dict):
            diagnostics.update(metrics)
            diagnostics['error'] = message
        raise ValueError(message)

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
        fail('桌面附近有效深度点不足', point_count=int(len(points)))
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
        fail('无法确认桌面平面', point_count=int(len(points)),
             inlier_count=int(best.sum()),
             inlier_ratio=float(best.sum() / max(len(points), 1)))
    support = points[best]
    if min(np.ptp(support[:, :2], axis=0)) < 0.025:
        fail('桌面点覆盖范围不足', point_count=int(len(points)),
             inlier_count=int(best.sum()), inlier_ratio=float(best.mean()),
             xy_extent_m=np.ptp(support[:, :2], axis=0).tolist())
    design = np.column_stack((support[:, :2], np.ones(len(support))))
    plane, _, _, _ = np.linalg.lstsq(design, support[:, 2], rcond=None)
    residuals = support[:, 2] - design @ plane
    normal = np.array([-plane[0], -plane[1], 1.0], dtype=float)
    normal /= np.linalg.norm(normal)
    normal_angle_deg = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))
    metrics = {
        'point_count': int(len(points)),
        'inlier_count': int(best.sum()),
        'inlier_ratio': float(best.mean()),
        'rmse_m': float(np.sqrt(np.mean(residuals ** 2))),
        'median_abs_residual_m': float(np.median(np.abs(residuals))),
        'normal_base': normal.tolist(),
        'normal_angle_deg': normal_angle_deg,
        'plane_z_coefficients': plane.tolist(),
        'xy_bounds_m': np.column_stack((support[:, :2].min(axis=0),
                                        support[:, :2].max(axis=0))).tolist(),
    }
    extent = np.ptp(support[:, :2], axis=0)
    metrics['support_xy_extent_m'] = extent.tolist()
    metrics['predicted_height_span_over_support_m'] = float(
        abs(plane[0]) * extent[0] + abs(plane[1]) * extent[1])
    if isinstance(diagnostics, dict):
        diagnostics.update(metrics)
    if normal_angle_deg > 10.0:
        fail('桌面法向与基座 Z 轴偏差过大', **metrics)
    return plane


def height_above_table(points, plane):
    return points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])


def fit_circle(xy, nominal_radius, radius_tolerance, diagnostics=None):
    def fail(message):
        if isinstance(diagnostics, list):
            diagnostics.append(message)
        elif isinstance(diagnostics, dict):
            diagnostics['error'] = message
        return None

    if len(xy) < 24:
        return fail(f'截面点数 {len(xy)} < 24')
    input_point_count = int(len(xy))
    xy = xy[np.linspace(0, len(xy) - 1, min(len(xy), 1000), dtype=int)]
    fit_point_count = int(len(xy))
    origin = np.median(xy, axis=0)
    xy = xy - origin
    rng = np.random.default_rng(0)
    best = None
    degenerate_samples = 0
    radius_rejections = 0
    rejected_radii = []
    inlier_rejections = 0
    arc_rejections = 0
    inlier_required = max(24, len(xy) * 0.38)
    best_inlier_count = 0
    maximum_arc_span = 0.0
    for _ in range(240):
        a, b, c = xy[rng.choice(len(xy), 3, replace=False)]
        ab, ac = b - a, c - a
        determinant = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(determinant) < 1e-6:
            degenerate_samples += 1
            continue
        sb, sc = ab @ ab, ac @ ac
        center = a + np.array([sb * ac[1] - sc * ab[1],
                               ab[0] * sc - ac[0] * sb]) / (2 * determinant)
        radius = np.linalg.norm(center - a)
        if abs(radius - nominal_radius) > radius_tolerance:
            radius_rejections += 1
            rejected_radii.append(float(radius))
            continue
        errors = np.abs(np.linalg.norm(xy - center, axis=1) - radius)
        inliers = errors < 0.003
        count = int(inliers.sum())
        best_inlier_count = max(best_inlier_count, count)
        if count < inlier_required:
            inlier_rejections += 1
            continue
        support = xy[inliers] - center
        angles = np.sort(np.arctan2(support[:, 1], support[:, 0]))
        span = 2 * math.pi - np.diff(np.r_[angles, angles[0] + 2 * math.pi]).max()
        maximum_arc_span = max(maximum_arc_span, span)
        if span < math.radians(95):
            arc_rejections += 1
            continue
        score = (count, -float(np.median(errors[inliers])))
        if best is None or score > best[0]:
            best = score, inliers
    if best is None:
        if degenerate_samples == 240:
            return fail(f'240次RANSAC取样均退化，无法构圆')
        reasons = [f'截面采样点数 {len(xy)}']
        if radius_rejections:
            sampled_radius_range = (
                f'{min(rejected_radii) * 1000:.1f}–'
                f'{max(rejected_radii) * 1000:.1f} mm')
            reasons.append(
                f'半径假设范围{sampled_radius_range}，允许范围'
                f'{(nominal_radius - radius_tolerance) * 1000:.1f}–'
                f'{(nominal_radius + radius_tolerance) * 1000:.1f} mm，'
                f'{radius_rejections}/240次假设超差')
        if inlier_rejections:
            reasons.append(
                f'径向误差<3 mm的内点最多{best_inlier_count}个，'
                f'要求至少{math.ceil(inlier_required)}/{len(xy)}个 '
                f'({inlier_rejections}/240次假设未达标)')
        if arc_rejections:
            reasons.append(
                f'最大圆弧跨度{math.degrees(maximum_arc_span):.1f}°，'
                f'要求至少95° ({arc_rejections}/240次假设未达标)')
        if degenerate_samples:
            reasons.append(f'退化取样{degenerate_samples}/240次')
        if isinstance(diagnostics, dict):
            diagnostics.update({
                'point_count': int(len(xy)),
                'input_point_count': input_point_count,
                'best_inlier_count': best_inlier_count,
                'best_inlier_ratio': float(best_inlier_count / len(xy)),
                'required_inlier_count': int(math.ceil(inlier_required)),
                'maximum_tested_arc_coverage_deg': math.degrees(maximum_arc_span),
                'degenerate_samples': degenerate_samples,
                'radius_rejections': radius_rejections,
                'inlier_rejections': inlier_rejections,
                'arc_rejections': arc_rejections,
            })
        return fail('RANSAC未找到合格圆：' + '；'.join(reasons))
    _, inliers = best
    support = xy[inliers]
    design = np.column_stack((2 * support, np.ones(len(support))))
    cx, cy, offset = np.linalg.lstsq(design, np.sum(support ** 2, axis=1), rcond=None)[0]
    center = np.array([cx, cy])
    radius = math.sqrt(max(0.0, offset + center @ center))

    # Refine the algebraic estimate against geometric radial error. Huber
    # weights limit the effect of mask-edge and depth outliers on partial rims.
    for _ in range(12):
        delta = support - center
        distances = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
        residuals = distances - radius
        residual_center = float(np.median(residuals))
        scale = max(0.001, 1.4826 * float(np.median(
            np.abs(residuals - residual_center))))
        cutoff = 1.5 * scale
        weights = np.minimum(1.0, cutoff / np.maximum(np.abs(residuals), 1e-9))
        jacobian = np.column_stack((-delta / distances[:, None], -np.ones(len(support))))
        weighted_jacobian = jacobian * np.sqrt(weights[:, None])
        weighted_residuals = residuals * np.sqrt(weights)
        update, _, _, _ = np.linalg.lstsq(
            weighted_jacobian, -weighted_residuals, rcond=None)
        center += update[:2]
        radius += float(update[2])
        if np.linalg.norm(update) < 1e-7:
            break

    if abs(radius - nominal_radius) > radius_tolerance:
        if isinstance(diagnostics, dict):
            diagnostics.update({'point_count': int(len(xy)),
                                'diameter_m': float(radius * 2.0),
                                'center_xy_m': (center + origin).tolist()})
        return fail(
            f'精修半径 {radius * 1000:.1f} mm 超出名义半径 '
            f'{nominal_radius * 1000:.1f}±{radius_tolerance * 1000:.1f} mm')
    refined_errors = np.abs(np.linalg.norm(xy - center, axis=1) - radius)
    refined_inliers = refined_errors < 0.003
    if refined_inliers.sum() < inlier_required:
        if isinstance(diagnostics, dict):
            diagnostics.update({
                'point_count': fit_point_count,
                'inlier_count': int(refined_inliers.sum()),
                'input_point_count': input_point_count,
                'inlier_ratio': float(refined_inliers.sum() / fit_point_count),
                'required_inlier_count': int(math.ceil(inlier_required)),
                'center_xy_m': (center + origin).tolist(),
                'diameter_m': float(radius * 2.0),
            })
        return fail(
            f'精修后径向误差<3 mm的内点为{int(refined_inliers.sum())}个，'
            f'要求至少{math.ceil(inlier_required)}个')
    refined_support = xy[refined_inliers] - center
    refined_angles = np.sort(np.arctan2(refined_support[:, 1], refined_support[:, 0]))
    arc_span = (2 * math.pi -
                np.diff(np.r_[refined_angles, refined_angles[0] + 2 * math.pi]).max())
    if isinstance(diagnostics, dict):
        inlier_errors = refined_errors[refined_inliers]
        diagnostics.update({
            'point_count': fit_point_count,
            'input_point_count': input_point_count,
            'inlier_count': int(refined_inliers.sum()),
            'inlier_ratio': float(refined_inliers.sum() / fit_point_count),
            'radial_rmse_m': float(np.sqrt(np.mean(inlier_errors ** 2))),
            'radial_median_abs_error_m': float(np.median(inlier_errors)),
            'arc_coverage_deg': math.degrees(arc_span),
            'center_xy_m': (center + origin).tolist(),
            'diameter_m': float(radius * 2.0),
        })
    return (center + origin, radius, int(refined_inliers.sum()))


def crucible_geometry(points, plane, sizes, *, table_z_reference_m=None,
                      table_z_reference_tolerance_m=None,
                      table_plane_diagnostics=None,
                      table_geometry='unknown'):
    input_point_count = int(len(points))
    heights = height_above_table(points, plane)
    above = (heights > 0.005) & (heights < 0.085)
    if above.sum() < 45:
        raise UncertainCrucible(
            f'桌面以上有效点不足（输入 {input_point_count}，有效 {int(above.sum())}，要求45）',
            diagnostics={'effective_depth_point_count': input_point_count,
                         'object_height_point_count': int(above.sum())})
    points, heights = points[above], heights[above]
    measured_height = float(np.percentile(heights, 97))
    height_tolerance_m = 0.015
    matches = []
    fit_failures = []
    fit_attempts = []
    for name, profile in sizes.items():
        height = float(profile['height_m'])
        radius = float(profile['diameter_m']) * 0.5
        if abs(measured_height - height) > height_tolerance_m:
            continue
        # Prefer the rim. A second slice can recover the centre if the rim is occluded.
        slices = (
            ('锅沿', height - 0.008, height + 0.007),
            ('锅身', height * 0.50, height * 0.85),
        )
        for slice_name, low, high in slices:
            slice_xy = points[(heights >= low) & (heights <= high), :2]
            fit_diagnostics = {}
            fit_diagnostics['effective_depth_point_count'] = input_point_count
            fit_diagnostics['object_height_point_count'] = int(len(points))
            fit_diagnostics['slice_point_count'] = int(len(slice_xy))
            circle = fit_circle(slice_xy, radius, 0.010, fit_diagnostics)
            fit_attempts.append({
                'size': name, 'slice': slice_name,
                'slice_height_range_m': [low, high],
                **fit_diagnostics,
            })
            if circle is None:
                failure = fit_diagnostics.get('error', '未知拟合失败')
                fit_failures.append(
                    f'{name}{slice_name}截面[{low * 1000:.1f}, '
                    f'{high * 1000:.1f}] mm，{failure}')
                continue
            xy, fitted_radius, inliers = circle
            score = (abs(measured_height - height) / height_tolerance_m +
                     abs(fitted_radius - radius) / 0.010)
            matches.append((score, name, height, xy, fitted_radius, inliers,
                            slice_name, fit_diagnostics))
            break
    if not matches and any(
            abs(measured_height - float(profile['height_m'])) <= height_tolerance_m
            for profile in sizes.values()):
        detail = '；'.join(fit_failures) if fit_failures else '没有可用截面点'
        raise UncertainCrucible(
            f'高度接近坩埚规格，但圆截面拟合不可靠：{detail}',
            diagnostics={'effective_depth_point_count': input_point_count,
                         'object_height_point_count': int(len(points)),
                         'measured_height_m': measured_height,
                         'fit_attempts': fit_attempts})
    if not matches:
        raise ValueError(f'高度 {measured_height * 1000:.1f} mm 或圆截面与坩埚规格不符')
    matches.sort(key=lambda match: match[0])
    fits = []
    for score, name, height, xy, radius, inliers, slice_name, fit_quality in matches:
        fitted_table_z = float(xy @ plane[:2] + plane[2])
        table_z = fitted_table_z
        table_source = 'rgbd_plane'
        reference_delta_m = None
        if table_z_reference_m is not None:
            reference_delta_m = fitted_table_z - float(table_z_reference_m)
            if table_geometry == 'horizontal':
                if (table_z_reference_tolerance_m is None or
                        not math.isfinite(float(table_z_reference_tolerance_m)) or
                        float(table_z_reference_tolerance_m) <= 0.0):
                    raise ValueError('已验证水平桌面需要有效的高度差容限')
                if abs(reference_delta_m) > float(table_z_reference_tolerance_m):
                    raise UncertainCrucible(
                        f'桌面拟合高度 {fitted_table_z * 1000:.1f} mm 与已知基准 '
                        f'{float(table_z_reference_m) * 1000:.1f} mm 相差 '
                        f'{reference_delta_m * 1000:+.1f} mm，'
                        f'超过 {float(table_z_reference_tolerance_m) * 1000:.1f} mm，'
                        '未使用固定值覆盖点云结果')
                table_z = float(table_z_reference_m)
                table_source = 'verified_horizontal_reference'
        fit_quality = dict(fit_quality)
        fit_quality['slice'] = slice_name
        geometry = {
            'xyz': [*xy.tolist(), table_z + height * 0.5],
            'table_z': table_z,
            'fitted_table_z': fitted_table_z,
            'table_reference_delta_m': reference_delta_m,
            'table_z_source': table_source,
            'size': name,
            'radius_m': radius,
            'height_m': height,
            'measured_height_m': measured_height,
            'effective_depth_point_count': input_point_count,
            'object_height_point_count': int(len(points)),
            'height_source': 'nominal',
            'circle_inliers': inliers,
            'circle_quality': fit_quality,
            'table_plane_quality': dict(table_plane_diagnostics or {}),
        }
        fits.append((score, geometry))
    if len(matches) > 1 and matches[1][0] - matches[0][0] < 0.25:
        detail = '，'.join(
            f'{fit["size"]} 评分 {score:.3f}、直径 {fit["radius_m"] * 2000:.1f} mm'
            for score, fit in fits)
        raise UncertainCrucible(
            f'两种型号的点云拟合结果接近（实测高度 {measured_height * 1000:.1f} mm，'
            f'{detail}）', [fit for _, fit in fits],
            diagnostics={'effective_depth_point_count': input_point_count,
                         'object_height_point_count': int(len(points)),
                         'measured_height_m': measured_height,
                         'fit_attempts': fit_attempts})
    return fits[0][1]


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
