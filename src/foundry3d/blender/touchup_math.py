import math
from typing import NamedTuple

import numpy as np

import refine_math as rm

FACING = (0.08, 0.25)
BORDER = 0.03
NEAREST = 1e-4
FAR = rm.FAR
OPAQUE = 0.5
UP_HINTS = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


class Projection(NamedTuple):
    index: np.ndarray
    valid: np.ndarray
    weight: np.ndarray
    rgb: np.ndarray
    u: np.ndarray
    v: np.ndarray


def three_to_blender(vec):
    x, y, z = np.moveaxis(np.asarray(vec, dtype=np.float64), -1, 0)
    return np.stack((x, -z, y), axis=-1)


def blender_to_three(vec):
    x, y, z = np.moveaxis(np.asarray(vec, dtype=np.float64), -1, 0)
    return np.stack((x, z, -y), axis=-1)


def blender_camera_basis(position, target, up):
    forward = rm.unit(np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64))
    hints = [np.asarray(up, dtype=np.float64)] + [np.asarray(hint) for hint in UP_HINTS]
    hint = next(rm.unit(hint) for hint in hints if np.linalg.norm(np.cross(forward, rm.unit(hint))) > 1e-6)
    right = rm.unit(np.cross(forward, hint))
    return right, np.cross(right, forward), forward


def mask_crop_box(mask, pad=0.14, min_share=0.22, aspect=None):
    mask = np.asarray(mask)
    tall, wide = mask.shape[:2]
    rows, columns = np.nonzero(mask > 0)
    if not len(rows):
        raise ValueError('the brush mask is empty')
    aspect = float(aspect) if aspect else wide / tall
    span = tall * aspect
    left, right = columns.min() / wide * span, (columns.max() + 1) / wide * span
    top, bottom = float(rows.min()), float(rows.max() + 1)
    side = max(right - left, bottom - top) * (1.0 + 2.0 * pad)
    side = min(max(side, min_share * tall), tall, span)
    x0 = min(max((left + right - side) / 2, 0.0), span - side)
    y0 = min(max((top + bottom - side) / 2, 0.0), tall - side)
    return (x0 / span, y0 / tall, (x0 + side) / span, (y0 + side) / tall)


def subfrustum_params(fov_y_deg, aspect, crop):
    tan_y = math.tan(math.radians(fov_y_deg) / 2)
    tan_x = tan_y * aspect
    u0, v0, u1, v1 = crop
    left, right = (2 * u0 - 1) * tan_x, (2 * u1 - 1) * tan_x
    bottom, top = (1 - 2 * v1) * tan_y, (1 - 2 * v0) * tan_y
    half = max(right - left, top - bottom) / 2
    centre_x, centre_y = (left + right) / 2, (bottom + top) / 2
    return {'fov_y_rad': 2 * math.atan(half), 'tan_x': half, 'tan_y': half, 'shift_x': centre_x / (2 * half), 'shift_y': centre_y / (2 * half)}


def lens_settings(params, sensor=36.0):
    return {'sensor_width': sensor, 'lens': sensor / (2 * params['tan_x']), 'shift_x': params['shift_x'], 'shift_y': params['shift_y']}


def touchup_camera(camera, crop, resolution):
    origin, target, up = (three_to_blender(camera[key]) for key in ('position', 'target', 'up'))
    right, cam_up, forward = blender_camera_basis(origin, target, up)
    params = subfrustum_params(float(camera['fov']), float(camera['aspect']), crop)
    return {'origin': origin.tolist(), 'right': right.tolist(), 'up': cam_up.tolist(), 'forward': forward.tolist(), 'crop': [float(value) for value in crop], 'resolution': int(resolution), **params}


def camera_axes(camera):
    return tuple(np.asarray(camera[key], dtype=np.float32) for key in ('origin', 'right', 'up', 'forward'))


def image_coords(spots, camera):
    origin, right, up, forward = camera_axes(camera)
    rel = np.asarray(spots, dtype=np.float32) - origin
    cx, cy, cz = rel @ right, rel @ up, rel @ forward
    ahead = np.maximum(cz, NEAREST)
    u = 0.5 + cx / ahead / np.float32(2 * camera['tan_x']) - np.float32(camera['shift_x'])
    v = 0.5 - (cy / ahead / np.float32(2 * camera['tan_y']) - np.float32(camera['shift_y']))
    return u, v, cz


def forward_depth(positions, camera):
    origin, _, _, forward = camera_axes(camera)
    return (np.asarray(positions, dtype=np.float32) - origin) @ forward


def reprojection_error(positions, solid, camera):
    tall, wide = solid.shape
    rows, columns = np.nonzero(solid)
    if not len(rows):
        return 0.0
    u, v, _ = image_coords(positions[rows, columns], camera)
    return float(np.max(np.hypot(u * wide - (columns + 0.5), v * tall - (rows + 0.5))))


def box_pass(grid, radius, axis):
    if radius < 1:
        return grid
    padded = np.pad(grid, [(radius + 1, radius) if k == axis else (0, 0) for k in range(grid.ndim)])
    total = np.cumsum(padded, axis=axis, dtype=np.float64)
    ahead = np.take(total, np.arange(2 * radius + 1, total.shape[axis]), axis=axis)
    behind = np.take(total, np.arange(0, total.shape[axis] - 2 * radius - 1), axis=axis)
    return ((ahead - behind) / (2 * radius + 1)).astype(np.float32)


def blurred(grid, radius, passes=2):
    grid = np.asarray(grid, dtype=np.float32)
    for _ in range(passes):
        grid = box_pass(box_pass(grid, radius, 0), radius, 1)
    return grid


def resampled(mask, crop, resolution):
    mask = np.asarray(mask, dtype=np.float32)
    tall, wide = mask.shape[:2]
    u0, v0, u1, v1 = crop
    scale = max((u1 - u0) * wide, (v1 - v0) * tall) / resolution
    if scale > 1.5:
        mask = blurred(mask, int(round(scale / 2)), passes=1)
    padded = np.pad(mask, 1)
    steps = (np.arange(resolution) + 0.5) / resolution
    x = np.clip((u0 + steps * (u1 - u0)) * wide + 0.5, 0.0, wide + 1.0)
    y = np.clip((v0 + steps * (v1 - v0)) * tall + 0.5, 0.0, tall + 1.0)
    x0, y0 = np.minimum(np.floor(x).astype(np.int64), wide), np.minimum(np.floor(y).astype(np.int64), tall)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    rows = padded[y0] * (1 - fy)[:, None] + padded[y0 + 1] * fy[:, None]
    return rows[:, x0] * (1 - fx)[None, :] + rows[:, x0 + 1] * fx[None, :]


def stroke_thickness(solid):
    area = int(solid.sum())
    if not area:
        return 0.0
    padded = np.pad(solid, 1)
    edge = solid & ~(padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    return 2.0 * area / max(int(edge.sum()), 1)


def resample_mask_to_crop(mask, crop, resolution=1024, feather_px=18):
    solid = resampled(mask, crop, resolution) >= 0.5
    radius = int(min(feather_px, max(1.0, stroke_thickness(solid) / 4)))
    inner = rm.smoothstep(0.5, 1.0, blurred(solid.astype(np.float32), max(1, radius // 2)))
    return np.where(solid, inner, 0.0).astype(np.float32)


def nearest_sample(grid, u, v):
    tall, wide = grid.shape[:2]
    x = np.clip(np.floor(np.asarray(u) * wide), 0, wide - 1).astype(np.int64)
    y = np.clip(np.floor(np.asarray(v) * tall), 0, tall - 1).astype(np.int64)
    return grid[y, x]


def border_fade(u, v, margin=BORDER):
    return rm.smoothstep(0.0, margin, u) * rm.smoothstep(0.0, margin, 1 - u) * rm.smoothstep(0.0, margin, v) * rm.smoothstep(0.0, margin, 1 - v)


def project_perspective(spots, wnorm, camera, depth_map, sharp_rgba, brush_mask, depth_tol=0.025):
    u, v, cz = image_coords(spots, camera)
    index = np.nonzero((cz > NEAREST) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1))[0]
    u, v, cz = u[index], v[index], cz[index]
    origin = np.asarray(camera['origin'], dtype=np.float32)
    toward = rm.unit(origin - np.asarray(spots, dtype=np.float32)[index])
    facing = np.sum(np.asarray(wnorm, dtype=np.float32)[index] * toward, axis=-1)
    depth = nearest_sample(np.asarray(depth_map, dtype=np.float32), u, v)
    reach = np.float32(depth_tol * 2 * camera['tan_x']) * cz
    sampled = rm.bilinear_sample(sharp_rgba, u, v)
    brushed = rm.bilinear_sample(brush_mask, u, v)
    valid = (facing > FACING[0]) & (np.abs(cz - depth) <= reach) & (sampled[:, 3] > OPAQUE) & (brushed > 0)
    weight = np.where(valid, np.clip(brushed, 0.0, 1.0) * rm.smoothstep(*FACING, facing) * border_fade(u, v), 0.0).astype(np.float32)
    return Projection(index, valid, weight, sampled[:, :3], u, v)


def blended(colour, projection):
    colour = np.asarray(colour, dtype=np.float32).copy()
    hit = projection.weight > 0
    rows, share = projection.index[hit], projection.weight[hit, None]
    colour[rows] = colour[rows] * (1.0 - share) + projection.rgb[hit] * share
    return colour, int(hit.sum())
