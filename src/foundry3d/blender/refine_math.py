from typing import NamedTuple

import numpy as np

LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
SOBEL = ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))
SILHOUETTE_ERODE = 8
CROP_COVERAGE = 0.45
BORDER_MARGIN = 0.08
FACING_RANGE = (0.35, 0.65)
FAR = 1e6
SURVEYS = {'front': (0.0, 8.0), 'quarter': (40.0, 22.0), 'top': (20.0, 76.0)}
ZONE_SPACING = 0.25
MIN_SIDE = 8
INVENTION_FLOOR = 0.05
INVENTION_RANGE = (4.0, 7.0)
DRIFT_RANGE = (0.12, 0.25)
REJECT_GROWTH = 8.0


class Projection(NamedTuple):
    valid: np.ndarray
    weight: np.ndarray
    rgb: np.ndarray
    u: np.ndarray
    v: np.ndarray


def unit(vectors):
    vectors = np.asarray(vectors)
    vectors = vectors if vectors.dtype in (np.float32, np.float64) else vectors.astype(np.float64)
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(length, 1e-12)


def smoothstep(low, high, value):
    t = np.clip((np.asarray(value, dtype=np.float64) - low) / max(high - low, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def eroded(mask, radius):
    kept = np.asarray(mask, dtype=bool).copy()
    for _ in range(radius):
        padded = np.pad(kept, 1, constant_values=False)
        kept = kept & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return kept


def luminance(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return rgb[..., :3] @ LUMA if rgb.ndim == 3 else rgb


def gradient_magnitude(luma):
    luma = np.asarray(luma, dtype=np.float32)
    padded = np.pad(luma, 1, mode='edge')
    tall, wide = luma.shape
    window = lambda dy, dx: padded[1 + dy:1 + dy + tall, 1 + dx:1 + dx + wide]
    gx = sum(SOBEL[y][x] * window(y - 1, x - 1) for y in range(3) for x in range(3) if SOBEL[y][x])
    gy = sum(SOBEL[x][y] * window(y - 1, x - 1) for y in range(3) for x in range(3) if SOBEL[x][y])
    return np.hypot(gx, gy)


def sobel_energy(rgb, mask, erode=SILHOUETTE_ERODE):
    return np.where(eroded(mask, erode), gradient_magnitude(luminance(rgb)), 0.0).astype(np.float32)


def trust_map(sharp, orig, mask, radius=8):
    mask = np.asarray(mask, dtype=bool)
    reach = 2 * radius
    sharp_luma, orig_luma = luminance(sharp), luminance(orig)
    invented = box_blur(gradient_magnitude(sharp_luma), mask, reach) / (box_blur(gradient_magnitude(orig_luma), mask, reach) + INVENTION_FLOOR)
    drift = np.abs(box_blur(sharp_luma, mask, reach) - box_blur(orig_luma, mask, reach))
    reject = np.maximum(smoothstep(*INVENTION_RANGE, invented), smoothstep(*DRIFT_RANGE, drift))
    grown = np.clip(box_blur(reject, np.ones_like(mask), reach) * REJECT_GROWTH, 0.0, 1.0)
    return np.where(mask, 1.0 - grown, 0.0).astype(np.float32)


def integral(grid):
    table = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.float64)
    table[1:, 1:] = np.asarray(grid, dtype=np.float64).cumsum(axis=0).cumsum(axis=1)
    return table


def window_sums(table, side):
    return table[side:, side:] - table[:-side, side:] - table[side:, :-side] + table[:-side, :-side]


def window_side(mask, crop_frac):
    rows, columns = np.nonzero(mask)
    if not len(rows):
        return 0
    span = max(np.ptp(rows) + 1, np.ptp(columns) + 1)
    return int(min(max(round(crop_frac * span), MIN_SIDE), *mask.shape))


def window_scores(energy, mask, crop_frac, coverage=CROP_COVERAGE):
    mask = np.asarray(mask, dtype=bool)
    side = window_side(mask, crop_frac)
    if not side:
        return None, 0
    found = window_sums(integral(mask), side)
    heat = window_sums(integral(energy), side)
    scores = np.where(found >= coverage * side * side, heat / np.maximum(found, 1.0), -np.inf)
    return scores, side


def crop_candidates(energy, mask, crop_frac=0.42, count=3, overlap=0.25):
    scores, side = window_scores(energy, mask, crop_frac)
    if scores is None:
        return []
    tall, wide = np.asarray(mask).shape
    tops, lefts = np.mgrid[:scores.shape[0], :scores.shape[1]]
    picked = []
    while len(picked) < count and np.isfinite(scores).any() and scores.max() > 0:
        top, left = np.unravel_index(int(np.argmax(scores)), scores.shape)
        picked.append((float(left / wide), float(top / tall), float((left + side) / wide), float((top + side) / tall), float(scores[top, left])))
        shared = np.clip(side - np.abs(tops - top), 0, None) * np.clip(side - np.abs(lefts - left), 0, None)
        scores = np.where(shared > overlap * side * side, -np.inf, scores)
    return picked


def detect_crop_box(energy, mask, crop_frac=0.42):
    found = crop_candidates(energy, mask, crop_frac, count=1)
    return found[0] if found else None


def bilinear_sample(image, u, v):
    image = np.asarray(image, dtype=np.float32)
    single = image.ndim == 2
    grid = image[..., None] if single else image
    tall, wide = grid.shape[:2]
    x = np.clip(np.asarray(u, dtype=np.float64) * wide - 0.5, 0.0, wide - 1.0)
    y = np.clip(np.asarray(v, dtype=np.float64) * tall - 0.5, 0.0, tall - 1.0)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, wide - 1), np.minimum(y0 + 1, tall - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = grid[y0, x0] * (1 - fx) + grid[y0, x1] * fx
    bottom = grid[y1, x0] * (1 - fx) + grid[y1, x1] * fx
    sampled = (top * (1 - fy) + bottom * fy).astype(np.float32)
    return sampled[:, 0] if single else sampled


def match_tone(sharp, orig, mask, strength=0.7):
    sharp = np.asarray(sharp, dtype=np.float32)
    orig = np.asarray(orig, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() < 2:
        return sharp.copy()
    seen_sharp, seen_orig = sharp[mask][:, :3], orig[mask][:, :3]
    mean_sharp, mean_orig = seen_sharp.mean(axis=0), seen_orig.mean(axis=0)
    spread_sharp, spread_orig = seen_sharp.std(axis=0), seen_orig.std(axis=0)
    spread = spread_sharp + strength * (spread_orig - spread_sharp)
    centre = mean_sharp + strength * (mean_orig - mean_sharp)
    toned = sharp.copy()
    toned[..., :3] = (sharp[..., :3] - mean_sharp) * (spread / np.maximum(spread_sharp, 1e-4)) + centre
    return np.clip(toned, 0.0, 1.0)


def camera_axes(camera):
    return tuple(np.asarray(camera[key], dtype=np.float64) for key in ('origin', 'right', 'up', 'forward')) + (float(camera['ortho_scale']),)


def image_coords(spots, camera):
    origin, right, up, forward, scale = camera_axes(camera)
    rel = np.asarray(spots, dtype=np.float64) - origin
    return rel @ right / scale + 0.5, 0.5 - rel @ up / scale, rel @ forward


def project_ortho(spots, wnorm, camera, depth_map, sharp_rgba, depth_tol=0.03, margin=BORDER_MARGIN, trust=None):
    u, v, z = image_coords(spots, camera)
    forward = camera_axes(camera)[3]
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    facing = -(np.asarray(wnorm, dtype=np.float64) @ forward)
    sampled = bilinear_sample(sharp_rgba, u, v)
    depth = bilinear_sample(depth_map, u, v)
    valid = inside & (facing > FACING_RANGE[0]) & (np.abs(z - depth) <= depth_tol) & (sampled[:, 3] > 0.5)
    border = smoothstep(0.0, margin, u) * smoothstep(0.0, margin, 1 - u) * smoothstep(0.0, margin, v) * smoothstep(0.0, margin, 1 - v)
    trusted = bilinear_sample(trust, u, v) if trust is not None else 1.0
    weight = np.where(valid, border * smoothstep(*FACING_RANGE, facing) * trusted, 0.0).astype(np.float32)
    return Projection(valid, weight, sampled[:, :3], u, v)


def rnm_blend(base_ts, detail_ts, weight):
    flat = np.array((0.0, 0.0, 1.0))
    share = np.clip(np.asarray(weight, dtype=np.float64), 0.0, 1.0)[..., None]
    detail = unit(flat + share * (unit(detail_ts) - flat))
    lifted = unit(base_ts) + flat
    turned = detail * np.array((-1.0, -1.0, 1.0))
    blended = lifted * np.sum(lifted * turned, axis=-1, keepdims=True) / np.maximum(lifted[..., 2:3], 1e-6) - turned
    return unit(blended).astype(np.float32)


def camera_to_world(cam_normal_rgb, camera):
    _, right, up, forward, _ = camera_axes(camera)
    seen = np.asarray(cam_normal_rgb, dtype=np.float64)[..., :3] * 2.0 - 1.0
    return unit(seen[..., 0:1] * right + seen[..., 1:2] * up - seen[..., 2:3] * forward)


def world_to_tangent(world, wnorm, wtan, wbitan):
    tangent = np.stack([np.sum(world * np.asarray(axis, dtype=np.float64), axis=-1) for axis in (wtan, wbitan, wnorm)], axis=-1)
    tangent[..., 2] = np.maximum(tangent[..., 2], 0.05)
    return unit(tangent).astype(np.float32)


def camera_normal_to_tangent(cam_normal_rgb, camera, wnorm, wtan, wbitan):
    return world_to_tangent(camera_to_world(cam_normal_rgb, camera), wnorm, wtan, wbitan)


def rotate_between(vectors, source, target):
    source, target, vectors = unit(source), unit(target), np.asarray(vectors, dtype=np.float64)
    axis = np.cross(source, target)
    cosine = np.sum(source * target, axis=-1, keepdims=True)
    return unit(vectors * cosine + np.cross(axis, vectors) + axis * np.sum(axis * vectors, axis=-1, keepdims=True) / np.maximum(1.0 + cosine, 1e-6))


def detail_normal_to_tangent(cam_normal_rgb, cam_mean_rgb, camera, wnorm, wtan, wbitan):
    detail = rotate_between(camera_to_world(cam_normal_rgb, camera), camera_to_world(cam_mean_rgb, camera), wnorm)
    return world_to_tangent(detail, wnorm, wtan, wbitan)


def box_blur(image, mask, radius):
    image = np.asarray(image, dtype=np.float64)
    single = image.ndim == 2
    grid = image[..., None] if single else image
    weight = np.pad(np.asarray(mask, dtype=np.float64), radius)
    side = 2 * radius + 1
    counted = window_sums(integral(weight), side)
    blurred = np.stack([window_sums(integral(np.pad(grid[..., k], radius) * weight), side) for k in range(grid.shape[-1])], axis=-1) / np.maximum(counted, 1e-9)[..., None]
    blurred = blurred.astype(np.float32)
    return blurred[..., 0] if single else blurred


def upward_step(pos, covered):
    pos = np.asarray(pos, dtype=np.float32)
    covered = np.asarray(covered, dtype=bool)
    padded = np.pad(pos, ((1, 1), (0, 0), (0, 0)), mode='edge')
    known = np.pad(covered, ((1, 1), (0, 0)), constant_values=False)
    above, below = (known[:-2] & covered)[..., None], (known[2:] & covered)[..., None]
    step = np.where(above & below, padded[:-2] - padded[2:], 0.0)
    step = np.where(above & ~below, padded[:-2] - pos, step)
    return np.where(~above & below, pos - padded[2:], step).astype(np.float32)


def bitangents(pos, covered, wnorm, wtan):
    wnorm = unit(np.asarray(wnorm, dtype=np.float32))
    wtan = np.asarray(wtan, dtype=np.float32)
    wtan = unit(wtan - wnorm * np.sum(wtan * wnorm, axis=-1, keepdims=True))
    base = np.cross(wnorm, wtan)
    lean = np.sum(base * upward_step(pos, covered), axis=-1, keepdims=True)
    return wnorm, wtan, unit(np.where(lean < 0, -base, base))


def ortho_camera(centre, forward, scale, distance, up_hint=None):
    forward = unit(forward)
    hint = np.asarray(up_hint if up_hint is not None else (0.0, 0.0, 1.0), dtype=np.float64)
    if abs(float(forward @ unit(hint))) > 0.95:
        hint = np.array((0.0, 1.0, 0.0))
    right = unit(np.cross(forward, hint))
    up = unit(np.cross(right, forward))
    origin = np.asarray(centre, dtype=np.float64) - forward * distance
    return {'origin': origin.tolist(), 'right': right.tolist(), 'up': up.tolist(), 'forward': forward.tolist(), 'ortho_scale': float(scale)}


def survey_forward(turn, rise):
    yaw, pitch = np.radians(turn), np.radians(rise)
    return -unit(np.array((np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch))))


def fitted_scale(points, camera, pad=1.08):
    u, v, _ = image_coords(points, camera)
    scale = camera['ortho_scale']
    return float(max(np.ptp(u), np.ptp(v)) * scale * pad) if len(u) else float(scale)


def survey_camera(least, most, turn, rise, pad=1.08):
    least, most = np.asarray(least, dtype=np.float64), np.asarray(most, dtype=np.float64)
    centre, reach = (least + most) / 2, float(np.linalg.norm(most - least))
    corners = np.array([[x, y, z] for x in (least[0], most[0]) for y in (least[1], most[1]) for z in (least[2], most[2])])
    camera = ortho_camera(centre, survey_forward(turn, rise), 1.0, 2.0 * reach + 1e-6)
    camera['ortho_scale'] = fitted_scale(corners, camera, pad)
    return camera


def crop_pixels(box, side):
    u0, v0, u1, v1 = box[:4]
    return slice(int(round(v0 * side)), int(round(v1 * side))), slice(int(round(u0 * side)), int(round(u1 * side)))


def zone_camera(points, normals, survey, reach, pad=1.1, straighten=45.0):
    points, normals = np.asarray(points, dtype=np.float64), unit(normals)
    forward = np.asarray(survey['forward'], dtype=np.float64)
    facing = -(normals @ forward) > FACING_RANGE[0]
    if facing.sum() >= 16:
        pointing = unit(-normals[facing].mean(axis=0))
        if float(pointing @ forward) > np.cos(np.radians(straighten)):
            forward = pointing
    centre = np.median(points, axis=0)
    camera = ortho_camera(centre, forward, 1.0, 2.0 * reach + 1e-6, survey['up'])
    keep = points[facing] if facing.sum() >= 16 else points
    u, v, _ = image_coords(keep, camera)
    spread = max(np.percentile(u, 98) - np.percentile(u, 2), np.percentile(v, 98) - np.percentile(v, 2)) if len(u) else 0.0
    camera['ortho_scale'] = float(max(spread * pad, 1e-4))
    return camera


def pick_zones(candidates, max_dim, count, spacing=ZONE_SPACING):
    chosen = []
    for candidate in sorted(candidates, key=lambda item: item['score'], reverse=True):
        centre = np.asarray(candidate['centre'], dtype=np.float64)
        if all(np.linalg.norm(centre - np.asarray(other['centre'])) >= spacing * max_dim for other in chosen):
            chosen.append(candidate)
        if len(chosen) == count:
            break
    return chosen


def ortho_depth(positions, camera):
    return image_coords(positions, camera)[2]


def blend_detail(base_ts, total, weight, strength):
    share = np.clip(weight, 0.0, 1.0) * strength
    mean = unit(np.where((weight > 0)[..., None], total, np.array((0.0, 0.0, 1.0), dtype=np.float32)))
    return rnm_blend(base_ts, mean, share)


def blend_colour(base, total, weight):
    share = np.clip(weight, 0.0, 1.0)[..., None]
    mean = total / np.maximum(weight, 1e-6)[..., None]
    return (base * (1.0 - share) + mean * share).astype(np.float32)
