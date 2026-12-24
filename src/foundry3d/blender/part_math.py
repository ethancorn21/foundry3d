import math

import numpy as np

import touchup_math as tm

EMBED = 0.004
MOUNT_PERCENTILE = 92
BAND = 0.15
FLIP_MARGIN = 1.15
SMALLEST, LARGEST = 0.04, 0.6
SPREAD = (5, 95)
MOST_RAYS = 4000
LEAST_HITS = 8
OPAQUE = 0.5
SIDE_MARGIN = 0.05


def unit(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def brushed_pixels(mask, most=MOST_RAYS, threshold=OPAQUE):
    rows, columns = np.nonzero(np.asarray(mask) > threshold)
    if len(rows) > most:
        pick = np.linspace(0, len(rows) - 1, most).round().astype(np.int64)
        rows, columns = rows[pick], columns[pick]
    return rows, columns


def view_basis(camera):
    origin = tm.three_to_blender(camera['position'])
    right, up, forward = tm.blender_camera_basis(origin, tm.three_to_blender(camera['target']), tm.three_to_blender(camera['up']))
    return origin, right, up, forward


def view_rays(camera, rows, columns, shape):
    tall, wide = shape[:2]
    origin, right, up, forward = view_basis(camera)
    tan_y = math.tan(math.radians(float(camera['fov'])) / 2)
    tan_x = tan_y * float(camera['aspect'])
    x = (2.0 * (np.asarray(columns) + 0.5) / wide - 1.0) * tan_x
    y = (1.0 - 2.0 * (np.asarray(rows) + 0.5) / tall) * tan_y
    directions = unit(forward[None, :] + x[:, None] * right[None, :] + y[:, None] * up[None, :])
    return np.broadcast_to(origin, directions.shape).copy(), directions


def front_rays(box, least, most, count=48, back=False):
    u0, v0, u1, v1 = box
    least, most = np.asarray(least, dtype=np.float64), np.asarray(most, dtype=np.float64)
    reach = float(np.linalg.norm(most - least)) + 1.0
    us, vs = np.meshgrid(np.linspace(u0, u1, count), np.linspace(v0, v1, count))
    us, vs = us.ravel(), vs.ravel()
    x = least[0] + (1.0 - us if back else us) * (most[0] - least[0])
    z = most[2] - vs * (most[2] - least[2])
    y = np.full_like(x, most[1] + reach if back else least[1] - reach)
    direction = np.array((0.0, -1.0, 0.0) if back else (0.0, 1.0, 0.0))
    right = np.array((-1.0, 0.0, 0.0) if back else (1.0, 0.0, 0.0))
    return np.stack((x, y, z), axis=-1), np.tile(direction, (len(x), 1)), right, np.array((0.0, 0.0, 1.0))


def facing_rays(normals, directions):
    normals = unit(normals)
    turn = np.where(np.sum(normals * directions, axis=-1) > 0, -1.0, 1.0)
    return normals * turn[:, None]


def flatness(normals):
    if not len(normals):
        return 0.0
    normals = unit(normals)
    return float(np.mean(np.abs(normals @ unit(normals.mean(axis=0)))))


def tangent_axes(normal, right):
    right = np.asarray(right, dtype=np.float64)
    flat = right - np.dot(right, normal) * normal
    if np.linalg.norm(flat) < 1e-6:
        flat = np.cross(normal, (0.0, 0.0, 1.0)) if abs(normal[2]) < 0.9 else np.cross(normal, (0.0, 1.0, 0.0))
    flat = unit(flat)
    return flat, unit(np.cross(normal, flat))


def surface_anchor(points, normals, directions, right):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < LEAST_HITS:
        raise ValueError('the painted area does not cover the model; paint over the object itself')
    normals = facing_rays(normals, np.asarray(directions, dtype=np.float64))
    normal = unit(normals.mean(axis=0))
    along, above = tangent_axes(normal, right)
    centre = np.median(points, axis=0)
    u, v = (points - centre) @ along, (points - centre) @ above
    lo_u, hi_u = np.percentile(u, SPREAD)
    lo_v, hi_v = np.percentile(v, SPREAD)
    middle = ((lo_u + hi_u) / 2, (lo_v + hi_v) / 2)
    anchor = points[int(np.argmin((u - middle[0]) ** 2 + (v - middle[1]) ** 2))]
    return {
        'anchor': anchor.tolist(), 'normal': normal.tolist(), 'right': along.tolist(), 'up': above.tolist(),
        'span_u': float(hi_u - lo_u), 'span_v': float(hi_v - lo_v), 'hits': int(len(points)), 'flatness': round(flatness(normals), 4),
    }


def band_area(points, front):
    points = np.asarray(points, dtype=np.float64)
    low, high = points[:, 1].min(), points[:, 1].max()
    thick = max(high - low, 1e-9)
    band = points[points[:, 1] < low + BAND * thick] if front else points[points[:, 1] > high - BAND * thick]
    if len(band) <= 3:
        return 0.0
    return float(np.ptp(band[:, 0]) * np.ptp(band[:, 2]))


def mount_flip(points):
    return band_area(points, True) > band_area(points, False) * FLIP_MARGIN


def fit_scale(wide, tall, span_u, span_v, model_size):
    wide, tall = max(float(wide), 1e-9), max(float(tall), 1e-9)
    scale = min(float(span_u) / wide, float(span_v) / tall)
    largest = max(wide, tall) * scale
    least, most = SMALLEST * model_size, LARGEST * model_size
    if largest < least:
        scale *= least / max(largest, 1e-12)
    elif largest > most:
        scale *= most / largest
    return float(scale)


def turned(flip):
    return np.diag((-1.0, -1.0, 1.0)) if flip else np.eye(3)


def mount_basis(normal, right, up):
    return np.column_stack((np.asarray(right, dtype=np.float64), -np.asarray(normal, dtype=np.float64), np.asarray(up, dtype=np.float64)))


def mount_matrix(points, anchor, model_size, embed=EMBED):
    points = np.asarray(points, dtype=np.float64)
    flip = mount_flip(points)
    spun = points @ turned(flip).T
    low, high = spun.min(axis=0), spun.max(axis=0)
    scale = fit_scale(high[0] - low[0], high[2] - low[2], anchor['span_u'], anchor['span_v'], model_size)
    sized = spun * scale
    centre = np.array(((low[0] + high[0]) / 2 * scale, np.percentile(sized[:, 1], MOUNT_PERCENTILE), (low[2] + high[2]) / 2 * scale))
    basis = mount_basis(anchor['normal'], anchor['right'], anchor['up'])
    normal = np.asarray(anchor['normal'], dtype=np.float64)
    seat = np.asarray(anchor['anchor'], dtype=np.float64) - normal * embed * model_size
    matrix = np.eye(4)
    matrix[:3, :3] = basis @ (scale * turned(flip))
    matrix[:3, 3] = seat - basis @ centre
    return matrix, {'flipped': bool(flip), 'scale': scale, 'seat': seat.tolist(), 'size': ((high - low) * scale).tolist(), 'embed': embed * model_size}


def moved(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def floor_lift(points, floor):
    lowest = float(np.asarray(points)[:, 2].min())
    return max(float(floor) - lowest, 0.0)


def chosen_side(front, back):
    if back is None or back['hits'] < LEAST_HITS:
        return front, 'front'
    if front is None or front['hits'] < LEAST_HITS:
        return back, 'back'
    return (back, 'back') if back['flatness'] > front['flatness'] + SIDE_MARGIN else (front, 'front')
