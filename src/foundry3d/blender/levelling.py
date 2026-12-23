import math

import numpy as np

MAX_TILT = 35.0
GRID = 1.0
NUDGE, NUDGE_STEP = 1.5, 0.2
POLISH, POLISH_KEEP = 3, 0.9
SMALLEST = 0.02
BUCKET = 1.0
CLUSTERS = 64
RESTING = 0.004
GAIN = 1.25
NEAR = 0.02
ROWS = 256
BUDGET = 8_000_000
DOWN = np.array([0.0, 0.0, -1.0])


def turned(points, across, degrees):
    angle = math.radians(degrees)
    out = np.array(points, dtype=np.float64, copy=True)
    out[:, across] = points[:, across] * math.cos(angle) - points[:, 2] * math.sin(angle)
    out[:, 2] = points[:, across] * math.sin(angle) + points[:, 2] * math.cos(angle)
    return out


def levelled(points, angles):
    return turned(turned(np.asarray(points, dtype=np.float64), 1, angles[0]), 0, angles[1])


def outermost(spots):
    if len(spots) <= 2 * ROWS:
        return spots
    low, high = spots[:, 1].min(), spots[:, 1].max()
    row = np.minimum(((spots[:, 1] - low) / max(high - low, 1e-12) * ROWS).astype(np.int64), ROWS - 1)
    order = np.lexsort((spots[:, 0], row))
    row = row[order]
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    ends = np.r_[starts[1:], len(row)] - 1
    return spots[order[np.unique(np.r_[starts, ends])]]


def hull(spots):
    spots = np.unique(outermost(np.asarray(spots, dtype=np.float64)), axis=0)
    if len(spots) < 3:
        return spots

    def chain(ordered):
        kept = []
        for spot in ordered:
            while len(kept) >= 2 and (kept[-1][0] - kept[-2][0]) * (spot[1] - kept[-2][1]) - (kept[-1][1] - kept[-2][1]) * (spot[0] - kept[-2][0]) <= 0:
                kept.pop()
            kept.append(spot)
        return kept
    lower, upper = chain(spots), chain(spots[::-1])
    return np.array(lower[:-1] + upper[:-1])


def area(ring):
    if len(ring) < 3:
        return 0.0
    return 0.5 * abs(float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])))


def inside(ring, spot, slack):
    if len(ring) < 3:
        return False
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.maximum(np.hypot(edges[:, 0], edges[:, 1]), 1e-12)
    offsets = spot - ring
    return bool(((edges[:, 0] * offsets[:, 1] - edges[:, 1] * offsets[:, 0]) / lengths >= -slack).all())


def tilt_of(normal):
    return math.degrees(math.acos(min(1.0, max(-1.0, -float(normal[2])))))


def bearings(normals):
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    first = np.arctan(normals[:, 1] / normals[:, 2])
    lowered = normals[:, 1] * np.sin(first) + normals[:, 2] * np.cos(first)
    return np.degrees(np.stack([first, np.arctan(normals[:, 0] / lowered)], axis=1))


def angles_of(normal):
    return [float(a) for a in bearings(normal)[0]]


def normal_of(angles):
    return turned(turned(DOWN[None, :], 0, -angles[1]), 1, -angles[0])[0]


def arc(normal):
    normal = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
    axis = np.cross(normal, DOWN)
    cosine = float(normal @ DOWN)
    if cosine > 1.0 - 1e-12:
        return np.eye(3)
    cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + cross + cross @ cross / (1.0 + cosine)


def blur(step, size):
    return math.sin(math.radians(step / 2)) * size


def downward(normals):
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals[lengths > 1e-12] / lengths[lengths > 1e-12, None]
    return normals[-normals[:, 2] >= math.cos(math.radians(MAX_TILT))]


def clustered(normals, weights=None):
    normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    weights = np.ones(len(normals)) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    lengths = np.linalg.norm(normals, axis=1)
    keep = (lengths > 1e-12) & (weights > 0)
    normals, weights = normals[keep] / lengths[keep, None], weights[keep]
    keep = -normals[:, 2] >= math.cos(math.radians(MAX_TILT))
    normals, weights = normals[keep], weights[keep]
    if not len(normals):
        return DOWN[None, :]
    buckets = np.round(bearings(normals) / BUCKET).astype(np.int64)
    keys = buckets[:, 0] * 100003 + buckets[:, 1]
    order = np.lexsort((-weights, keys))
    keys, normals, weights = keys[order], normals[order], weights[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    totals = np.add.reduceat(weights, starts)
    ranked = starts[np.argsort(-totals, kind='stable')][:CLUSTERS]
    return np.vstack((DOWN, normals[ranked]))


def gridded(step=GRID):
    offsets = np.arange(-MAX_TILT, MAX_TILT + step / 2, step)
    normals = [normal_of((a, b)) for a in offsets for b in offsets]
    return np.vstack((DOWN, downward(normals)))


def nudged(normal, span=NUDGE, step=NUDGE_STEP):
    base = angles_of(normal)
    offsets = np.arange(-span, span + step / 2, step)
    return downward([normal_of((base[0] + a, base[1] + b)) for a in offsets for b in offsets])


class Rest:
    def __init__(self, points, centre=None):
        self.points = np.asarray(points, dtype=np.float64)
        self.centre = self.points.mean(axis=0) if centre is None else np.asarray(centre, dtype=np.float64)
        self.tall = float(np.ptp(self.points[:, 2]))
        self.size = math.sqrt(max(float(np.ptp(self.points[:, 0]) * np.ptp(self.points[:, 1])), 1e-12))

    def footprints(self, normals, slack):
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        chunk = max(1, BUDGET // max(len(self.points), 1))
        found = []
        for start in range(0, len(normals), chunk):
            part = normals[start:start + chunk]
            heights = -(self.points @ part.T)
            floors = heights.min(axis=0)
            resting = heights < floors + RESTING * self.tall + slack
            for k, normal in enumerate(part):
                found.append(self.footprint(normal, np.flatnonzero(resting[:, k])))
        return found

    def footprint(self, normal, resting):
        turn = arc(normal)
        ring = hull((self.points[resting] @ turn.T)[:, :2])
        return area(ring), inside(ring, (turn @ self.centre)[:2], NEAR * self.size)

    def scores(self, normals, slack):
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        prior = np.cos(np.radians([tilt_of(n) for n in normals])) ** 2
        least = SMALLEST * self.size ** 2
        return np.array([spread * upright if steady and spread >= least else 0.0 for (spread, steady), upright in zip(self.footprints(normals, slack), prior)])

    def fitted(self, normal, slack):
        for _ in range(POLISH):
            heights = -(self.points @ normal)
            spots = self.points[heights < heights.min() + RESTING * self.tall + slack]
            if len(spots) < 3:
                return normal
            values, axes = np.linalg.eigh(np.cov((spots - spots.mean(axis=0)).T))
            if values[1] <= 1e-9 * max(values[2], 1e-30):
                return normal
            plane = axes[:, 0] if axes[2, 0] < 0 else -axes[:, 0]
            if math.degrees(math.acos(min(1.0, float(plane @ normal)))) > NUDGE:
                return normal
            normal = plane
        return normal

    def soles(self, normals):
        found = []
        for normal in np.asarray(normals, dtype=np.float64).reshape(-1, 3):
            heights = -(self.points @ normal)
            floor = heights.min()
            resting = np.flatnonzero(heights < floor + RESTING * (heights.max() - floor))
            found.append(area(hull((self.points[resting] @ arc(normal).T)[:, :2])))
        return np.array(found)

    def flattest(self, normals, seed, slack):
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        near = np.degrees(np.arccos(np.clip(normals @ seed, -1.0, 1.0))) <= NUDGE
        family = normals[near][self.scores(normals[near], slack) > 0]
        if not len(family):
            return seed
        soles = self.soles(np.vstack((seed, family)))
        return seed if soles[0] >= soles.max() else family[int(np.argmax(soles[1:]))]

    def best(self, normals, slack):
        normals = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        scores = self.scores(normals, slack)
        tilts = np.array([tilt_of(n) for n in normals])
        pick = int(np.lexsort((tilts, -scores))[0])
        return normals[pick], float(scores[pick])


def searched(rest):
    fine = blur(NUDGE_STEP, rest.size)
    coarse, _ = rest.best(gridded(), blur(GRID, rest.size))
    seed, seeded = rest.best(np.vstack((coarse, nudged(coarse))), fine)
    if seeded > 0 and tilt_of(seed) > 0:
        polished = rest.fitted(seed, fine)
        polish_score = float(rest.scores(polished, fine)[0])
        if polish_score >= POLISH_KEEP * seeded:
            seed, seeded = polished, polish_score
    return seed, seeded, fine


def resting(points, normals=None, weights=None, centre=None):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3 or float(np.ptp(points[:, 2])) <= 0:
        return np.eye(3), [0.0, 0.0]
    rest = Rest(points, centre)
    exact = normals is not None
    if exact:
        slack = blur(NUDGE_STEP, rest.size)
        facets = clustered(normals, weights)
        seed, seeded = rest.best(facets, slack)
        if seeded > 0 and tilt_of(seed) > 0:
            seed = rest.flattest(facets, seed, slack)
    else:
        seed, seeded, slack = searched(rest)
    upright = float(rest.scores(DOWN, slack)[0])
    beyond = not exact and tilt_of(seed) >= MAX_TILT - GRID / 2
    if seeded <= 0 or seeded < GAIN * upright or beyond:
        return np.eye(3), [0.0, 0.0]
    return arc(seed), [round(a, 2) for a in angles_of(seed)]


def levelling(points, normals=None, weights=None, centre=None):
    return resting(points, normals, weights, centre)[1]
