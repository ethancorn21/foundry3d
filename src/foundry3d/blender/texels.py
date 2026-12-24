import numpy as np


def halved(grid):
    tall, wide = grid.shape[:2]
    padded = np.zeros(((tall + 1) // 2 * 2, (wide + 1) // 2 * 2) + grid.shape[2:], dtype=grid.dtype)
    padded[:tall, :wide] = grid
    return padded.reshape(padded.shape[0] // 2, 2, padded.shape[1] // 2, 2, *grid.shape[2:]).sum(axis=(1, 3))


def doubled(grid, shape):
    return np.repeat(np.repeat(grid, 2, axis=0), 2, axis=1)[:shape[0], :shape[1]]


def pulled(values, known, fallback):
    values = np.asarray(values, dtype=np.float32)
    known = np.asarray(known, dtype=bool)
    single = values.ndim == 2
    if single:
        values = values[..., None]
    if not known.any():
        filled = np.broadcast_to(np.asarray(fallback, dtype=np.float32), values.shape).copy()
        return filled[..., 0] if single else filled
    weight = known.astype(np.float32)
    levels = [(values * weight[..., None], weight)]
    while levels[-1][1].shape != (1, 1):
        total, weight = levels[-1]
        levels.append((halved(total), halved(weight)))
    total, weight = levels[-1]
    filled = total / weight[..., None]
    for total, weight in reversed(levels[:-1]):
        coarse = doubled(filled, weight.shape)
        seen = weight > 0
        coarse[seen] = total[seen] / weight[seen][:, None]
        filled = coarse
    filled = np.where(known[..., None], values, filled).astype(np.float32)
    return filled[..., 0] if single else filled


def normals_filled(pixels, known, rise=0.05):
    pixels = np.asarray(pixels, dtype=np.float32)
    known = np.asarray(known, dtype=bool)
    vectors = pulled(pixels * 2.0 - 1.0, known, (0.0, 0.0, 1.0))
    vectors[..., 2] = np.maximum(vectors[..., 2], rise)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.where(known[..., None], pixels, vectors * 0.5 + 0.5).astype(np.float32)


def worth_rescue(missed, covered, floor):
    return int(np.count_nonzero(missed & covered)) > floor * max(int(np.count_nonzero(covered)), 1)


def composited(first, second, take):
    if first is None or second is None:
        return first
    take = np.asarray(take, dtype=bool)
    return np.where(take.reshape(take.shape + (1,) * (np.ndim(first) - take.ndim)), second, first).astype(np.float32)


def relief_flaws(pixels, steepest):
    black = pixels.max(axis=-1) < 0.004
    return black, (pixels[..., 2] < steepest) & ~black


def miss_rate(missed, covered):
    return round(int(missed) / max(int(np.count_nonzero(covered)), 1), 4)


def atlas_rates(covered, painted):
    surface = int(np.count_nonzero(covered))
    return {'uvCoverage': round(surface / max(covered.size, 1), 3), 'colourMissRate': miss_rate(surface - int(np.count_nonzero(painted & covered)), covered)}


def unpainted(hit):
    return ~np.asarray(hit, dtype=bool)


def painted_texels(covered, hit, seat):
    covered = np.asarray(covered, dtype=bool)
    painted = covered.copy()
    painted[covered] = ~unpainted(np.asarray(hit, dtype=bool)[covered]) | np.asarray(seat, dtype=bool)
    return painted
