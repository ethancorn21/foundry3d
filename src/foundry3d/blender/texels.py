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
