import numpy as np
from scipy.ndimage import gaussian_filter as blur, map_coordinates
from scipy.special import ndtri
from scipy.optimize import linear_sum_assignment


def intensity(x):
    return ndtri((x.astype(float) + 0.5) / 256)


Y, X = np.mgrid[:80, :80]
R = np.hypot(Y - 39.5, X - 39.5)


def fit(A, B, scale=1):
    # Model both photometric and spatial nuisance terms on the unexposed rim.
    a, b = [blur(intensity(u), 1.2) for u in [A, B]]
    mk = (R > 17) & (R < 34)
    q = np.zeros(2)
    for j in range(6):
        k = map_coordinates(a, [Y + q[0], X + q[1]], order=1, mode="nearest")
        dy, dx = np.gradient(k)
        mat = np.array(
            [np.ones_like(k), k, k - blur(k, 3), dy, dx, Y / 40 - 1, X / 40 - 1]
        )
        e = mat[:, mk]
        p = np.linalg.lstsq(e.T, b[mk], rcond=None)[0]
        step = np.clip(p[3:5] / max(0.4, p[1]), -1, 1)
        q += step
        if np.max(abs(step)) < 0.01:
            break
    err = np.einsum("i,ijk->jk", p, mat) - b
    # A pit is an isolated loss of radiance around the aim point.
    z = blur(err, 3.3 * scale) - blur(err, 11 * scale)
    w = blur(err, 5 * scale)
    m = np.exp(-((R / 16) ** 2) * 0.45) * np.minimum(z, w * 0.9)
    i, j = np.unravel_index(np.argmax(np.where(R < 15, m, -10)), m.shape)
    sig = np.sqrt(np.mean(z[mk] ** 2) + 0.075**2)
    return np.array(
        [
            m[i, j] / sig,
            z[i, j],
            w[i, j],
            i - 40,
            j - 40,
            sig,
            np.corrcoef(k[mk], b[mk])[0, 1],
            np.std(err[mk]),
        ]
    )


def pair_images(first, last):
    # Match textures away from potential excavations and estimate gross motion.
    s = len(first)
    f = intensity(np.concatenate((first, last)))
    a = blur(f, (0, 1.3, 1.3)) - blur(f, (0, 5.5, 5.5))
    grid = np.arange(11, 70, 3)
    j, i = np.meshgrid(grid, grid)
    mask = (j - 39.5) ** 2 + (i - 39.5) ** 2 > 17**2
    j, i = j[mask], i[mask]

    def norm(z):
        return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-9)

    reference = norm(a[s:, j, i])
    best = np.full((s, s), -np.inf)
    which = np.zeros((s, s, 3), int)
    for r in range(4):
        moving = np.rot90(a[:s], r, axes=(1, 2))
        for dy in range(-6, 7, 2):
            for dx in range(-6, 7, 2):
                q = norm(moving[:, j + dy, i + dx]) @ reference.T
                good = q > best
                which[good] = [r, dy, dx]
                best[good] = q[good]
    h, k = linear_sum_assignment(-best)
    aligned = []
    for row, m in zip(h, k):
        r, dy, dx = which[row, m]
        aligned.append(np.roll(np.rot90(first[row], r), (-dy, -dx), axis=(0, 1)))
    return k, aligned, best[h, k]


def solve_case(first, last, scale=1):
    k, aligned, corr = pair_images(first, last)
    stats = np.stack([fit(f, last[i], scale) for f, i in zip(aligned, k)])
    return k, corr, stats
