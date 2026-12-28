"""Separate reflected transmission sums, calibrate the scan and recover detector records."""

from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.signal import fftconvolve


def table(volume, angles, start, width):
    y, x = np.indices((128, 128)).reshape(2, -1) - 63.5
    out = {}
    for angle in angles:
        a = np.deg2rad(angle)
        u = 86 + x * np.cos(a) + y * np.sin(a)
        lo = np.floor(u).astype(int)
        t = u - lo
        out[angle] = np.array(
            [
                (
                    np.bincount(lo + 32, v * (1 - t), 256)
                    + np.bincount(lo + 33, v * t, 256)
                )[32 + start : 32 + start + width]
                for v in volume
            ]
        )
    return out


def calibrate(volume, folder):
    from scipy.optimize import linear_sum_assignment

    refs = [5, 45, 81]

    def normalize(t):
        t = gaussian_filter(t, [0] * (t.ndim - 1) + [1.5])
        t = t - t.mean(-1, keepdims=True)
        return t / np.linalg.norm(t, axis=-1, keepdims=True)

    targets = normalize(
        np.stack([load(folder / f"cal{i:02}.png")[:, 10:150] for i in refs])
    )
    opts = [(p, d) for p in range(0, 360, 12) for d in [-1, 1]]
    bank = table(
        volume, {(p + d * 2 * i) % 360 for p, d in opts for i in refs}, 10, 140
    )
    quality = np.stack(
        [
            sum(
                targets[j] @ normalize(bank[(p + d * 2 * i) % 360]).T
                for j, i in enumerate(refs)
            )
            for p, d in opts
        ]
    )
    rows, order = linear_sum_assignment(-quality.max(0))
    best = quality[:, rows, order].argmax(0)
    return (
        order,
        np.array([opts[k][0] for k in best]),
        np.array([opts[k][1] for k in best]),
    )


def project(volume, order, phase, sense):
    angles = (phase[None, :] + np.arange(1, 90, 2)[:, None] * 2 * sense[None, :]) % 360
    bank = table(volume, np.unique(angles), 45, 80)
    return np.array([[bank[a][idx] for a, idx in zip(view, order)] for view in angles])


def scores(v, q):
    n, m = q.shape
    cq = q - q.mean(0)
    vv = np.pad(v.cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    sq = np.pad((v * v).cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    std = sq[:, n:] - sq[:, :-n] - (vv[:, n:] - vv[:, :-n]) ** 2 / n
    norm = np.sqrt(np.lib.stride_tricks.sliding_window_view(std, m, axis=2).sum(-1))
    return np.stack(
        [
            fftconvolve(v, t[None, ::-1, ::-1], mode="valid", axes=(1, 2))
            / (norm * np.linalg.norm(cq))
            for t in (cq, cq[:, ::-1])
        ]
    )


def load(path):
    return np.asarray(Image.open(path), dtype=float)


def modes(images):
    # Four simultaneous eigenspaces of horizontal and vertical reversal.
    a = images[:, :13, :6]
    b = images[:, :13, ::-1][:, :, :6]
    c = images[:, ::-1, :6][:, :13]
    d = images[:, ::-1, ::-1][:, :13, :6]
    return (
        np.stack([a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]).reshape(
            4, len(a), -1
        )
        / 4
    )


def invert_modes(z):
    a, b, c, d = z.reshape(4, -1, 13, 6)
    top = np.concatenate([a + b + c + d, (a - b + c - d)[:, :, ::-1]], axis=2)
    bottom = np.concatenate([a + b - c - d, (a - b - c + d)[:, :, ::-1]], axis=2)
    return np.concatenate([top, bottom[:, ::-1]], axis=1)


def fold(t):
    a, b, c, d = t.reshape(-1, 26, 4, 12).transpose(2, 0, 1, 3)
    return np.concatenate([modes((a + b + c + d) / 2), modes((a - b + c - d) / 2)])


def unfold(g):
    a, b = invert_modes(g[:4]), invert_modes(g[4:])
    return np.concatenate([a + b, a - b, a + b, a - b], axis=2) / 2


def unwire(images, diagnostics=None):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist, squareform

    # Pool column discontinuity over all images and rows. Refine a greedy
    # circular traversal with two-edge exchanges, fixing the first edge.
    dist = squareform(pdist(images.reshape(-1, 48).T, "cityblock"))
    order = [0, 1]
    while len(order) < 48:
        order.append(next(i for i in np.argsort(dist[order[-1]]) if i not in order))
    while True:
        cost = dist[np.ix_(order, order)]
        change, i, j = min(
            (
                cost[i - 1, j]
                + cost[i, (j + 1) % 48]
                - cost[i - 1, i]
                - cost[j, (j + 1) % 48],
                i,
                j,
            )
            for i in range(2, 47)
            for j in range(i + 1, 48)
        )
        if change >= 0:
            break
        order[i : j + 1] = reversed(order[i : j + 1])
    aligned = images[:, :, order]
    # Pool lag costs for adjacent lines sharing a timing profile.
    error = np.stack(
        [
            np.square(aligned[:, :-1] - np.roll(aligned[:, 1:], d, axis=2)).sum(2)
            for d in range(0, 48, 4)
        ],
        axis=2,
    )
    error /= error.mean(axis=2, keepdims=True)
    labels = fcluster(
        linkage(error.reshape(32, -1), method="ward"), 8, criterion="maxclust"
    )
    assert np.all(np.unique(labels, return_counts=True)[1] == 4)
    starts = np.zeros((32, 26), int)
    gaps = []
    for label in np.unique(labels):
        pooled = error[labels == label].sum(0)
        ranked = np.sort(pooled, axis=1)
        gaps.append(np.min(ranked[:, 1] / ranked[:, 0]))
        starts[labels == label, 1:] = np.cumsum(4 * pooled.argmin(1)) % 48
    if diagnostics is not None:
        diagnostics["min_lag_ratio"] = float(min(gaps))
    return np.take_along_axis(
        aligned, (np.arange(48) - starts[:, :, None]) % 48, axis=2
    )


def correct(images, diagnostics=None):
    u, w = np.meshgrid(np.linspace(-1, 1, 48), np.linspace(-1, 1, 26))
    basis = np.stack([u, w, u**2, w**2, u * w]).reshape(5, -1)

    def undo(x):
        inv = (1 / (1 + x.reshape(32, 5) @ basis)).reshape(images.shape)
        # The pre-gain signal has zero spatial mean, fixing the unknown pedestal.
        offset = (images * inv).sum((1, 2), keepdims=True) / inv.sum(
            (1, 2), keepdims=True
        )
        t = (images - offset) * inv
        return t / np.linalg.norm(t, axis=(1, 2), keepdims=True), inv

    def cost(x):
        t, inv = undo(x)
        z = fold(t)
        # After correction each parity matrix must have rank at most 24.
        # Differentiate the energy in its eight-dimensional left nullspace.
        w, v = np.linalg.eigh(z @ z.transpose(0, 2, 1))
        lo = v[:, :, :8]
        grad = unfold(lo @ (lo.transpose(0, 2, 1) @ z))
        grad -= t * (grad * t).sum((1, 2), keepdims=True)
        grad -= (grad * inv).sum((1, 2), keepdims=True) / inv.sum((1, 2), keepdims=True)
        return 1e5 * w[:, :8].sum(), -5e4 * (
            (grad * t * inv).reshape(32, -1) @ basis.T
        ).ravel()

    opt = minimize(
        cost,
        np.zeros(160),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.16, 0.16)] * 160,
        options={"ftol": 1e-10, "maxiter": 800},
    )
    if diagnostics is not None:
        diagnostics.update(iterations=int(opt.nit), tail_energy=float(opt.fun / 1e5))
    return undo(opt.x)[0]


def separate(images, diagnostics=None):
    from itertools import combinations

    t = correct(unwire(images, diagnostics), diagnostics)
    features = fold(t)
    u, s, _ = np.linalg.svd(features, full_matrices=False)
    u = u[:, :, :24]
    proj = u @ u.transpose(0, 2, 1)
    # A latent channel contributes a sparse column in every left subspace.
    keys = np.array(list(combinations(range(len(images)), 4)))
    blocks = proj[:, keys[:, :, None], keys[:, None, :]]
    eig, vec = np.linalg.eigh(blocks)
    miss = np.maximum(0, 1 - eig[:, :, -1])
    order = miss.sum(0).argsort()
    supports = keys[order[:24]]
    assert np.all(np.bincount(supports.ravel(), minlength=32) == 3)

    # The complex first block harmonic and its horizontal reflection
    # are a two-dimensional representation of the dihedral group.
    def harmonic(a):
        return np.fft.fft(a.reshape(32, 26, 4, 12), axis=2)[:, :, 1]

    z = np.concatenate([harmonic(t), harmonic(t[:, :, ::-1])])
    z = (z[:, :13] + z[:, ::-1][:, :13]).reshape(64, -1)
    left = np.linalg.svd(z, full_matrices=False)[0][:, 48:].conj().T
    from itertools import product

    choices = np.array([(0,) + a for a in product(range(4), repeat=3)])
    mix = np.zeros((32, 16, 24, 16))

    def perm(a, h, v, r):
        return np.roll(a[:: 1 - 2 * v, :: 1 - 2 * h], r * 12, axis=1)

    group = list(product(range(2), range(2), range(4)))
    observed = np.array([[perm(a, *g)[:13, :6].ravel() for g in group] for a in t])
    margins = []
    routes = [[] for _ in images]
    # Fix each component relative to its first occurrence. Projection matching
    # below resolves both remaining global reflection bits per component.
    for j, (k, ids) in enumerate(zip(order, supports)):
        cols = vec[:, k, :, -1].copy()
        cols *= np.sign(cols[:, 0:1])
        assert (cols[0] > 0).all()
        gain = np.mean(abs(cols), axis=0)
        h = np.sign(cols[1])
        v = np.sign(cols[2])
        assert np.all(np.sign(cols[3]) == h * v)
        # Rotation and reflection do not commute. Fit phase for both lifted rows.
        score = 0
        for bit in [0, 1]:
            side = (h < 0).astype(int) ^ bit
            phases = (-1j) ** (choices * (1 - 2 * side))
            score += (
                np.linalg.norm((phases * gain) @ left[:, ids + 32 * side].T, axis=1)
                ** 2
            )
        kbest = np.argsort(score)
        margins.append([score[kbest[0]], score[kbest[1]]])
        for idx, lr, ud, r, g in zip(ids, h, v, choices[kbest[0]], gain):
            lr, ud = int(lr < 0), int(ud < 0)
            routes[idx].append((j, lr, ud))
            for m, (H, V, R) in enumerate(group):
                n = group.index((lr ^ H, ud ^ V, (R + (1 - 2 * H) * r) % 4))
                mix[idx, m, j, n] = g
    mix = mix.reshape(512, 384)
    obs = observed.reshape(512, -1)
    recovered = np.linalg.pinv(mix) @ obs
    patches = np.zeros((24, 26, 48))
    for a, parts in zip(patches, recovered.reshape(24, 16, 13, 6)):
        for g, part in zip(group, parts):
            index = perm(np.arange(a.size).reshape(a.shape), *g)[:13, :6]
            a.ravel()[index] = part
    if diagnostics is not None:
        diagnostics.update(
            singular_gap=(s[:, 23] / s[:, 24]).tolist(),
            true_max=float(miss.sum(0)[order[23]]),
            other_min=float(miss.sum(0)[order[24]]),
            conditioning=float(np.linalg.cond(mix)),
            phase_max=float(np.max(margins, axis=0)[0]),
            runner_min=float(np.min(margins, axis=0)[1]),
            relative_residual=float(
                np.linalg.norm(mix @ recovered - obs) / np.linalg.norm(obs)
            ),
        )
    return patches, routes


def match(views, signal, blur=0.8):
    # Transmission decreases with attenuation. Gains and offsets are unknown.
    candidates = []
    for step in range(4):
        q = gaussian_filter(-np.roll(signal, 12 * step, axis=1), (0, blur))
        candidates.append(np.stack([scores(views, q), scores(views, q[::-1])]))
    s = np.max(candidates, axis=0)
    s[:, :, [2, 22, 40]] = -np.inf
    v, h, j, y, x = map(int, np.unravel_index(s.argmax(), s.shape))
    top = np.partition(s.ravel(), -2)[-2:]
    return [2 * j + 1, 45 + x, y, h, v], float(top[1]), float(top[1] - top[0])


def solve(folder, diagnostics=None):
    volume = np.stack([load(folder / f"z{z:02}.png") - 128 for z in range(48)]).reshape(
        48, -1
    )
    geom = calibrate(volume, folder)
    views = project(volume, *geom)
    packets = np.stack([load(folder / f"q{i:02}.png") for i in range(1, 33)])
    signals, routes = separate(packets, diagnostics)
    peaks = [match(views, q) for q in signals]
    if diagnostics is not None:
        diagnostics.update(geometry=geom, peaks=peaks)
    return assemble(routes, peaks)


def assemble(routes, peaks):
    out = {}
    for n, route in enumerate(routes, 1):
        rows = []
        for j, lr, ud in route:
            i, x, y, h, v = peaks[j][0]
            rows.append([i, x, y, h ^ lr, v ^ ud])
        out[f"q{n:02}"] = sorted(rows)
    return out


if __name__ == "__main__":
    work = Path(sys.argv[1])
    (work / "answer.json").write_text(json.dumps(solve(work)) + "\n")
