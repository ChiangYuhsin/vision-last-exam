"""Infer both registration and exposure membership from the public observations."""

import json
import os
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from scipy.optimize import minimize


S = 7
H, W = 256, 176
slices = [
    (slice(y, y + H), slice(8 + x, 8 + x + W)) for i in range(3) for y in range(S) for x in range(S)
]


def project(x):
    return np.stack([x[j] for j in slices])


def load(root):
    with av.open(str(root / "line.mp4")) as f:
        raw = np.stack(
            [
                np.frombuffer(fr.planes[0], np.uint8).reshape(fr.height, -1)[:, : fr.width].copy()
                for fr in f.decode(video=0)
            ]
        )
    obs = np.asarray(Image.open(root / "meter.png"), dtype=np.int64).ravel()
    # Keep the integer numerator, with just enough halo for the footprint.
    x = raw[:, 7:273, 69:271].astype(np.int32)
    for axis in (1, 2):
        x = convolve1d(x, [1, 4, 6, 4, 1], axis=axis)
    return raw, x[:, 2:-2, 2:-2].copy(), obs


def strokes(raw):
    # The lower skirt travels into the background panel. Two modes give
    # the engaged intervals. A neck replaces the panel on loaded strokes.
    def split(v):
        p, q = v.min(), v.max()
        for _ in range(10):
            mask = v < (p + q) / 2
            p, q = v[mask].mean(), v[~mask].mean()
        return mask

    down = split(raw[:, 92:115, 137:202].mean((1, 2)))
    runs = np.flatnonzero(np.diff(np.r_[False, down, False])).reshape(-1, 2)
    runs = [(a, b) for a, b in runs if b - a >= 10]
    neck = np.array([np.median(raw[a:b, 131:158, 160:184].mean((1, 2))) for a, b in runs])
    empty = split(neck)
    labels = np.full(len(raw), "-")
    bottles = iter("ABCD")
    for (a, b), blank in zip(runs, empty):
        labels[a:b] = "X" if blank else next(bottles)
    print("Stroke neck readings", neck.round(2))
    return labels


def invert(x, obs, active, warm=150):
    # Expose the separability of all 147 image crops from the temporal sums.
    X = x[active].astype(np.float32) / 256
    N = len(X)
    Y = obs.reshape(H, W) / 32
    D = X.reshape(N, -1)

    A = project(X.mean(0)).reshape(3, -1, H, W).mean(1)
    # Estimate scene variation over motion AND registration. Start on
    # low-variance patches where fewer count rollovers are plausible.
    sd = np.hypot(project(X.std(0)).mean(0), project(X.mean(0)).std(0))
    scale = 10 / np.maximum(sd, 5.0) ** 2

    def residual(m):
        difference = m - Y
        wraps = np.maximum(np.rint(difference / 64), 0)
        return (difference - 64 * wraps) * scale

    def full_objective(h):
        w = h.reshape(-1, N).astype("f")
        a = w @ D
        u = (
            np.array([p[s] for p, s in zip(a.reshape(-1, *X.shape[1:]), slices)])
            .reshape(3, -1, H, W)
            .sum(1)
        )
        err = w.reshape(3, -1).sum(1) - 12
        u -= A * err[:, None, None]
        z = u - u.mean(0)
        mag = (1.5 * (z * z).sum(0) + 1e-8) ** 0.5
        r = residual(mag)
        g = (1.5 * z * (r * scale / mag)).astype("f")
        p = np.zeros_like(a).reshape(-1, *X.shape[1:])
        for j, s in enumerate(slices):
            p[j][s] = g[j // (S * S)]
        grad = (p.reshape(len(slices), -1) @ D.T).reshape(3, -1) - (A * g).sum((1, 2))[:, None]
        return 0.5 * (np.sum(r * r) + 2000 * err @ err), (
            grad + 2000 * err[:, None]
        ).ravel().astype(float)

    def rows(ix):
        u, d = np.divmod(ix, N)
        a = np.stack([X[i][slices[j]] - A[j // (S * S)] for j, i in zip(u, d)])
        return (a.reshape(len(ix), -1).astype("f"), u // (S * S))

    # Refit a small working set, reopening it to steep descent directions.
    def solve(w):
        nonlocal scale
        for it in range(32):
            if it == 16:
                scale = 1 / np.maximum(sd, 6.0)
            _, g = full_objective(w)
            ids = np.unique(np.r_[np.where(w > 0.002)[0], np.argsort(g)[:130]])
            Z, group = rows(ids)
            idx = np.searchsorted(group, [0, 1, 2, 3])
            pieces = [Z[a:b] for a, b in zip(idx, idx[1:])]

            def loss(u):
                us = [u[a:b].astype("f") for a, b in zip(idx, idx[1:])]
                e = np.array([a.sum() - 12 for a in us])
                v = np.stack([a @ b for a, b in zip(us, pieces)]).reshape(3, H, W) + 12 * A
                z = v - v.mean(0)
                m = (1.5 * (z * z).sum(0) + 1e-8) ** 0.5
                r = residual(m)
                g = (z * (1.5 * r * scale / m)).astype("f")
                grad = np.concatenate([b @ a.ravel() + 2000 * c for a, b, c in zip(g, pieces, e)])
                return 0.5 * (np.sum(r * r) + 2000 * e @ e), grad.astype(float)

            f = minimize(
                loss,
                w[ids],
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, 1.0)] * len(ids),
                options={"maxiter": 100, "maxcor": 16},
            )
            w *= 0
            w[ids] = f.x

            # Decode a non-overlapping doublet by its support on consecutive
            # frames. Recover the two positions independently at each time.
            lanes = w.reshape(3, S * S, N)
            decoded = []
            planes = []
            for lane in lanes:
                positions = lane.argmax(0)
                strength = lane.max(0)
                pairs = np.flatnonzero(np.diff(active) == 1)
                quality = 5 * strength[pairs] + 3 * strength[pairs + 1]
                row = []
                used = set()
                total = np.zeros((H, W), np.int64)
                for j in pairs[np.argsort(-quality)]:
                    if j in used or j + 1 in used:
                        continue
                    used.update((j, j + 1))
                    i = int(active[j])
                    k, second = map(int, positions[j : j + 2])
                    row.append((i, k // S - 3, k % S - 3, second // S - 3, second % S - 3))
                    total += 5 * x[i][slices[k]] + 3 * x[i + 1][slices[second]]
                    if len(row) == 12:
                        break
                decoded.append(sorted(row))
                planes.append(total)
            a, b, c = planes
            p = a * a + b * b + c * c - a * b - a * c - b * c
            adc = np.floor(np.sqrt(p) / 64 + 0.5).astype(np.int64)
            ok = (np.maximum(64 * adc - 32, 0) ** 2 <= p) & (p < (64 * adc + 32) ** 2)
            ok &= adc % 2048 == obs.reshape(H, W)
            print("Meter pixels reproduced", ok.sum(), "of", ok.size)
            if ok.all() and len({i for row in decoded for i, *_ in row}) == 36:
                return decoded
        raise ValueError("No exact discrete reconstruction")

    h = np.random.default_rng(5).exponential(12 / (S * S * N), 3 * S * S * N)
    for _ in range(warm // 50):
        fit = minimize(
            full_objective,
            h,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * len(h),
            options={"maxiter": 50},
        )
        h = fit.x
    return solve(h)


def main(root):
    raw, x, y = load(root)
    state = strokes(raw)
    p = invert(x, y, np.flatnonzero(state != "-"))
    rows = [[[i, *shifts, str(state[i])] for i, *shifts in row] for row in p]
    (root / "answer.json").write_text(json.dumps(dict(taps=rows)) + "\n")


if __name__ == "__main__":
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    main(Path(sys.argv[1]))
