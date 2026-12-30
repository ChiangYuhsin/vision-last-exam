"""Blind full-dictionary fit with ordinary periodic least squares, without continuation."""

import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
from recover import H, W, load, slices, strokes  # noqa: E402

raw, x, target = load(root / "environment/assets")
labels = strokes(raw)
frames = np.flatnonzero(labels != "-")
X = x[frames].reshape(len(frames), -1).astype("f") / 256
mean = X.mean(0).reshape(x.shape[1:])
base = np.mean([mean[s] for s in slices], axis=0)
target = target.reshape(H, W) / 32


def objective(w):
    h = w.reshape(147, -1).astype("f")
    err = h.reshape(3, -1).sum(1) - 12
    u = (h @ X).reshape(-1, *x.shape[1:])
    p = np.stack([a[s] for a, s in zip(u, slices)]).reshape(3, 49, H, W).sum(1)
    p -= err[:, None, None] * base
    z = p - p.mean(0)
    magnitude = (1.5 * (z * z).sum(0) + 1.0e-8) ** 0.5
    r = (magnitude - target + 32) % 64 - 32
    g = 1.5 * z * (r / magnitude)
    v = np.zeros_like(u)
    for i, s in enumerate(slices):
        v[i][s] = g[i // 49]
    grad = (v.reshape(147, -1) @ X.T).reshape(3, -1) - (g * base).sum((1, 2))[:, None]
    penalty = 2.0e5
    return 0.5 * (np.sum(r * r) + penalty * (err @ err)), (grad + penalty * err[:, None]).ravel()


w = np.random.default_rng(5).exponential(12 / (49 * len(frames)), 147 * len(frames))
for _ in range(6):
    w = minimize(
        objective,
        w,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * len(w),
        options={"maxiter": 50},
    ).x
guess = []
for lane in w.reshape(3, 49, -1):
    strength = lane.max(0)
    rank = 5 * strength[:-1] + 3 * strength[1:]
    chosen = set()
    taken = set()
    for j in np.argsort(-rank):
        if frames[j + 1] != frames[j] + 1 or j in taken or j + 1 in taken:
            continue
        taken.update((j, j + 1))
        a, b = lane[:, j : j + 2].argmax(0)
        chosen.add((int(frames[j]), a // 7 - 3, a % 7 - 3, b // 7 - 3, b % 7 - 3))
        if len(chosen) == 12:
            break
    guess.append(chosen)
key = json.loads((root / "tests/gt.json").read_text())["taps"]
truth = [{tuple(r[:5]) for r in tap} for tap in key]
print(
    "frame hits",
    len({i for lane in guess for i, *_ in lane} & {i for lane in truth for i, *_ in lane}),
)
print(
    "aligned geometry hits",
    max(sum(len(a & b) for a, b in zip(p, truth)) for p in itertools.permutations(guess)),
)
