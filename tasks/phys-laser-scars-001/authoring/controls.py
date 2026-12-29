"""Rebuild controls using survey geometry and held-out green rim registration."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import fftconvolve
from fits import img
from pointing import marks

HERE = Path(__file__).resolve().parent
AXIS = np.array([1059, 1054])
GRID = np.arange(-7, 8) * 96
yy, xx = np.mgrid[-40:40, -40:40]
RIM = (xx**2 + yy**2 >= 25**2) & (xx**2 + yy**2 < 39**2)


def square(z, point, r):
    x, y = point
    return z[y - r : y + r, x - r : x + r]


def register(pre, post, nominal):
    # Search +/-20 px. Only the post-exposure annulus contributes.
    sample = square(pre, nominal, 60)
    if sample.shape != (120, 120) or sample.min() <= 0 or post.min() <= 0:
        return None

    def conv(x, y):
        return fftconvolve(x, y[::-1, ::-1], mode="valid")

    template = (post - post[RIM].mean()) * RIM
    denom = conv(sample**2, RIM) - conv(sample, RIM) ** 2 / RIM.sum()
    score = conv(sample, template) / np.sqrt(
        np.maximum(denom * (template**2).sum(), 1e-12)
    )
    j, i = np.unravel_index(score.argmax(), score.shape)
    if score[j, i] < 0.75 or max(abs(i - 20), abs(j - 20)) == 20:
        return None
    return nominal + np.array([i - 20, j - 20])


def clear(p, points):
    return np.linalg.norm(np.maximum(abs(points - p) - 40, 0), axis=1).min() >= 50


def sample(src, recipe):
    counts = {}
    for s, p in recipe["products"].items():
        exposures = [c for c in recipe["cases"] if str(c["s"]) == s]
        occupied = [np.array(c["target"][:4]).reshape(2, 2) for c in exposures]
        pre, post = [img(src / name, "GREEN") for name in p["images"]]
        raw = np.array(marks[s])
        before = raw - raw[0] + AXIS
        after = raw - raw[-1] + AXIS
        rng = np.random.default_rng([455, int(s)])
        grid = np.stack(np.meshgrid(GRID, GRID), -1).reshape(-1, 2) + 1024
        accepted = []
        counts[s] = dict(footprint=0, field=0, registration=0, overlap=0, accepted=0)
        for point in rng.permutation(grid):
            nominal = point + raw[-1] - raw[0]
            if max(np.linalg.norm(point - 1024), np.linalg.norm(nominal - 1024)) > 760:
                counts[s]["field"] += 1
                continue
            if not clear(point, after):
                counts[s]["footprint"] += 1
                continue
            origin = register(pre, square(post, point, 40), nominal)
            if origin is None:
                counts[s]["registration"] += 1
                continue
            origin = origin + rng.integers(-5, 6, 2)
            if not clear(origin, before):
                counts[s]["footprint"] += 1
                continue
            pair = np.array([origin, point])
            if (abs(np.array(occupied) - pair).max(axis=2) < 80).any():
                counts[s]["overlap"] += 1
                continue
            occupied.append(pair)
            accepted.append([*map(int, pair.ravel()), int(rng.integers(2**48))])
            counts[s]["accepted"] += 1
            if len(accepted) == 11 * len(exposures):
                break
        assert len(accepted) == 11 * len(exposures), counts
        for i, c in enumerate(exposures):
            c["slots"] = [c.pop("target"), *accepted[i * 11 : (i + 1) * 11]]
            c["first"] = rng.permutation(12).tolist()
            c["last"] = rng.permutation(12).tolist()
    return recipe, counts


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:])
    recipe = json.loads((HERE / "survey.json").read_text())
    for n, d in recipe["sha256"].items():
        if hashlib.sha256((src / n).read_bytes()).hexdigest() != d:
            raise ValueError(n)
    recipe, counts = sample(src, recipe)
    out.write_text(json.dumps(recipe, indent=1) + "\n")
    print(json.dumps(counts, indent=2))
