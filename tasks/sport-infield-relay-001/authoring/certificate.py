"""Alternative renderer and local identifiability checks on the released instance."""

from itertools import combinations, product
from pathlib import Path
import sys
import json
import tempfile
import numpy as np
from PIL import Image
import build

root = Path(__file__).resolve().parents[1]
assets = root / "environment/assets"
with tempfile.TemporaryDirectory() as tmp:
    tracks, gates, key = build.generate(Path(sys.argv[1]), Path(tmp))
assert key == json.loads((root / "tests/gt.json").read_text())
point = np.asarray(Image.open(assets / "point.png"), float)
columns = np.array(
    [
        point[96 + y : 192 + y : 6, 96 - x : 192 - x : 6].ravel()
        for x, y in product(range(-90, 91), repeat=2)
    ]
)
given = np.array([np.array(Image.open(assets / f"{t:02}.png"), float) for t in range(35)])
given = given.reshape(35, 2, 2, 16, 4, 16).transpose(1, 0, 2, 4, 3, 5).reshape(2, 35, 8, 256)
poses = np.broadcast_to(tracks[:, None], (16, 8, 35, 10, 2)).copy()
for j in range(8):
    poses[:, j, 3:34] = np.rint(tracks[:, 3:34] + np.diff(tracks[:, 3:], axis=1) * j / 8)
ix = (poses[..., 0] + 90) * 181 + poses[..., 1] + 90
images = columns[ix].sum(axis=3)
raw = np.einsum("cjtp,jc->tjp", images, gates)


def adc(r):
    f = np.log(r)
    d = np.stack([np.abs(f - f[(np.arange(35) + s) % 35]) for s in (9, 14)])
    return np.rint(4095 * d / d.max((0, 1)))


assert np.array_equal(adc(raw), given)
changed = []
switches = []
for a, b in combinations(range(16), 2):
    delta = (images[a] - images[b]) * (gates[:, b] - gates[:, a])[:, None, None]
    effects = np.count_nonzero(adc(raw + delta.transpose(1, 0, 2)) != given, axis=(0, 1, 3))
    changed.append(effects.sum())
    for j, k in product(
        np.flatnonzero(gates[:, a] > gates[:, b]), np.flatnonzero(gates[:, a] < gates[:, b])
    ):
        modified = gates.copy()
        modified[[j, k], a] = gates[[k, j], a]
        modified[[j, k], b] = gates[[k, j], b]
        if len(set(map(tuple, modified.T))) == 16:
            switches.append(effects[j] + effects[k])
print("Balanced two-slot switches", len(switches), "minimum changed readings", min(switches))
assert min(switches) > 0
print("Shutter swaps", len(changed), "minimum changed readings", min(changed))
assert min(changed) > 0

# Any window of up to nine changed ticks containing t lies within t +/- 8.
# Its four neighbors at delays 9 and 14 stay fixed. Edges wholly outside
# that larger region remain unchanged and give a conservative interval
# for the gain. Intersect the four incident constraints in log intensity.
f = np.log(raw)
d = np.stack([abs(f - np.roll(f, -s, axis=0)) for s in (9, 14)])
maxnorm = 0.0
for t in range(35):
    inside = {(t + j) % 35 for j in range(-8, 9)}
    valid = np.array(
        [[i not in inside and (i + s) % 35 not in inside for i in range(35)] for s in (9, 14)]
    )
    ref = d[valid].max(axis=0)
    code = given[valid].max(axis=0)
    assert code.min() > 1
    scale_lo, scale_hi = ref / (code + 0.5), ref / (code - 0.5)
    neighbor = f[[(t + s) % 35 for s in (9, 14, -9, -14)]]
    codes = np.stack([given[0, t], given[1, t], given[0, t - 9], given[1, t - 14]])
    lo = np.maximum(codes - 0.5, 0) * scale_lo
    hi = (codes + 0.5) * scale_hi
    bound = np.zeros_like(raw[t])
    covered = np.zeros_like(bound, dtype=bool)
    for signs in product([True, False], repeat=4):
        s = np.array(signs)[:, None, None]
        left = (neighbor + np.where(s, lo, -hi)).max(0) - 1e-10
        right = (neighbor + np.where(s, hi, -lo)).min(0) + 1e-10
        covered |= (left <= f[t]) & (f[t] <= right)
        dist = np.maximum(abs(np.exp(left) - raw[t]), abs(np.exp(right) - raw[t]))
        bound = np.maximum(bound, np.where(left <= right, dist, 0))
    assert covered.all()
    maxnorm = max(maxnorm, np.linalg.norm(bound, axis=1).max())

used = np.unique(ix[gates.T == 1])
norm = np.sum(columns**2, axis=1)
mindist = np.inf
for start in range(0, len(used), 64):
    idx = used[start : start + 64]
    dist2 = norm[idx, None] + norm - 2 * (columns[idx] @ columns.T)
    dist2[np.arange(len(idx)), idx] = np.inf
    mindist = min(mindist, np.sqrt(dist2.min()))
print(
    "Used sites",
    len(used),
    "maximum undetectable norm",
    maxnorm,
    "minimum distinct shift norm",
    mindist,
)
assert mindist > maxnorm
print("Single-beacon replacements excluded", 35 * 8 * 60 * (len(columns) - 1))
