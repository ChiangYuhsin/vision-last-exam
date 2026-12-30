"""Independent forward model and adversarial edits on the shipped media."""

import itertools
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
assets = root / "environment/assets"
with av.open(str(assets / "line.mp4")) as f:
    assert len(f.streams) == 1
    video = np.stack([a.to_ndarray(format="gray") for a in f.decode(video=0)])
with Image.open(assets / "meter.png") as m:
    assert not m.info
    meter = np.array(m, dtype=np.int64)
gt = json.loads((root / "tests/gt.json").read_text())["taps"]
ids = np.array(
    [
        [
            i * 2401 + ((dy + 3) * 7 + dx + 3) * 49 + (ey + 3) * 7 + ex + 3
            for i, dy, dx, ey, ex, _ in lane
        ]
        for lane in gt
    ]
)
assert np.unique(ids // 2401).size == 36


def readout(s):
    a, b, c = s
    power = ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) // 2
    adc = np.floor(np.sqrt(power) / 64 + 0.5).astype(np.int64)
    assert np.all(power < (64 * adc + 32) ** 2) and np.all(
        power >= np.maximum(0, 64 * adc - 32) ** 2
    )
    return adc


def samples(y, x):
    v = np.zeros((len(video), 7, 7, len(y)), np.int64)
    yy, xx = np.ogrid[-3:4, -3:4]
    for a, b in itertools.product(range(5), repeat=2):
        v += (
            math.comb(4, a)
            * math.comb(4, b)
            * video[:, 10 + a + yy[..., None] + y, 80 + b + xx[..., None] + x].astype(np.int64)
        )
    return v.reshape(-1, len(y))


yy, xx = np.indices(meter.shape).reshape(2, -1)


def pixel(k):
    frame, dy, dx = k // 49, k % 49 // 7 - 3, k % 7 - 3
    return sum(
        math.comb(4, a)
        * math.comb(4, b)
        * video[frame, 10 + dy + a + yy, 80 + dx + b + xx].astype(np.int64)
        for a, b in itertools.product(range(5), repeat=2)
    )


def pair(k, pick):
    return 5 * pick(k // 49) + 3 * pick((k // 2401 + 1) * 49 + k % 49)


def replay(k):
    return pair(k, pixel)


A = np.stack([sum(map(replay, lane)) for lane in ids])
raw = readout(A)
assert np.array_equal(raw % 2048, meter.ravel())
print("Full replay, counter turns", np.bincount(raw // 2048))
ix = np.random.default_rng(32).choice(meter.size, 96, replace=False)
atoms = samples(yy[ix], xx[ix])


def probe(k):
    return pair(k, lambda i: atoms[i])


assert np.array_equal(probe(ids).sum(1), A[:, ix])
Y = meter.ravel()[ix]
q = A[:, ix]
# Intentionally include replacements violating stroke, overlap or
# distinct-frame constraints. Excluding this superset is stronger.
tested = 0
for tap, lane in enumerate(ids):
    for k in lane:
        base = q[tap] - probe(k)
        candidates = np.arange(511 * 2401)
        for j in range(len(ix)):
            s = list(q[:, j])
            s[tap] = base[j] + pair(candidates, lambda i: atoms[i, j])
            candidates = candidates[readout(s) % 2048 == Y[j]]
            if len(candidates) == 1:
                break
        assert candidates.tolist() == [k]
        tested += 511 * 2401 - 1
print("All alternative single records rejected", tested)
swaps = []
for a, b in itertools.combinations(range(3), 2):
    for i in ids[a]:
        for j in ids[b]:
            v = q.copy()
            v[a] += probe(j) - probe(i)
            v[b] += probe(i) - probe(j)
            swaps.append((readout(v) % 2048 != Y).sum())
assert min(swaps) > 0
print("Across-tap swaps", len(swaps), "min mismatches", min(swaps))
print("Grayscale check, median neck intensity per 7-frame neighborhood")
for row in gt:
    print(
        [
            round(float(np.median(video[i - 3 : i + 4, 131:158, 160:184].mean((1, 2)))), 1)
            for i, *_ in row
        ]
    )

# Consistency between the source color evidence and both flashes.
intervals = [
    (38, 67),
    (94, 121),
    (150, 179),
    (204, 234),
    (259, 288),
    (315, 344),
    (371, 399),
    (426, 453),
    (482, 510),
]
state = np.full(len(video), "-")
for (lo, hi), label in zip(intervals, "XXABCDXXX"):
    state[lo:hi] = label
levels = {True: [], False: []}
covered = []
for lane in gt:
    times = []
    for i, *_, label in lane:
        assert state[i] == state[i + 1] == label
        times.extend((i, i + 1))
        levels[label == "X"].append(np.median(video[i - 3 : i + 4, 131:158, 160:184].mean((1, 2))))
    assert len(times) == len(set(times)) == 24
    covered.extend(times)
print(
    "Different frames",
    len(set(covered)),
    "highest empty",
    max(levels[True]),
    "lowest loaded",
    min(levels[False]),
)
assert max(levels[True]) < min(levels[False])
