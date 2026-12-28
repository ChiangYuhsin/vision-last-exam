"""Derive the disjoint calibration stack and held-out detector windows."""

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

source = Path(sys.argv[1])
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "bcae2566da13c72e332d7654219d54f7c374a32f73973121dfe02ccdd88b4356"
)
with h5py.File(source) as scan:
    raw = scan["entry1/tomo_entry/data/data"][:, 24:72, :].astype(float)
    angles = scan["entry1/tomo_entry/data/rotation_angle"][:]
assert np.max(abs(angles - (2 * np.arange(91) - 88.2))) < 0.001
root = Path(sys.argv[2])
assets = root / "environment/assets"
assets.mkdir(parents=True, exist_ok=True)
(root / "tests").mkdir(exist_ok=True)
# Log transmission, with one incident-field level for the whole scan.
data = np.log(0.72 / np.maximum(0.1, raw))
Y, X = np.indices((128, 128)) - 63.5
volume = np.zeros((48, 128, 128))
freq = np.fft.rfftfreq(320)
ramp = freq * np.cos(np.pi * freq) ** 2
transport = np.random.default_rng(271828)
order = transport.permutation(48)
phases = 12 * transport.integers(0, 30, size=48)
senses = transport.choice([-1, 1], size=48)
for i in range(0, 90, 2):
    lines = np.fft.irfft(np.fft.rfft(data[i], n=320) * ramp, n=320)
    for row in range(48):
        theta = np.deg2rad(phases[row] + senses[row] * 2 * i)
        u = 86 + X * np.cos(theta) + Y * np.sin(theta)
        lo = np.floor(u).astype(int).clip(0, 158)
        volume[row] += lines[row, lo] + (u - lo) * (lines[row, lo + 1] - lines[row, lo])
volume[:, X**2 + Y**2 > 60**2] = 0
# Keep signed contrast. Put all slices on the same grey scale.
for z, plane in enumerate(volume[order]):
    image = np.clip(np.rint(128 + 400 * plane), 0, 255).astype("uint8")
    Image.fromarray(image).save(assets / f"z{z:02}.png", compress_level=0)

# Independent registration radiographs on the original detector grid.
for i in (5, 45, 81):
    frame = data[i, :48]
    image = np.rint(255 * (frame - frame.min()) / np.ptp(frame)).astype("uint8")
    Image.fromarray(image).save(assets / f"cal{i:02}.png", compress_level=0)


# Frozen acquisition coordinates after screening disjoint odd views.
windows = [
    (9, 53, 11),
    (11, 57, 12),
    (13, 50, 11),
    (15, 72, 10),
    (17, 49, 9),
    (19, 68, 12),
    (21, 60, 11),
    (23, 51, 6),
    (25, 64, 8),
    (27, 71, 9),
    (29, 62, 10),
    (35, 67, 5),
    (37, 70, 5),
    (43, 49, 10),
    (49, 50, 11),
    (57, 76, 7),
    (63, 71, 11),
    (67, 53, 9),
    (75, 73, 11),
    (77, 77, 6),
    (79, 74, 10),
    (83, 58, 11),
    (85, 52, 11),
    (87, 70, 10),
]

# Four independently shuffled passes, each containing eight three-way sums.
# No output pair repeats a full triple. Normalization is applied after integration.
rng = np.random.default_rng(131725)
routes = np.stack([rng.permutation(24).reshape(8, 3) for _ in range(4)]).reshape(32, 3)
routes = rng.permutation(routes, axis=0)
assert len({tuple(sorted(r)) for r in routes}) == 32
assert len({w[0] for w in windows}) == 24
assert all(i % 2 and i not in (5, 45, 81) for i, x, y in windows)
flips = np.empty((32, 3, 2), dtype=int)
for idx in range(24):
    flips[routes == idx] = rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]])
gains = rng.uniform(0.62, 1.38, size=(32, 3))
response = rng.uniform(-0.16, 0.16, (32, 5))
u = np.linspace(-1, 1, 48)
w = np.linspace(-1, 1, 26)[:, None]
shifts = rng.integers(4, size=(32, 3))
routing = np.random.default_rng(2671)
starts = 4 * routing.integers(12, size=(8, 26))
starts[:, 0] = 0
profile = routing.permutation(np.repeat(np.arange(8), 4))
ports = np.r_[0, 1, routing.permutation(np.arange(2, 48))]
labels = {}
for n, row in enumerate(routes):
    packet = np.zeros((26, 48))
    items = []
    for j, idx in enumerate(row):
        i, x, y = windows[idx]
        h, v = map(int, flips[n, j])
        block = raw[i, y : y + 26, x : x + 48]
        packet += (
            gains[n, j]
            / block.std()
            * np.roll(block[:: 1 - 2 * v, :: 1 - 2 * h], 12 * shifts[n, j], axis=1)
        )
        items.append([i, x, y, h, v])
    # Apply a spatially varying sensitivity to the measured sum before export.
    a, b, c, d, e = response[n]
    packet -= packet.mean()
    packet *= 1 + a * u + b * w + c * u**2 + d * w**2 + e * u * w
    name = f"q{n + 1:02}"
    labels[name] = sorted(items)
    grey = np.rint(32768 + 3200 * (packet - packet.mean()) / packet.std())
    assert grey.min() > 0 and grey.max() < 65535
    grey = np.stack([np.roll(row, r) for row, r in zip(grey, starts[profile[n]])])[
        :, ports
    ]
    Image.fromarray(grey.astype("uint16")).save(
        assets / (name + ".png"), compress_level=0
    )
(root / "tests/gt.json").write_text(json.dumps(labels, indent=2) + "\n")
