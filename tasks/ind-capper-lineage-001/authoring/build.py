"""Rebuild observations and log from the original unmasked color recording."""

import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d

src, out = map(Path, sys.argv[1:])
assert (
    hashlib.sha256(src.read_bytes()).hexdigest()
    == "eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088"
)
assets = out / "environment/assets"
assets.mkdir(exist_ok=True, parents=True)
(out / "tests").mkdir(exist_ok=True, parents=True)
frames = []
red = []
with av.open(str(src)) as f:
    for i, fr in enumerate(itertools.islice(f.decode(video=0), 512)):
        raw = np.frombuffer(fr.planes[0], np.uint8).reshape(1080, -1)
        frames.append(
            np.rint(raw[:864, 400:1600].reshape(288, 3, 400, 3).mean((1, 3))).astype("uint8")
        )
        # Source-only witness. Count saturated cap pixels on exit just left of the spindle.
        rgb = fr.to_ndarray(format="rgb24")[262:395, 655:795].astype(int)
        red.append(int(np.sum(rgb[:, :, 0] - rgb[:, :, 1:].max(2) > 65)))
x = np.stack(frames)
cmd = "ffmpeg -nostdin -v error -f rawvideo -pixel_format gray -video_size 400x288 -framerate 25 -i - -an -map_metadata -1 -fflags +bitexact -flags:v +bitexact -c:v libx264 -qp 0 -preset medium -x264-params threads=1 -bsf:v filter_units=remove_types=6 -y".split()
subprocess.run(cmd + [str(assets / "line.mp4")], input=x.tobytes(), check=True)
# Source fixture windows are half-open. Keep three extra frames away from either end.
strokes = [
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
lab = {}
n = 0
for a, b in strokes:
    peak = max(red[b : min(b + 25, len(x))])
    print(a, b, peak)
    label = "X"
    if peak > 500:
        label = "ABCD"[n]
        n += 1
    for i in range(a + 3, b - 3):
        lab[i] = label
assert n == 4
rng = np.random.default_rng(61496704)
picks = rng.choice(sorted(lab), 36, replace=False).reshape(3, 12)
planes = []
taps = []
second = np.random.default_rng(31709)
for ids in picks:
    assert np.all(np.diff(sorted(ids)) >= 2)
    origin = 82
    rows = []
    plane = np.zeros((256, 176), np.int64)
    for i in sorted(ids):
        y, h = map(int, rng.integers(-3, 4, 2))
        dy, dx = map(int, second.integers(-3, 4, 2))
        for f, a, b, weight in [(i, y, h, 5), (i + 1, dy, dx, 3)]:
            s = x[f].astype(np.int64)
            for axis in (0, 1):
                s = convolve1d(s, [1, 4, 6, 4, 1], axis=axis)
            plane += weight * s[12 + a : 268 + a, origin + b : origin + b + 176]
        rows.append([int(i), y, h, dy, dx, lab[i]])
    planes.append(plane)
    taps.append(rows)
a, b, c = planes
power = a * a + b * b + c * c - a * b - b * c - c * a
adc = np.floor(np.sqrt(power) / 64 + 0.5).astype(np.int64)
assert (
    adc.max() < 65536
    and np.all(power < (64 * adc + 32) ** 2)
    and np.all(power >= np.maximum(0, 64 * adc - 32) ** 2)
)
Image.fromarray((adc % 2048).astype("uint16")).save(assets / "meter.png")
(out / "tests/gt.json").write_text(json.dumps(dict(taps=taps), indent=2) + "\n")
print(taps, adc.max())
