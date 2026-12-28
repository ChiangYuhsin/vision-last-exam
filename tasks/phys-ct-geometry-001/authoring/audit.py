"""Check final pixels with independent projection schemes and controlled perturbations."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
from decode import calibrate, assemble, load, match, project, separate, unwire  # noqa: E402

folder = root / "environment/assets"
volume = np.stack([load(folder / f"z{z:02}.png") - 128 for z in range(48)])
truth = json.loads((root / "tests/gt.json").read_text())
geometry = calibrate(volume.reshape(48, -1), folder)
# Check the unscored export convention only after pixel-based fitting.
rng = np.random.default_rng(271828)
expected = (
    np.argsort(rng.permutation(48)),
    12 * rng.integers(0, 30, size=48),
    rng.choice([-1, 1], size=48),
)
assert all(np.array_equal(a, b) for a, b in zip(geometry, expected))
print("All 48 section assignments, directions and senses recovered")


def integrate(angle, layer):
    a = np.deg2rad(angle)
    u = np.arange(45, 125)[:, None] - 86
    t = np.arange(-63.75, 64, 0.5)
    x = 63.5 + u * np.cos(a) - t * np.sin(a)
    y = 63.5 + u * np.sin(a) + t * np.cos(a)
    return map_coordinates(layer, [y, x], order=1).mean(1)


images = np.stack([load(folder / f"q{i:02}.png") for i in range(1, 33)])
# Re-apply the export wiring to the recovered arrays for an independent
# bitwise test. Only the audit sees export seeds.
restored = unwire(images)
routing = np.random.default_rng(2671)
delays = 4 * routing.integers(12, size=(8, 26))
delays[:, 0] = 0
patterns = routing.permutation(np.repeat(np.arange(8), 4))
ports = np.r_[0, 1, routing.permutation(np.arange(2, 48))]
index = (ports - delays[patterns, :, None]) % 48
assert np.array_equal(np.take_along_axis(restored, index, axis=2), images)
print("32 readouts restored pixel for pixel")
order, phase, sense = geometry
views = project(volume.reshape(48, -1), *geometry)


def check(name, inputs, library, blur=0.8):
    d = {}
    patches, routes = separate(inputs, d)
    peaks = [match(library, q, blur) for q in patches]
    result = assemble(routes, peaks)
    records = sum(
        len(set(map(tuple, result[k])) & set(map(tuple, truth[k]))) for k in truth
    )
    print(
        name,
        "records",
        records,
        "minimum correlation",
        min(p[1] for p in peaks),
        "minimum margin",
        min(p[2] for p in peaks),
        flush=True,
    )
    print(json.dumps(d), flush=True)
    assert result == truth and min(p[2] for p in peaks) > 0
    assert d["true_max"] < d["other_min"]
    assert d["phase_max"] < d["runner_min"]


check("deposition", images, views)
check("without smoothing", images, views, 0)
check("phase -0.2", images, project(volume.reshape(48, -1), order, phase - 0.2, sense))
check("phase +0.2", images, project(volume.reshape(48, -1), order, phase + 0.2, sense))
rays = np.array(
    [
        [integrate(a + d * 2 * i, volume[j]) for j, a, d in zip(order, phase, sense)]
        for i in range(1, 90, 2)
    ]
)
check("ray integration", images, rays)
check("14-bit requantization", np.rint(images / 4) * 4, views)
for seed in range(3):
    noise = np.random.default_rng(seed).uniform(-0.5, 0.5, images.shape)
    check(f"sub-LSB noise {seed}", images + noise, views)
