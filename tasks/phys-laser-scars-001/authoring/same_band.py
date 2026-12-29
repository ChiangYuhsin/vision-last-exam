"""Compare the measured cross-band peak to the withheld green image pair."""

import sys
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from fits import img

task = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(task / "solution"))
import decode  # noqa: E402
import model  # noqa: E402


def loc(first, last):
    pairs, aligned, _ = model.pair_images(first, last)
    stats = np.stack([model.fit(a, last[k]) for a, k in zip(aligned, pairs)])
    i = int(np.argmax(stats[:, 0]))
    return i, int(pairs[i]), stats[i, 3:5].astype(int) + 40


def check(src):
    frames, _ = decode.read(task / "environment/assets")
    peaks = [loc(*np.split(frame, 2)) for frame in frames]
    cfg = json.loads((task / "authoring/source.json").read_text())
    for s, group in cfg["products"].items():
        before, after = [img(src / path, "GREEN") for path in group["images"]]
        for n, case in enumerate(cfg["cases"]):
            if str(case["s"]) != s:
                continue
            i, j, pix = peaks[n]
            assert case["first"][i] == case["last"][j] == 0
            u, v, x, y, seed = case["slots"][0]
            rng = np.random.default_rng(seed)
            rng.uniform(-0.49, 0.49, 2 * 80 * 80)
            turn = rng.integers(4, size=2)[1]
            grid = np.mgrid[-40:40, -40:40]
            dy, dx = np.rot90(grid, int(turn), axes=(1, 2))[:, pix[0], pix[1]]
            radius = np.hypot(*grid)
            rim = (radius > 19) & (radius < 33)
            post = np.log(after[y - 40 : y + 40, x - 40 : x + 40])

            def delta(q):
                h, w = q
                a = before[v - 40 + h : v + 40 + h, u - 40 + w : u + 40 + w]
                d = np.log(a) - post
                return d - np.median(d[rim])

            shift = min(
                np.ndindex((17, 17)),
                key=lambda q: np.median(abs(delta(np.array(q) - 8)[rim])),
            )
            diff = delta(np.array(shift) - 8)
            change = gaussian_filter(diff, 3)[40 + dy, 40 + dx]
            print(n + 1, s, case["site"], dx, dy, round(100 * (1 - np.exp(-change)), 2))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
