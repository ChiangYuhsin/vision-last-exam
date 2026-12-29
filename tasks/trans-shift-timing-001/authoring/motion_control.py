"""Compare motion between landmarks with residual badge motion in the crop."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def main():
    video, raw = d.load(ROOT / "environment/assets")
    delays, components = d.unpack(raw)
    flow = np.stack([d.shift(clip) for clip in video])
    delta = flow[:, :, 0] - np.median(flow[:, :, 1:], axis=2)
    print("median relative displacement per step (pixels)")
    print(np.median(np.linalg.norm(delta, axis=2), axis=1).round(4))
    motion = np.stack([d.motion(row) for row in flow])
    grid = np.arange(121) / d.fps + 0.020
    tracks = [
        [d.phase_track(w) for w in group] for group in components.transpose(1, 0, 2)
    ]
    key = json.loads((ROOT / "tests/gt.json").read_text())
    # Duplicate a single x,y trace in each of the three slots to keep the same weights.
    for name, xy in [("badge", motion[:, :, 2:4]), ("relative", motion[:, :, :2])]:
        y = np.tile(xy, (1, 1, 3))
        p = np.stack(
            [d.profile(y, group, grid, (32, 48, 64, 96)) for group in tracks], axis=3
        )
        ids, src, lag, _, _ = d.match(p.mean(0))
        pairs = ids == [row["audio"] - 1 for row in key]
        sources = pairs & np.all(
            delays[ids, src] == [row["delays"] for row in key], axis=1
        )
        starts = abs(lag / d.fps - [row["start"] for row in key]) <= 0.08
        print(
            name,
            "pairs",
            pairs.sum(),
            "with delay",
            sources.sum(),
            "misses including start",
            np.flatnonzero(~(sources & starts)) + 1,
        )


if __name__ == "__main__":
    main()
