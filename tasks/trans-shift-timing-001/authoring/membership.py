"""Separate interval membership from the event estimator's edge handling."""

import sys
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def increases(w):
    t, f, q, _, ok = d.engine(w / 32768)
    return np.array(
        [e["time"] for e in d.shifts(t, f, q, ok) if e["direction"] == "up"]
    )


def main():
    _, raw = d.load(ROOT / "environment/assets")
    delays, waves = d.unpack(raw)
    truth = json.loads((ROOT / "tests/gt.json").read_text())
    # This diagnostic grants the exact source and tests a grid of origins.
    exact = joint = total = 0
    for j, row in enumerate(truth, 1):
        i = row["audio"] - 1
        h = delays[i].tolist().index(row["delays"])
        w = waves[i, h]
        times = increases(w)
        first = row["start"]
        expected = row["upshifts"]
        print(
            j,
            "full-block increases relative to start (ms)",
            np.round((times - first) * 1000, 2),
        )
        for step in (-80, -40, 0, 40, 80):
            k = round(48000 * np.clip(first + step / 1000, 0, 2.002))
            inside = times[(times >= k / 48000) & (times < (k + 176176) / 48000)]
            cropped = k / 48000 + increases(w[k : k + 176176])

            def matches(t):
                return len(t) == len(expected) and np.all(abs(t - expected) <= 0.15)

            exact += int(matches(inside))
            joint += int(matches(cropped))
            total += 1
    print(total, "cases, full recording then filter", exact, "crop first", joint)


if __name__ == "__main__":
    main()
