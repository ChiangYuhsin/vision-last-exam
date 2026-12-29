"""Check the role of the visible catalog under a global relabeling."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def main():
    g, y, w = d.load(ROOT / "environment/assets")
    # k is the old station at each new location. Juggle the thumbnails
    # while keeping every sample of the AVI and WAV unchanged.
    k = np.random.default_rng(8462).permutation(10)
    assert np.all(k != np.arange(10))
    lab, diag, _, _ = d.recover(g[k], y, w)
    truth = json.loads((ROOT / "tests/gt.json").read_text())
    base = np.array([truth[f"run{i}"] for i in (1, 2, 3)]) - 1
    expected = np.argsort(k)[base[:, k]]
    assert np.array_equal(lab, expected + 1)
    print(
        json.dumps(
            dict(
                new_to_old=(1 + k).tolist(),
                identities_changed=int(np.sum(expected != base)),
                correct=int(np.sum(lab == expected + 1)),
                minimum_margin=diag["minimum_margin"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
