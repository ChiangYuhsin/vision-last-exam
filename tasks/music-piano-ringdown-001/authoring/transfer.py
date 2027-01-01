"""Out-of-sample test using a new switch array and new command log."""

import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
import experiment as exp
from loading import loads

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
sys.path.insert(0, str(root / "tests"))
import decode as d  # noqa: E402
from evaluate import grade  # noqa: E402


def run():
    seed = 20261229
    rng = np.random.default_rng(seed)
    H = rng.choice([-1.0, 1.0], (16, 12))
    truth = []
    rigs = []
    for load in loads():
        events = np.stack([rng.permutation(32)[:24] + 1, rng.integers(0, 16, 24)], 1)
        truth.append([sorted(site) for site in events.reshape(12, 2, 2).tolist()])
        rigs.append(
            (
                int(rng.integers(85, 126)),
                np.array(load["mass"]),
                np.array(load["spring"]),
            )
        )
    rate, pcm = wavfile.read(root / "environment/assets/bank.wav")
    assert rate == 8000
    pcm = pcm.reshape(32, 1600)
    shutters = exp.gates(rng)
    tiles = []
    movies = []
    with patch.object(exp, "polarities", return_value=H):
        for sites, rig, load, clock in zip(
            truth, rigs, loads(), exp.schedule(), strict=True
        ):
            u, y = exp.evolve(pcm, dict(sites=sites, speed=rig[0]), load, clock, rng)
            tiles.append(exp.sensor(y, shutters))
            movies.append(np.stack(list(exp.observe(u, rng))))
    observed = [d.calibrate(m)[:3] for m in movies]

    gate = d.recover_shutters(shutters.sum(0))
    order = (gate.reshape(16, -1) @ shutters.reshape(16, -1).T).argmax(1)
    assert np.array_equal(gate, shutters[order])

    def evaluate(cal):
        info = {}
        pred = d.infer(
            (shutters.sum(0), np.stack(tiles)),
            cal,
            pcm.astype(float) / 32768,
            stats=info,
        )
        row = grade(pred, truth)
        return dict(
            points=row["correct_points"],
            runs=row["correct_runs"],
            reward=row["reward"],
            switches=int(
                (abs((np.array(info["masks"]) * H[order]).sum(1)) == 12).sum()
            ),
        )

    n = sum(
        all(np.array_equal(u, v) for u, v in zip(x, y)) for x, y in zip(rigs, observed)
    )
    result = dict(seed=seed, correct_rigs=n, from_quantized_arrays=evaluate(observed))
    if n != 12:
        result.update(given_rigs=evaluate(rigs))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
