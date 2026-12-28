"""Independent three-step nonnegative orthogonal matching pursuit baseline."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
from decode import calibrate, correct, load, project, unwire  # noqa: E402


def recover(views, images):
    # Batch independent queries. Apply inverse permutations to each residual
    # so all four shifts and both reflections use one unshifted dictionary.
    query = gaussian_filter(-images, (0, 0, 0.8), mode="wrap")
    target = query - query.mean(axis=1, keepdims=True)
    residual = target.copy()
    n = len(images)
    atoms, records = [[] for _ in images], [[] for _ in images]
    allowed = [j for j in range(45) if j not in (2, 22, 40)]
    blocked = np.zeros((n, 45), dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(views, (26, 48), axis=(1, 2))
    for _ in range(3):
        trials = np.stack(
            [
                np.roll(residual, -shift, axis=2)[:, ::dv, ::dh]
                for shift in (0, 12, 24, 36)
                for dv in (1, -1)
                for dh in (1, -1)
            ],
            axis=1,
        ).reshape(n * 16, -1)
        best = np.full(n, -np.inf)
        choice = np.empty((n, 2), dtype=int)
        # Process one view at a time to bound RAM. Residual norms are constant
        # within each row's search, so only normalize the candidate patches.
        for j in allowed:
            block = windows[j] - windows[j].mean(axis=-2, keepdims=True)
            bank = np.ascontiguousarray(block).reshape(23 * 33, -1)
            bank /= np.linalg.norm(bank, axis=1, keepdims=True)
            corr = (trials @ bank.T).reshape(n, -1)
            idx = corr.argmax(axis=1)
            peak = corr[np.arange(n), idx]
            take = (~blocked[:, j]) & (peak > best)
            best[take] = peak[take]
            choice[take, 0] = j
            choice[take, 1] = idx[take]

        for i, (j, idx) in enumerate(choice):
            step, v, h, y, x = np.unravel_index(idx, (4, 2, 2, 23, 33))
            blocked[i, j] = True
            records[i].append((2 * j + 1, x + 45, y, h, v))
            patch = windows[j, y, x][:: 1 - 2 * v, :: 1 - 2 * h]
            patch = np.roll(patch, step * 12, axis=1)
            atoms[i].append((patch - patch.mean(axis=0)).ravel())
            matrix = np.column_stack(atoms[i])
            coeff, _ = nnls(matrix, target[i].ravel())
            residual[i] = target[i] - (matrix @ coeff).reshape(26, 48)
    error = np.linalg.norm(residual, axis=(1, 2)) / np.linalg.norm(target, axis=(1, 2))
    return list(zip(records, error))


def main():
    assets = ROOT / "environment/assets"
    volume = np.stack([load(assets / f"z{z:02}.png") - 128 for z in range(48)])
    volume = volume.reshape(48, -1)
    geom = calibrate(volume, assets)
    views = project(volume, *geom)
    print("slice indices, phases, senses", *geom)
    print("per step candidates:", [k * 33 * 23 * 16 for k in (42, 41, 40)])
    keys = [f"q{i:02}" for i in range(1, 33)]
    images = np.stack([load(assets / f"{key}.png") for key in keys])
    # Both baselines use the same column centering as scores and refit all gains.
    # The second additionally receives the joint gain fit, but no demixing.
    images = unwire(images)
    raw = recover(views, images)
    adjusted = recover(views, correct(images))

    # Fix both prediction sets before accessing any labels.
    labels = json.loads((ROOT / "tests/gt.json").read_text())
    for name, rows in [
        ("no gain correction", raw),
        ("joint gain correction", adjusted),
    ]:
        print(name)
        report(dict(zip(keys, rows)), labels)


def report(predictions, labels):
    hits = np.zeros(5, int)
    exact = all_views = all_records = 0
    errors = []
    for key, (records, error) in predictions.items():
        truth = {row[0]: tuple(row) for row in labels[key]}
        shared = [r for r in records if r[0] in truth]
        for r in shared:
            hits += np.equal(r, truth[r[0]])
        matched = sum(r == truth[r[0]] for r in shared)
        exact += matched
        all_views += len(shared) == 3
        all_records += matched == 3
        errors.append(error)
        print(
            f"{key} views={len(shared)}/3 records={matched}/3 relative_residual={error:.5f}"
        )
    print(
        "correct fields anchored by exact view, each out of 96:",
        dict(zip("ixyhv", hits.tolist())),
    )
    print(f"exact views {hits[0]}/96, exact records {exact}/96")
    print(f"complete view sets {all_views}/32, complete record sets {all_records}/32")
    print(
        f"median relative residual {np.median(errors):.5f}, reward {int(exact == 96)}"
    )


if __name__ == "__main__":
    main()
