"""Replay entire held-fixed target set after rotating all distractor assignments."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import av
import numpy as np
from build import MASTER, combine, digest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "solution"), str(ROOT / "tests")]
import decode as d  # noqa: E402
import evaluate  # noqa: E402


def rotations(table, truth):
    target = {r["audio"] - 1: r["delays"] for r in truth}
    free = [
        (i, j)
        for i, row in enumerate(table)
        for j, (_, delay) in enumerate(row)
        if target[i] != delay
    ]
    assert len(free) == 28
    for step in (2, 7, 14):
        changed = [[[s, p] for s, p in row] for row in table]
        for (i, j), (k, h) in zip(free, free[step:] + free[:step], strict=True):
            assert i != k
            changed[i][j][0] = table[k][h][0]
        yield step, changed


def main(master):
    assert digest(master) == MASTER
    with av.open(str(master)) as src:
        mono = np.hstack([f.to_ndarray() for f in src.decode(audio=0)]).mean(0)
    video, raw = d.load(ROOT / "environment/assets")
    table = json.loads((ROOT / "authoring/routing.json").read_text())
    truth = evaluate.read(ROOT / "tests/gt.json")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer.json"
        for step, mix in rotations(table, truth):
            delays, waves = d.unpack(combine(mono, mix).reshape(raw.shape))
            bad = sum(
                ds.tolist() != sorted(p for _, p in row) for ds, row in zip(delays, mix)
            )
            answer = d.solve(d.calc(video, waves).mean(0), delays, waves)
            path.write_text(json.dumps(answer))
            report = evaluate.grade(evaluate.read(path), truth)
            misses = [i for i, row in report["items"].items() if not row["correct"]]
            print(
                "rotation",
                step,
                "imperfect delay sets",
                bad,
                "complete rows",
                report["correct_points"],
                "misses",
                misses,
                "reward",
                report["reward"],
                flush=True,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
