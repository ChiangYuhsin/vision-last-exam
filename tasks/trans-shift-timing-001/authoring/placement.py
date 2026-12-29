"""Test sensitivity to distractor placement. Optional master restores the earlier mix."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np

import build

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "solution"), str(ROOT / "tests")]
import decode as d  # noqa: E402
import evaluate  # noqa: E402

VIDEOS = np.arange(13)


def assign(scores):
    audio = d.linear_sum_assignment(-scores.max(1).T)[1]
    channels = scores.argmax(1)[audio, VIDEOS]
    return audio, channels


def stress(scores, targets):
    # Permute frozen distractor evidence only, leaving target slots fixed.
    free = np.ones((13, 3), bool)
    free[targets] = False
    hits = total = 0
    for a, b in combinations(zip(*np.where(free)), 2):
        if a[0] == b[0]:
            continue
        trial = scores.copy()
        trial[a], trial[b] = scores[b], scores[a]
        hits += int(np.array_equal(assign(trial), targets))
        total += 1
    return hits, total


def margins(p, delays, truth):
    ids, sources, ticks, best, scores = d.match(p)
    j = 7
    i, h, lag = ids[j], sources[j], ticks[j]
    alt = best.copy()
    alt[i, j] = -np.inf
    r, c = d.linear_sum_assignment(-alt)
    print("video 8 forbidden-edge loss", best[ids, VIDEOS].sum() - alt[r, c].sum())
    print("delays", delays[i], "scores", scores[i, :, j])
    trace = d.gaussian_filter1d(p[i, h, j], 1.0)
    outside = abs(np.arange(len(trace)) / d.fps - float(truth[j]["start"])) > 0.08
    print("tick", lag, "lag margin", trace[lag] - trace[outside].max())


def audit(video, raw):
    delays, components = d.unpack(raw)
    p = d.calc(video, components).mean(0)
    peak = d.gaussian_filter1d(p, 1.0, axis=-1)
    bg = peak.mean(2, keepdims=True)
    scale = peak.std((2, 3), keepdims=True)
    scores = {"oracle": d.match(p)[-1]}
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        base = alpha * bg + (1 - alpha) * bg.mean(-1, keepdims=True)
        scores[alpha] = ((peak - base) / scale).max(-1)

    # Only the assignment rule changes. Keep the original lag and event estimators.
    def predict(evidence):
        ids, slots = assign(evidence)
        lags = peak.argmax(-1)[ids, slots, VIDEOS]
        for i, h, lag in zip(ids, slots, lags, strict=True):
            k = round(lag * 48000 / d.fps)
            t, f, q, _, ok = d.engine(components[i, h, k : k + 176176] / 32768)
            events = [
                round(k / 48000 + e["time"], 4)
                for e in d.shifts(t, f, q, ok)
                if e["direction"] == "up"
            ]
            yield dict(
                audio=int(i) + 1,
                delay=int(delays[i, h]),
                start=round(k / 48000, 6),
                upshifts=events,
            )

    predictions = {name: list(predict(s)) for name, s in scores.items()}
    assert predictions["oracle"] == d.solve(p, delays, components)
    truth = evaluate.read(ROOT / "tests/gt.json")
    margins(p, delays, truth)
    ids = np.array([row["audio"] - 1 for row in truth])
    target = np.array([row["delay"] for row in truth])
    mask = delays[ids] == target[:, None]
    assert np.all(mask.sum(1) == 1)
    targets = (ids, mask.argmax(1))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "answer.json"
        for name, prediction in predictions.items():
            output.write_text(json.dumps(prediction))
            report = evaluate.grade(evaluate.read(output), truth)
            misses = [j for j, row in report["items"].items() if not row["correct"]]
            print(
                name,
                "complete",
                report["correct_points"],
                "misses",
                misses,
                "reward",
                report["reward"],
                "swaps",
                stress(scores[name], targets),
                flush=True,
            )


def main(master):
    video, raw = d.load(ROOT / "environment/assets")
    print("released")
    audit(video, raw)
    if master is None:
        return
    assert build.digest(master) == build.MASTER
    with av.open(str(master)) as src:
        mono = np.hstack([f.to_ndarray() for f in src.decode(audio=0)]).mean(0)
    table = json.loads((ROOT / "authoring/routing.json").read_text())
    assert np.array_equal(build.combine(mono, table), raw.reshape(-1, 3))
    a, b = table[5][0], table[11][0]
    assert (a[0], b[0]) == (2461441, 16106368)
    a[0], b[0] = b[0], a[0]
    print("earlier placement")
    audit(video, build.combine(mono, table).reshape(raw.shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path)
    main(parser.parse_args().master)
