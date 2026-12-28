"""Recompute alignment robustness and ablations from the released arrays."""

from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def assignment(s):
    video, audio = linear_sum_assignment(-s.T)
    return audio, s[audio, video].sum()


def margin(s):
    best, total = assignment(s)
    rivals = []
    for j, i in enumerate(best):
        blocked = s.copy()
        blocked[i, j] = -np.inf
        rivals.append(assignment(blocked)[1])
    return total - max(rivals)


def main():
    a, raw = d.load(ROOT / "environment/assets")
    delays, b = d.unpack(raw)
    scores = d.calc(a, b)
    avg = scores.mean(0)
    key = json.loads((ROOT / "tests/gt.json").read_text())
    gt = np.array([v["audio"] - 1 for v in key])
    orig = np.array([v["start"] for v in key])
    ds = np.array([v["delay"] for v in key])
    all_ds = np.array(json.loads((ROOT / "authoring/routing.json").read_text()))[
        :, :, 1
    ]
    assert np.array_equal(delays, np.sort(all_ds, axis=1))
    for p, width in [(m, 1.0) for m in scores] + [(avg, w) for w in [0.5, 1.0, 1.5]]:
        idx, h, lag, z, e = d.match(p, width)
        src = delays[idx, h]
        delta = abs(lag / d.fps - orig)
        print(
            "width",
            width,
            "pairs",
            (idx == gt).sum(),
            "delays",
            (src == ds).sum(),
            "max lag error",
            delta.max(),
            "assignment gap",
            margin(z),
            flush=True,
        )
        if width == 1:
            assert (
                np.array_equal(idx, gt)
                and np.array_equal(src, ds)
                and max(delta) < 0.08
            )
    idx, h, lag, z, e = d.match(avg)
    runner = np.sort(e[idx, :, np.arange(13)], axis=1)
    print("source gap", np.min(runner[:, -1] - runner[:, -2]))
    peak = d.gaussian_filter1d(avg, 1.0, axis=-1)[idx, h, np.arange(13)]
    outside = abs(np.arange(121)[None, :] / d.fps - orig[:, None]) > 0.08
    print("lag gap", np.min(peak.max(1) - np.where(outside, peak, -np.inf).max(1)))
    result = d.solve(avg, delays, b)
    errors = [
        abs(x - y)
        for pred, ref in zip(result, key, strict=True)
        for x, y in zip(pred["upshifts"], ref["upshifts"], strict=True)
    ]
    assert len(errors) == 9 and max(errors) + 1 / d.fps < 0.15
    print(
        "mean, median, max, with frame",
        np.mean(errors),
        np.median(errors),
        max(errors),
        max(errors) + 1 / d.fps,
    )
    print("RMS", np.sqrt(np.mean(raw.astype(float) ** 2, axis=(1, 2))).round(3))
    print("means", a.mean((1, 2, 3)).round(3))
    print("SD", a.std((1, 2, 3)).round(3))
    rng = np.random.default_rng(590)
    for name, clip in [
        ("reverse", a[:, ::-1]),
        ("scramble", a[:, rng.permutation(220)]),
    ]:
        ix, src, lag, _, _ = d.match(d.calc(clip, b).mean(0))
        print(
            name,
            (ix == gt).sum(),
            np.sum(
                (ix == gt) & (delays[ix, src] == ds) & (abs(lag / d.fps - orig) <= 0.08)
            ),
            flush=True,
        )
    video = rng.permutation(13)
    audio = rng.permutation(13)
    shuffled = d.solve(d.calc(a[video], b[audio]).mean(0), delays[audio], b[audio])
    for r in shuffled:
        r["audio"] = int(audio[r["audio"] - 1]) + 1
    assert [shuffled[i] for i in np.argsort(video)] == result
    print("identical after reshuffle")


if __name__ == "__main__":
    main()
