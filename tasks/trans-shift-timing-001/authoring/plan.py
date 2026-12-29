"""Deterministic routing of the entire 14-window LCD inventory, without a decoder."""

import csv
import json
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
BLOCK = 272272


def directions(rng):
    # Three far-field arrivals on two orthogonal baselines. Two directions
    # have the same projection onto one baseline, chosen without target IDs.
    while True:
        a, b, c, d, e = (rng.randint(-17, 17) for _ in range(5))
        ds = [(a, b), (a, c), (d, e)]
        if rng.randrange(2):
            ds = [(y, x) for x, y in ds]
        if max(x * x + y * y for x, y in ds) > 18**2:
            continue
        if abs((d - a) * (c - b)) < 120:
            continue
        if min(abs(d - a), abs(b - c), abs(b - e), abs(c - e)) < 5:
            continue
        cross = sorted(y - x for x, y in ds)
        if min(v - u for u, v in zip(cross, cross[1:])) >= 5:
            rng.shuffle(ds)
            return ds


def plan(video, samples):
    rng = Random(453)
    # Sort first so the randomized association does not depend on input order.
    audio = sorted(video)
    rng.shuffle(audio)
    leads = {str(k): rng.randrange(96097) for k in sorted(video)}
    starts = [round(336 + k * 800.8) - leads[str(k)] for k in audio]
    pool = []
    for lo, hi in zip([-BLOCK] + sorted(starts), sorted(starts) + [samples]):
        pool.extend(range(lo + BLOCK + 512, hi - BLOCK - 512, BLOCK + 1024))
    extras = rng.sample(pool, 2 * len(video))
    routing = []
    for start in starts:
        slots = [start, extras.pop(), extras.pop()]
        routing.append(
            sorted(
                [[n, list(ds)] for n, ds in zip(slots, directions(rng), strict=True)]
            )
        )
    all_starts = sorted(n for block in routing for n, _ in block)
    assert min(b - a for a, b in zip(all_starts, all_starts[1:])) >= BLOCK + 192
    assert all_starts[0] >= 96 and all_starts[-1] + BLOCK + 96 <= samples
    return audio, leads, routing


def check(samples):
    with (HERE / "display.csv").open() as f:
        video = [int(r["first_frame_0based"]) for r in csv.DictReader(f)]
    config = json.loads((HERE / "segments.json").read_text())
    assert config["video"] == video and len(set(video)) == 14
    audio, leads, routing = plan(video, samples)
    assert audio == config["audio"] and leads == config["lead_samples"]
    assert routing == json.loads((HERE / "routing.json").read_text())
