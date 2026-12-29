"""Recreate the design from the pinned public annotation alone."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

CATALOG = [47, 46, 48, 3, 7, 33, 6, 30, 21, 45]
CSV_SHA = "a0d185b84ab65162cf65146792119e1d51ca0a089541693514739a6e2488470a"


def allocate(path):
    """Retain all of the first six non-catalog shots of one session per vessel."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != CSV_SHA:
        raise ValueError("Use the pinned localisation.csv")
    pools = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            fields = [
                "setting",
                "clean",
                "bg-noise",
                "water_temperature",
                "liquid",
                "flow_rate_appx",
            ]
            if [row[k] for k in fields] != [
                "vgg-mrcr",
                "yes",
                "no",
                "normal",
                "water_normal",
                "constant",
            ]:
                continue
            a, b = float(row["start_time"]), float(row["end_time"])
            if b - a < 3.1:
                continue
            code = row["video_id"]
            v = int(row["container_id"].split("_")[1])
            pools[v].append((code, f"videos/{code}_{a:.1f}_{b:.1f}.mp4"))

    gallery = []
    reference = [[], [], []]
    queries = []
    dates = []
    for v in CATALOG:
        first, *others = sorted(pools[v])
        gallery.append((v, first[1]))
        days = defaultdict(list)
        for code, fn in others:
            days[code.split("_")[1]].append(fn)
        date = min(d for d in days if len(days[d]) >= 6)
        dates.append(dict(vessel=v, day=date, eligible=len(days[date])))
        for i, fn in enumerate(days[date][:6]):
            (reference[i] if i < 3 else queries).append((v, fn))

    # Hash sorting uses only IDs. The salt is the pinned annotation digest.
    def key(item):
        return hashlib.sha256((CSV_SHA + item[1]).encode()).digest()

    banks = [reference[0], sorted(reference[1], key=key), sorted(reference[2], key=key)]
    shuffled = sorted(queries, key=key)
    banks.extend(shuffled[i : i + 10] for i in range(0, 30, 10))
    return [gallery] + banks, dates


def check(src):
    rows, dates = allocate(src / "annotations/localisation.csv")
    actual = json.loads(Path(__file__).with_name("captures.json").read_text())
    assert len(actual["banks"]) == 6
    for b, (chosen, logged) in enumerate(
        zip(rows, [actual["catalog"]] + actual["banks"])
    ):
        assert chosen == [(r["vessel"], r["source"]) for r in logged]
        assert all(("bounds" in r) == (b < 4) for r in logged)
        assert all(r.get("fraction") == (0.5 if b else None) for r in logged)
    assert len({name for group in rows for _, name in group}) == 70
    return dates


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
