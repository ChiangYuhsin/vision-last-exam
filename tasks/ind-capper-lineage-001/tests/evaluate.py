"""Strict, all-or-nothing grading of the three calibrated taps."""

from itertools import permutations
import json
from pathlib import Path
import sys


def unique(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("duplicate key")
    return d


def reject(_):
    raise ValueError("expected JSON integer")


def check(test):
    if not test:
        raise ValueError("invalid strobe log")


def read(p):
    check(not p.is_symlink() and p.is_file() and p.stat().st_size <= 65536)
    d = json.loads(
        p.read_text(encoding="utf8"),
        parse_float=reject,
        parse_constant=reject,
        object_pairs_hook=unique,
    )
    check(type(d) is dict and set(d) == {"taps"})
    check(type(d["taps"]) is list and len(d["taps"]) == 3)
    seen = set()
    for tap in d["taps"]:
        check(type(tap) is list and len(tap) == 12)
        prev = -2
        for row in tap:
            check(type(row) is list and len(row) == 6)
            f, y, x, dy, dx, b = row
            check(type(f) is int and prev + 1 < f <= 510 and f not in seen)
            check(all(type(v) is int and -3 <= v <= 3 for v in (y, x, dy, dx)))
            check(type(b) is str and b in ("A", "B", "C", "D", "X"))
            prev = f
            seen.add(f)
    return d["taps"]


def grade(p, key):
    r = dict(
        task="vle/ind-capper-lineage-001",
        reward=0,
        valid_format=False,
        correct_frames=0,
        correct_assignments=0,
        correct_geometry=0,
        correct_records=0,
        continuous_score=0.0,
    )
    try:
        ans = read(p)
    except (ValueError, OSError, OverflowError, RecursionError):
        r["error"] = "missing or invalid strobe log"
        return r

    def alignment(rows):
        pairs = [(r, v) for tap, cand in zip(key, rows) for r in tap for v in cand if r[0] == v[0]]
        return (sum(a == b for a, b in pairs), sum(a[:5] == b[:5] for a, b in pairs), len(pairs))

    ans = list(max(permutations(ans), key=alignment))
    allframes = {i for tap in ans for i, *_ in tap}
    details = []
    for j, (events, pred) in enumerate(zip(key, ans), 1):
        candidate = {r[0]: r[1:] for r in pred}
        for frame, y, x, d, e, label in events:
            a = candidate.get(frame)
            exact = a == [y, x, d, e, label]
            r["correct_frames"] += int(frame in allframes)
            r["correct_assignments"] += int(a is not None)
            r["correct_geometry"] += int(a is not None and a[:4] == [y, x, d, e])
            r["correct_records"] += int(exact)
            details.append(
                dict(
                    tap=j,
                    frame=frame,
                    in_log=frame in allframes,
                    correct_tap=a is not None,
                    exact=exact,
                    nearest_frame_error=min(abs(i - frame) for i in candidate),
                    offset_l1=None
                    if a is None
                    else sum(abs(i - j) for i, j in zip(a[:4], [y, x, d, e])),
                    correct_label=a is not None and a[4] == label,
                )
            )
    r.update(
        valid_format=True,
        events=details,
        continuous_score=r["correct_records"] / 36,
        reward=int(ans == key),
    )
    return r


if __name__ == "__main__":
    p, key, reward, report = map(Path, sys.argv[1:])
    r = grade(p, read(key))
    report.write_text(json.dumps(r, indent=2) + "\n")
    reward.write_text(str(r["reward"]) + "\n")
