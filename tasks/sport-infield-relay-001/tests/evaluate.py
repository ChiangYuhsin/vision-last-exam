"""Grade the unordered set of complete channel logs."""

import json
import sys
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError("invalid replay log")


def unique(items):
    d = dict(items)
    check(len(d) == len(items))
    return d


def reject(_):
    raise ValueError("invalid number")


def read(p):
    check(not p.is_symlink() and p.is_file() and p.stat().st_size <= 65536)
    d = json.loads(
        p.read_text(encoding="utf-8"),
        object_pairs_hook=unique,
        parse_constant=reject,
        parse_float=reject,
    )
    check(type(d) is dict and set(d) == {"plays"})
    rows = d["plays"]
    check(type(rows) is list and len(rows) == 16)
    result = {}
    for row in rows:
        check(type(row) is list and len(row) == 6)
        g, b, t, c, pickup, defense = row
        check(
            type(g) is str
            and len(g) == 8
            and set(g) == {"0", "1"}
            and g.count("1") == 3
            and g not in result
        )
        check(type(b) is str and b in ("110", "011", "101"))
        check(type(t) is int and 1 <= t <= 3)
        check(type(c) is str and len(c) in (2, 3) and set(c) <= set("123456"))
        check(type(pickup) is int and 1 <= pickup <= 29)
        check(type(defense) is list and len(defense) == 6)
        for xy in defense:
            check(
                type(xy) is list
                and len(xy) == 2
                and all(type(v) is int and -90 <= v <= 90 for v in xy)
            )
        result[g] = (b, t, c, pickup, defense)
    check(all(col.count("1") == 6 for col in zip(*result)))
    return result


def grade(p, key):
    report = dict(
        task="vle/sport-infield-relay-001",
        valid_format=False,
        reward=0,
        continuous_score=0.0,
        correct_records=0,
    )
    try:
        pred = read(p)
    except (UnicodeError, ValueError, OverflowError, OSError, RecursionError):
        report["error"] = "missing or invalid replay log"
        return report
    details = []
    for g, row in key.items():
        guess = pred.get(g)
        same = [guess is not None and guess[i] == v for i, v in enumerate(row)]
        details.append(
            dict(
                shutter=g,
                found=g in pred,
                occupancy=same[0],
                target=same[1],
                defenders=same[2],
                pickup=same[3],
                alignment=same[4],
                correct_positions=sum(xy == z for xy, z in zip(guess[4], row[4])) if guess else 0,
                coordinate_l1=sum(
                    abs(x - y) for pair, ref in zip(guess[4], row[4]) for x, y in zip(pair, ref)
                )
                if guess
                else None,
                exact=all(same),
            )
        )
    totals = {
        k: sum(d[k] for d in details)
        for k in [
            "found",
            "occupancy",
            "target",
            "defenders",
            "pickup",
            "alignment",
            "correct_positions",
            "exact",
        ]
    }
    report.update(
        valid_format=True,
        reward=int(pred == key),
        continuous_score=totals["exact"] / 16,
        correct_records=totals["exact"],
        totals=totals,
        channels=details,
    )
    return report


if __name__ == "__main__":
    ans, truth, reward, report = map(Path, sys.argv[1:])
    result = grade(ans, read(truth))
    report.write_text(json.dumps(result, indent=2) + "\n")
    reward.write_text(str(result["reward"]) + "\n")
