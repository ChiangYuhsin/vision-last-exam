"""Exact unordered detector records. Diagnostics never determine partial credit."""

import json
import os
import stat
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

LIMIT = 65536
KEYS = tuple(f"q{i:02}" for i in range(1, 33))
VIEWS = set(range(1, 90, 2)) - {5, 45, 81}
DOMAINS = VIEWS, range(45, 78), range(23), range(2), range(2)
FIELDS = "view", "x", "y", "h", "v"


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate object key")
    return obj


def reject_number(_):
    raise ValueError("expected integer")


def read_answer(path):
    # Avoid blocking on pipes or following links out of the workspace.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT:
            raise ValueError("invalid file")
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("oversized file")
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=reject_number,
        parse_constant=reject_number,
    )
    if type(obj) is not dict or obj.keys() != set(KEYS):
        raise ValueError("expected exactly q01 through q32")
    for group in obj.values():
        if type(group) is not list or len(group) != 3:
            raise ValueError("expected three records")
        for record in group:
            if type(record) is not list or len(record) != 5:
                raise ValueError("expected five fields")
            for value, allowed in zip(record, DOMAINS):
                if type(value) is not int or value not in allowed:
                    raise ValueError("invalid discrete field")
    return obj


def violations(obj):
    counts = Counter()
    origins = defaultdict(set)
    orientations = defaultdict(set)
    repeated = []
    for key in KEYS:
        if len({r[0] for r in obj[key]}) != 3:
            repeated.append(key)
        for view, x, y, h, v in obj[key]:
            counts[view] += 1
            origins[view].add((x, y))
            orientations[view].add((h, v))
    issues = {
        "repeated_view_in_group": repeated,
        "wrong_view_count": len(counts) != 24,
        "wrong_multiplicity": sorted(i for i, n in counts.items() if n != 4),
        "wrong_orientations": sorted(
            i for i, pairs in orientations.items() if len(pairs) != 4 or counts[i] != 4
        ),
        "inconsistent_origin": sorted(i for i, xy in origins.items() if len(xy) != 1),
    }
    return {k: v for k, v in issues.items() if v}


def align(records, target):
    # Tie-break diagnostic assignments deterministically, even on duplicate views.
    def cost(order):
        pairs = list(zip(order, target))
        return (
            sum(a != b for a, b in pairs),
            sum(a[0] != b[0] for a, b in pairs),
            sum(abs(a[0] - b[0]) for a, b in pairs),
            sum(abs(x - y) for a, b in pairs for x, y in zip(a[1:], b[1:])),
        )

    return min(permutations(sorted(records)), key=cost)


def grade(pred, gt):
    obj = read_answer(pred)
    issues = violations(obj)
    items = {}
    hits = dict.fromkeys(FIELDS, 0)
    total_records = 0
    for key in KEYS:
        target = sorted(gt[key])
        ordered = align(obj[key], target)
        errors = []
        for record, truth in zip(ordered, target):
            a, x, y, h, v = [abs(p - t) for p, t in zip(record, truth)]
            for field, error in zip(FIELDS, (a, x, y, h, v)):
                hits[field] += int(error == 0)
            errors.append(
                {
                    "nominal_angle_error_deg": 2 * a,
                    "column_error_px": x,
                    "row_error_px": y,
                    "horizontal_flip_error": h,
                    "vertical_flip_error": v,
                }
            )
        correct = sum(a == b for a, b in zip(ordered, target))
        total_records += correct
        items[key] = {
            "exact": sorted(obj[key]) == target,
            "correct_records": correct,
            "view_hits": sum(e["nominal_angle_error_deg"] == 0 for e in errors),
            "errors": errors,
        }
    groups = sum(item["exact"] for item in items.values())
    return {
        "valid_format": not issues,
        "violations": issues,
        "reward": int(not issues and groups == len(KEYS)),
        "correct": groups,
        "correct_records": total_records,
        "view_hits": hits["view"],
        "field_hits": hits,
        "continuous_score": groups / len(KEYS),
        "record_accuracy": total_records / (3 * len(KEYS)),
        "items": items,
    }


def main():
    pred, truth, reward, report = map(Path, sys.argv[1:])
    gt = read_answer(truth)
    if violations(gt):
        raise ValueError("inconsistent ground truth")
    try:
        result = grade(pred, gt)
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        result = {
            "valid_format": False,
            "reward": 0,
            "correct": 0,
            "correct_records": 0,
            "view_hits": 0,
            "continuous_score": 0.0,
            "record_accuracy": 0.0,
            "error": type(exc).__name__,
        }
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    reward.write_text(str(result["reward"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
