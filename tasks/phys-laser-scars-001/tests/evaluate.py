"""Score complete before/after frame pairs in acoustic rank order."""

import json
import os
from pathlib import Path
import stat
import sys

SIZE = 10
LIMIT = 65536


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def reject(_):
    raise ValueError("expected integer tokens only")


def read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular file")
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("file too large")
    answer = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=reject,
        parse_constant=reject,
    )
    if type(answer) is not dict or set(answer) != {"pairs"}:
        raise ValueError("expected only pairs")
    pairs = answer["pairs"]
    if type(pairs) is not list or len(pairs) != SIZE:
        raise ValueError("expected ten pairs")
    seen = set()
    for pair in pairs:
        if (
            type(pair) is not list
            or len(pair) != 2
            or any(type(x) is not int or not 1 <= x <= 240 for x in pair)
        ):
            raise ValueError("expected two frame numbers from 1 to 240")
        i, a = divmod(pair[0] - 1, 24)
        j, b = divmod(pair[1] - 1, 24)
        if i != j or a >= 12 or b < 12 or i in seen:
            raise ValueError("invalid halves, cross-block pair or repeated block")
        seen.add(i)
    return answer


def grade(answer, truth):
    ref = truth["pairs"]
    by_block = {(p[0] - 1) // 24: (i, p) for i, p in enumerate(ref)}
    details = []
    for i, pair in enumerate(answer["pairs"]):
        b = (pair[0] - 1) // 24
        j, correct = by_block[b]
        details.append(
            dict(
                block=b + 1,
                reported_rank=i + 1,
                true_rank=j + 1,
                rank_error=abs(j - i),
                prediction=pair,
                expected=correct,
                before_ok=pair[0] == correct[0],
                after_ok=pair[1] == correct[1],
                site_ok=pair == correct,
                correct=i == j and pair == correct,
            )
        )
    hits = sum(r["correct"] for r in details)
    return dict(
        valid_format=True,
        correct_points=hits,
        total_points=SIZE,
        continuous_score=hits / SIZE,
        reward=int(hits == SIZE),
        sites=sum(r["site_ok"] for r in details),
        mean_absolute_rank_error=sum(r["rank_error"] for r in details) / SIZE,
        positions=details,
    )


def main():
    prediction, reference, reward, report = map(Path, sys.argv[1:])
    truth = read(reference)
    try:
        result = grade(read(prediction), truth)
    except (ValueError, OSError, RecursionError, OverflowError) as exc:
        result = dict(
            valid_format=False,
            error=str(exc)[:160],
            positions=[],
            correct_points=0,
            total_points=SIZE,
            continuous_score=0.0,
            reward=0,
        )
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    reward.write_text(str(result["reward"]) + "\n")


if __name__ == "__main__":
    main()
