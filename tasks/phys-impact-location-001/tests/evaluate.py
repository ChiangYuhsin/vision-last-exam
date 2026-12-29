"""Exact grading. Signed deltas are prediction minus truth, in answer order."""

import json
import os
import stat
import sys
from pathlib import Path

LIMIT = 65536
SHAPES = {"loads": (60, 16), "groups": (13, 4)}
TOTAL = sum(r * c for r, c in SHAPES.values())


def reject(_):
    raise ValueError("objects, fractions, exponents and non-finite values are invalid")


def integer(token):
    # JSON syntax already excludes leading zeros. Reject -0 before conversion.
    if token.startswith("-") or len(token) > 3:
        raise ValueError("expected a nonnegative integer in range")
    return int(token)


def array(data, length):
    if type(data) is not list or len(data) != length:
        raise ValueError(f"expected an array of length {length}")
    return data


def read_answer(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular file")
        data = stream.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("file exceeds 65536 bytes")
    answer = json.loads(
        data.decode("utf-8"),
        parse_int=integer,
        parse_float=reject,
        parse_constant=reject,
        object_pairs_hook=reject,
    )
    loads, groups = array(answer, 2)
    for matrix, (height, width) in zip(answer, SHAPES.values(), strict=True):
        for row in array(matrix, height):
            if any(type(x) is not int for x in array(row, width)):
                raise ValueError("expected integer entries")
    for row in loads:
        if any(row.count(x) != 4 for x in range(4)):
            raise ValueError("each load row must contain four of each label 0..3")
    n = 156
    for j, column in enumerate(zip(*groups, strict=True)):
        if len(set(column)) != len(column) or not all(
            n * j <= x < n * (j + 1) for x in column
        ):
            raise ValueError(f"invalid tone numbers in group column {j}")
    return answer


def evaluate(path, truth):
    report = dict(
        reward=0,
        valid_format=False,
        correct=0,
        total=TOTAL,
        accuracy=0.0,
        exact_rows=0,
        mae=None,
    )
    for name, (height, width) in SHAPES.items():
        report[name] = dict(
            correct=0,
            total=height * width,
            accuracy=0.0,
            exact_rows=0,
            mae=None,
            deltas=[],
            wrong_rows=[],
        )
    try:
        answer = read_answer(path)
    except (OSError, ValueError, RecursionError) as exc:
        report["error"] = str(exc)[:160]
        return report

    report["valid_format"] = True
    absolute_error = 0
    for name, matrix, reference in zip(SHAPES, answer, truth, strict=True):
        part = report[name]
        error = 0
        for i, (row, ref) in enumerate(zip(matrix, reference, strict=True)):
            delta = [a - b for a, b in zip(row, ref, strict=True)]
            part["deltas"].append(delta)
            part["correct"] += delta.count(0)
            error += sum(map(abs, delta))
            if any(delta):
                part["wrong_rows"].append(i)  # Zero-based, like the group IDs.
            else:
                part["exact_rows"] += 1
        part["mae"] = error / part["total"]
        part["accuracy"] = part["correct"] / part["total"]
        report["correct"] += part["correct"]
        report["exact_rows"] += part["exact_rows"]
        absolute_error += error
    report["accuracy"] = report["correct"] / TOTAL
    report["mae"] = absolute_error / TOTAL
    report["reward"] = int(report["correct"] == TOTAL)
    return report


if __name__ == "__main__":
    prediction, key, reward, report = map(Path, sys.argv[1:])
    result = evaluate(prediction, read_answer(key))
    report.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    reward.write_text(str(result["reward"]) + "\n", encoding="ascii")
