"""Binary, order-sensitive scoring for three runs of ten observations."""

import json
import os
import stat
import sys
from pathlib import Path

RUNS = ("run1", "run2", "run3")
POINTS = 10
MAX_BYTES = 65_536


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def reject_number(_):
    raise ValueError("expected a JSON integer")


def read_answer(path):
    # Do not follow symlinks or wait for a writer on a named pipe.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError("expected a regular file of at most 65536 bytes")
        with open(fd, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_BYTES:
        raise ValueError("answer file too large")
    answer = json.loads(
        raw.decode("utf-8"),
        parse_constant=reject_number,
        parse_float=reject_number,
        object_pairs_hook=unique_object,
    )
    if not isinstance(answer, dict) or answer.keys() != set(RUNS):
        raise ValueError("expected exactly run1, run2, run3")
    for run, values in answer.items():
        if not isinstance(values, list) or len(values) != POINTS:
            raise ValueError(f"{run}: expected an array of length {POINTS}")
        if any(type(x) is not int or not 1 <= x <= 10 for x in values):
            raise ValueError(f"{run}: expected integers in [1, 10]")
    return answer


def grade(pred_path, gt_path):
    truth = read_answer(gt_path)
    report = {
        "reward": 0,
        "valid_format": False,
        "correct_points": 0,
        "correct_runs": 0,
        "accuracy": 0.0,
        "runs": {},
    }
    try:
        prediction = read_answer(pred_path)
    except OSError as exc:
        report["error"] = exc.strerror
        return report
    except (ValueError, RecursionError) as exc:
        report["error"] = str(exc)
        return report

    report["valid_format"] = True
    for run in RUNS:
        matches = [p == t for p, t in zip(prediction[run], truth[run], strict=True)]
        count = sum(matches)
        report["runs"][run] = {
            "matches": matches,
            "correct_points": count,
            "accuracy": count / POINTS,
            "exact": all(matches),
        }
        report["correct_points"] += count
        report["correct_runs"] += all(matches)
    report["accuracy"] = report["correct_points"] / (len(RUNS) * POINTS)
    report["reward"] = int(report["correct_runs"] == len(RUNS))
    return report


if __name__ == "__main__":
    pred, gt, reward_path, report_path = map(Path, sys.argv[1:])
    result = grade(pred, gt)
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    reward_path.write_text(f"{result['reward']}\n", encoding="ascii")
