"""Grade a bijection and its ordered event times with exact decimal endpoints."""

import json
import os
import stat
import sys
from decimal import Decimal
from pathlib import Path

ROWS = 14
START_TOL = Decimal("0.08")
SHIFT_TOL = Decimal("0.15")
LIMIT = 65536


def number(token):
    # Astronomical exponents can overflow the Decimal constructor. Beyond
    # this limit they signify zero, a sub-resolution value of known sign,
    # or a value above the allowed range, even with a file-sized mantissa.
    mantissa, _, power = token.lower().partition("e")
    if power:
        digits = power.lstrip("+-").lstrip("0")
        e = int(digits or "0") if len(digits) <= 6 else 1000000
        token = mantissa + "e" + str(-e if power.startswith("-") else e)
    return Decimal(token)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def reject(_):
    raise ValueError("non-finite number")


def read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular file")
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("file too large")
    obj = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_int=int,
        parse_float=number,
        parse_constant=reject,
    )
    if type(obj) is not list or len(obj) != ROWS:
        raise ValueError(f"expected {ROWS} rows")
    ids = set()
    for item in obj:
        if type(item) is not dict or set(item) != {
            "audio",
            "start",
            "upshifts",
            "delays",
        }:
            raise ValueError("expected audio, delays, start and upshifts")
        a = item["audio"]
        if type(a) is not int or not 1 <= a <= ROWS or a in ids:
            raise ValueError(f"audio must be a permutation of 1..{ROWS}")
        ids.add(a)
        delays = item["delays"]
        if (
            type(delays) is not list
            or len(delays) != 2
            or any(type(x) is not int or not -18 <= x <= 18 for x in delays)
        ):
            raise ValueError("expected two integer delays in [-18, 18]")
        start = item["start"]
        if type(start) not in (int, Decimal) or not 0 <= start <= Decimal("2.002"):
            raise ValueError("invalid start")
        times = item["upshifts"]
        if type(times) is not list or any(
            type(x) not in (int, Decimal) or not 0 <= x < Decimal("5.672333333333333")
            for x in times
        ):
            raise ValueError("invalid time array")
        if any(x >= y for x, y in zip(times, times[1:])):
            raise ValueError("times must increase strictly")
    return obj


def grade(answer, truth):
    items = {}
    all_errors = []
    for k, (pred, ref) in enumerate(zip(answer, truth, strict=True), 1):
        paired = pred["audio"] == ref["audio"]
        delay_ok = pred["delays"] == ref["delays"]
        origin = ref["start"]
        aligned = origin - START_TOL <= pred["start"] <= origin + START_TOL
        times, events = pred["upshifts"], ref["upshifts"]
        equal = len(times) == len(events)
        errors = [float(abs(x - y)) for x, y in zip(times, events)] if equal else []
        within = equal and all(
            y - SHIFT_TOL <= x <= y + SHIFT_TOL for x, y in zip(times, events)
        )
        if paired:
            all_errors.extend(errors)
        items[str(k)] = dict(
            audio=pred["audio"],
            expected_audio=ref["audio"],
            paired=paired,
            delay_correct=delay_ok,
            delays=pred["delays"],
            expected_delays=ref["delays"],
            delay_error_samples=[
                abs(x - y) for x, y in zip(pred["delays"], ref["delays"], strict=True)
            ],
            start_abs_error_s=float(abs(origin - pred["start"])),
            aligned=aligned,
            count=len(times),
            expected_count=len(events),
            abs_errors_s=errors,
            times_correct=within,
            correct=paired and delay_ok and aligned and within,
        )
    hits = sum(v["correct"] for v in items.values())
    return dict(
        valid_format=True,
        items=items,
        correct_points=hits,
        total_points=len(truth),
        correct_pairs=sum(v["paired"] for v in items.values()),
        correct_sources=sum(v["paired"] and v["delay_correct"] for v in items.values()),
        correct_starts=sum(v["paired"] and v["aligned"] for v in items.values()),
        continuous_score=hits / len(truth),
        mean_matched_error_s=sum(all_errors) / len(all_errors) if all_errors else None,
        max_matched_error_s=max(all_errors, default=None),
        reward=int(hits == len(truth)),
    )


def main():
    prediction, reference, reward, report = map(Path, sys.argv[1:])
    truth = read(reference)
    try:
        result = grade(read(prediction), truth)
    except (ValueError, OSError, ArithmeticError, RecursionError) as exc:
        result = dict(
            valid_format=False,
            error=str(exc)[:160],
            items={},
            correct_points=0,
            total_points=len(truth),
            continuous_score=0.0,
            reward=0,
        )
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    reward.write_text(str(result["reward"]) + "\n")


if __name__ == "__main__":
    main()
