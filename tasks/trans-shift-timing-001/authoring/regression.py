"""Test the shipped shell entry point, including exact decimal boundaries."""

import copy
import itertools
import json
import os
import subprocess
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = json.loads((ROOT / "tests/gt.json").read_bytes())
RAW = json.dumps(GT).encode()


def token(row, field, value, index=None):
    """Substitute raw JSON at just one position, even when values repeat."""
    data = copy.deepcopy(GT)
    target = data[row] if index is None else data[row][field]
    target[field if index is None else index] = "TOKEN"
    return json.dumps(data).replace('"TOKEN"', value).encode()


def boundaries(row, field, reference, tolerance, index=None):
    # Probe past decimal's default precision and binary64's resolution.
    with localcontext() as ctx:
        ctx.prec = 70
        for sign in (-1, 1):
            edge = Decimal(str(reference)) + sign * Decimal(tolerance)
            if field == "start" and not 0 <= edge <= Decimal("2.002"):
                continue
            for step, expected in ((-1, 1), (0, 1), (1, 0)):
                value = edge + step * sign * Decimal("1e-55")
                yield token(row, field, str(value), index), expected, True


def challenges():
    yield RAW, 1, True
    yield RAW.ljust(65536), 1, True
    for value in (
        None,
        b"",
        b"\xff",
        b"null",
        b"[{}]",
        b"{}",
        b" {",
        b"[]",
        b"[" * 4000 + b"]" * 4000,
        RAW.ljust(65537),
        json.dumps(GT[:-1]).encode(),
        json.dumps(GT + [GT[0]]).encode(),
    ):
        yield value, 0, False
    for raw in (
        "NaN",
        "-Infinity",
        "Infinity",
        "true",
        "null",
        '"1"',
        "-1e-9999999999999",
        "1e99999999999999",
        "2.0020000000000000000000000000001",
        "5" * 5000,
    ):
        yield token(0, "start", raw), 0, False

    first = GT[0]["audio"]
    for raw in (
        f"{first}.0",
        f"{first}e0",
        "true",
        "null",
        f'"{first}"',
        "15",
        "0",
        str(GT[1]["audio"]),
        f'{first},"audio":{first}',
        f'{first}," audio ":{first}',
        f'{first},"\\u0061udio":{first}',
    ):
        yield token(0, "audio", raw), 0, False

    for k, row in enumerate(GT):
        for key in row:
            data = copy.deepcopy(GT)
            del data[k][key]
            yield json.dumps(data).encode(), 0, False
        for key, value in (
            ("delay", 0),
            ("start", None),
            ("start", True),
            ("start", -1),
            ("start", 2.003),
            ("delays", 0),
            ("delays", None),
            ("delays", []),
            ("delays", [0]),
            ("delays", [1, 2, 3]),
            ("delays", [[1], 2]),
            ("delays", [True, 0]),
            ("delays", [1, None]),
            ("delays", [1, 0.0]),
            ("delays", [19, 0]),
            ("delays", [0, -19]),
            ("upshifts", None),
            ("upshifts", [1, 1]),
            ("upshifts", [2, 1]),
            ("upshifts", [True]),
        ):
            data = copy.deepcopy(GT)
            data[k][key] = value
            yield json.dumps(data).encode(), 0, False
        for j, value in enumerate(row["delays"]):
            for invalid in (f"{value}.0", f"{value}e0"):
                yield token(k, "delays", invalid, j), 0, False
            yield token(k, "delays", str(value + 1 if value < 18 else 17), j), 0, True
        if row["delays"][0] != row["delays"][1]:
            yield token(k, "delays", json.dumps(row["delays"][::-1])), 0, True
        yield token(k, "upshifts", "[]" if row["upshifts"] else "[0]"), 0, True
        yield from boundaries(k, "start", row["start"], "0.08")
        for j, value in enumerate(row["upshifts"]):
            yield from boundaries(k, "upshifts", value, "0.15", j)
    for raw in ("[-18,18]", "[0,0]", "[18,18]"):
        yield token(0, "delays", raw), int(json.loads(raw) == GT[0]["delays"]), True
    yield token(0, "upshifts", "[5.672333333333333]"), 0, False
    yield token(0, "upshifts", "[5.67233333333333299999999999999999999]"), 0, True
    for i, j in itertools.combinations(range(len(GT)), 2):
        data = copy.deepcopy(GT)
        data[i]["audio"], data[j]["audio"] = data[j]["audio"], data[i]["audio"]
        yield json.dumps(data).encode(), 0, True


def main():
    with tempfile.TemporaryDirectory() as folder:
        w = Path(folder)
        env = dict(os.environ, VLE_WORKSPACE_DIR=folder, VLE_LOG_DIR=folder)
        for n, (payload, expected, valid) in enumerate(challenges(), 1):
            for name in ["answer.json", "reward.txt", "report.json"]:
                (w / name).unlink(missing_ok=True)
            if payload is not None:
                (w / "answer.json").write_bytes(payload)
            subprocess.run(
                ["bash", ROOT / "tests/test.sh"], env=env, timeout=5, check=True
            )
            assert (w / "reward.txt").read_text() == f"{expected}\n", n
            report = json.loads((w / "report.json").read_bytes())
            assert report["reward"] == expected and report["valid_format"] is valid, n
            assert report["total_points"] == len(GT), n
            if valid:
                assert report["correct_points"] == sum(
                    r["correct"] for r in report["items"].values()
                ), n
                assert report["continuous_score"] == report["correct_points"] / len(
                    GT
                ), n
        print(n, "checks passed")


if __name__ == "__main__":
    main()
