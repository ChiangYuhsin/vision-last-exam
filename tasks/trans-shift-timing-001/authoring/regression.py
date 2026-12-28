"""Probe the shipped shell entry point without modifying the task."""

import copy
import itertools
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = json.loads((ROOT / "tests/gt.json").read_text())
RAW = json.dumps(GT)


def challenges():
    yield RAW.encode(), 1
    for value in [
        None,
        b"",
        b"\xff",
        b"null",
        b"[{}]",
        b"{}",
        b" {",
        b"[]",
        b"[" * 4000 + b"]" * 4000,
        RAW.encode() + b" " * 65536,
    ]:
        yield value, 0
    for token in [
        "NaN",
        "-Infinity",
        "Infinity",
        "true",
        "null",
        '"2.46294167"',
        "-1",
        "1e99999999999999",
        "3.670333333333333",
        "2.312941669999999999999999999999",
        "2.612941670000000000000000000001",
        "5" * 5000,
    ]:
        yield RAW.replace("2.46294167", token, 1).encode(), 0
    for token in ["2.31294167", "2.61294167", "2.46", "2.46294167e0"]:
        yield RAW.replace("2.46294167", token, 1).encode(), 1
    for value in ["3.0", "3e0", "true", "null", '"3"', "15", "0", "1", '3,"audio":3']:
        yield RAW.replace('"audio": 10', '"audio": ' + value, 1).encode(), 0
    for start, result in [
        ("0.79845833", 1),
        ("0.95845833", 1),
        ("0.798458329999999999999999999", 0),
        ("0.958458330000000000000000001", 0),
        ("NaN", 0),
        ("1e523", 0),
        ('0,"start":0.87845833', 0),
    ]:
        yield RAW.replace("0.87845833", start, 1).encode(), result
    for k in range(13):
        for key in ["audio", "delay", "start", "upshifts"]:
            z = copy.deepcopy(GT)
            del z[k][key]
            yield json.dumps(z).encode(), 0
        for key, value in [
            ("time", 0),
            ("start", None),
            ("start", True),
            ("start", -1),
            ("start", 2.003),
            ("delay", True),
            ("delay", 1.0),
            ("delay", 19),
            ("delay", -19),
            ("delay", None),
            ("delay", 18),
            ("upshifts", None),
            ("upshifts", [1, 1]),
            ("upshifts", [2, 1]),
            ("upshifts", [0.1]),
        ]:
            z = copy.deepcopy(GT)
            z[k][key] = value
            yield json.dumps(z).encode(), 0
    for i, j in itertools.combinations(range(13), 2):
        z = copy.deepcopy(GT)
        z[i]["audio"], z[j]["audio"] = z[j]["audio"], z[i]["audio"]
        yield json.dumps(z).encode(), 0


def main():
    with tempfile.TemporaryDirectory() as folder:
        w = Path(folder)
        env = dict(os.environ, VLE_WORKSPACE_DIR=folder, VLE_LOG_DIR=folder)
        for n, (payload, expected) in enumerate(challenges(), 1):
            for name in ["answer.json", "reward.txt", "report.json"]:
                (w / name).unlink(missing_ok=True)
            if payload is not None:
                (w / "answer.json").write_bytes(payload)
            subprocess.run(
                ["bash", ROOT / "tests/test.sh"], env=env, timeout=5, check=True
            )
            assert (w / "reward.txt").read_text().strip() == str(expected), n
            assert json.loads((w / "report.json").read_text())["reward"] == expected, n
        print(n, "checks passed")


if __name__ == "__main__":
    main()
