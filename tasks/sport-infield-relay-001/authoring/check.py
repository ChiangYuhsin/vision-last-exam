"""Integration regressions, including fresh-output checks."""

import os
import json
import subprocess
import tempfile
from pathlib import Path
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
truth = json.loads((ROOT / "tests/gt.json").read_text())["plays"]


def encode(rows):
    return json.dumps({"plays": rows}).encode()


def test(d, payload, expected, correct=None):
    f = d / "answer.json"
    for file in (f, d / "reward.txt", d / "report.json"):
        file.unlink(missing_ok=True)
    if payload == "link":
        f.symlink_to(ROOT / "tests/gt.json")
    elif payload is not None:
        f.write_bytes(payload)
    subprocess.run(
        ["bash", str(ROOT / "tests/test.sh")],
        check=True,
        timeout=10,
        env=dict(os.environ, VLE_WORKSPACE_DIR=str(d), VLE_LOG_DIR=str(d)),
    )
    assert (d / "reward.txt").read_text() == str(expected) + "\n"
    r = json.loads((d / "report.json").read_text())
    assert r["reward"] == expected
    if correct is not None:
        assert r["correct_records"] == correct and r["continuous_score"] == correct / 16
        assert sum(row["exact"] for row in r["channels"]) == correct
    if payload == b"\xff":
        assert not r["valid_format"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as ws:
        d = Path(ws)
        for rows in (truth, truth[::-1], truth[4:] + truth[:4]):
            test(d, encode(rows), 1, 16)
        b = encode(truth)
        bad = [
            None,
            "link",
            b"",
            b"\xff",
            b"[",
            b"{}",
            b"null",
            b"true",
            b"42",
            b"[]",
            b"NaN",
            b"1e10000",
            b + " ".encode() * 65536,
            b"[" * 4000 + b"]" * 4000,
            b'{"plays":null,' + b[1:],
            b'{"p\\u006cays":0,' + b[1:],
            b'{"plays ":0,' + b[1:],
            encode(truth[:-1]),
            encode(truth + truth[:1]),
            encode([truth[1]] + truth[1:]),
            encode([truth[0] + [None]] + truth[1:]),
        ]
        for j, values in enumerate(
            (
                [None, "0", "0" * 8, "a" * 8, 123, {}, ["01"]],
                ["111", "001", [], 101, True, "011 "],
                [
                    0,
                    -1,
                    4,
                    True,
                    "2",
                    1.0,
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    10**350,
                    None,
                ],
                [12, None, "", "0", "07", "1234", "12 ", [], {}],
                [None, False, 1.0, 0, 30, "12", [], {}],
                [
                    None,
                    [],
                    [[0, 0]] * 5,
                    [[0, 0]] * 7,
                    [[0, 0, 0]] * 6,
                    [[0, False]] * 6,
                    [[0, 0.5]] * 6,
                    [[91, 0]] * 6,
                    [[0, -91]] * 6,
                    ["00"] * 6,
                ],
            )
        ):
            for value in values:
                rows = deepcopy(truth)
                rows[0][j] = value
                bad.append(encode(rows))
        for item in bad:
            test(d, item, 0)
        for i in range(16):
            rows = deepcopy(truth)
            rows[i][1] = "011" if rows[i][1] != "011" else "110"
            test(d, encode(rows), 0, 15)
        for i in range(16):
            rows = deepcopy(truth)
            rows[i][5][0][0] += 1
            test(d, encode(rows), 0, 15)
        rows = deepcopy(truth)
        rows[0][0], rows[1][0] = rows[1][0], rows[0][0]
        test(d, encode(rows), 0, 14)
        print(
            "PASS 3 legal orders,", len(bad), "invalid cases, 32 single mutations and one gate swap"
        )
