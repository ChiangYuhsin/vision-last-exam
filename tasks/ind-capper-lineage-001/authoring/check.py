"""Positive and negative integration cases for the verifier."""

import itertools
import json
import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

root = Path(__file__).resolve().parents[1]
truth = json.loads((root / "tests/gt.json").read_text())["taps"]


def dump(a):
    return json.dumps({"taps": a}).encode()


with tempfile.TemporaryDirectory() as w:
    d = Path(w)
    path = d / "answer.json"

    def trial(payload, expected):
        path.unlink(missing_ok=True)
        if payload is None:
            path.symlink_to(root / "tests/gt.json")
        else:
            path.write_bytes(payload)
        for name in ("reward.txt", "report.json"):
            (d / name).unlink(missing_ok=True)
        subprocess.run(
            ["bash", str(root / "tests/test.sh")],
            env=dict(os.environ, VLE_WORKSPACE_DIR=w, VLE_LOG_DIR=w),
            check=True,
            timeout=10,
        )
        assert (d / "reward.txt").read_text() == str(expected) + "\n"
        r = json.loads((d / "report.json").read_text())
        assert r["reward"] == expected
        return r

    for lanes in itertools.permutations(truth):
        trial(dump(lanes), 1)
    # A UnicodeDecodeError is a ValueError handled by grade().
    malformed = trial(b"\xff", 0)
    assert malformed["valid_format"] is False
    assert malformed["continuous_score"] == 0.0

    bad = [
        None,
        b"",
        b'{"taps":[],"taps":' + json.dumps(truth).encode() + b"}",
        b"[" * 5000 + b"]" * 5000,
        dump(truth) + b" " * 70000,
        b'{"taps": 1e9999}',
        dump(truth[:2]),
    ]
    for field, values in enumerate(
        [
            [True, 511.0, -1, 512, truth[1][0][0], float("nan"), float("inf")],
            [False, -4, 4, 0.0, None],
            [None, [], {}],
            [4],
            [-4],
            ["x", "A ", "", 1],
        ]
    ):
        for value in values:
            q = deepcopy(truth)
            q[0][0][field] = value
            bad.append(dump(q))
    for i in range(3):
        q = deepcopy(truth)
        if i == 0:
            q[0][0][5] = "A" if q[0][0][5] != "A" else "X"
        if i == 1:
            q[0][0][1] = -3 if q[0][0][1] != -3 else 3
        if i == 2:
            q[0][0], q[1][0] = q[1][0], q[0][0]
        bad.append(dump(q))
    for b in bad:
        trial(b, 0)
    print("PASS 6 tap permutations and", len(bad), "other negative cases and malformed UTF-8")
