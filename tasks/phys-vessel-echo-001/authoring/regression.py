"""Exercise the installed verifier entry point in fresh temporary workspaces."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "tests"


def check(workspace, name, valid=False, points=0, runs=0):
    logs = workspace / "logs"
    reward = logs / "reward.txt"
    report = logs / "report.json"
    reward.unlink(missing_ok=True)
    report.unlink(missing_ok=True)
    subprocess.run(
        ["bash", str(TESTS / "test.sh")],
        env={
            **os.environ,
            "VLE_WORKSPACE_DIR": str(workspace),
            "VLE_LOG_DIR": str(logs),
            "VLE_PYTHON": sys.executable,
        },
        check=True,
        timeout=10,
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    expected = int(points == 30)
    assert reward.read_bytes() == f"{expected}\n".encode(), name
    assert result["reward"] == expected, name
    assert result["valid_format"] is valid, name
    assert result["correct_points"] == points, name
    assert result["correct_runs"] == runs, name
    assert result["accuracy"] == points / 30, name
    if valid:
        details = result["runs"].values()
        assert len(details) == 3, name
        assert sum(sum(r["matches"]) for r in details) == points, name
        assert sum(r["exact"] for r in details) == runs, name
    else:
        assert result["error"], name


def exercise(workspace):
    gt = TESTS / "gt.json"
    answer = workspace / "answer.json"
    data = gt.read_bytes()
    truth = json.loads(data)

    check(workspace, "missing")
    answer.symlink_to(gt)
    check(workspace, "symlink to correct answer")
    answer.unlink()
    answer.mkdir()
    check(workspace, "directory")
    answer.rmdir()
    os.mkfifo(answer)
    check(workspace, "pipe")
    answer.unlink()

    for name, payload in {
        "original": data,
        "key order": json.dumps(dict(reversed(truth.items()))).encode(),
        "size limit": data.ljust(65536),
        "escaped key": data.replace(b"run1", rb"run\u0031"),
    }.items():
        answer.write_bytes(payload)
        check(workspace, name, True, 30, 3)

    for key, values in truth.items():
        for i, value in enumerate(values):
            changed = values.copy()
            changed[i] = value % 10 + 1
            answer.write_text(json.dumps({**truth, key: changed}), encoding="utf-8")
            check(workspace, f"{key}[{i}]", True, 29, 2)

    # Use a position where Python's True == 1 could hide a type error.
    key, idx = next((k, v.index(1)) for k, v in truth.items() if 1 in v)
    sentinel = truth[key].copy()
    sentinel[idx] = "probe"
    template = json.dumps({**truth, key: sentinel}).encode()
    invalid = {
        "empty": b"",
        "truncated": data[:10],
        "trailing data": data + b"{}",
        "UTF-16": data.decode().encode("utf-16"),
        "bad UTF-8": data + b"\xff",
        "oversize": data.ljust(65537),
        "null": b"null",
        "list": b"[]",
        "scalar": b"1",
        "nested": b"[" * 5000 + b"]" * 5000,
        "missing key": b"{}",
        "extra key": b'{"x": 1,' + data[1:],
        "duplicate key": b'{"run1": [],' + data[1:],
        "escaped duplicate": rb'{"run\u0031": [],' + data[1:],
        "short": json.dumps({**truth, key: truth[key][:-1]}).encode(),
        "long": json.dumps({**truth, key: truth[key] + [1]}).encode(),
        "not list": json.dumps({**truth, key: "1234567890"}).encode(),
    }
    for token in (
        "true",
        "false",
        "0",
        "-1",
        "11",
        "1.0",
        "1e0",
        "1e9999",
        "NaN",
        "Infinity",
        "-Infinity",
        "null",
        '"1"',
        "[]",
        "{}",
        "9" * 5000,
    ):
        invalid[f"token {token[:10]}"] = template.replace(b'"probe"', token.encode())
    for name, payload in invalid.items():
        answer.write_bytes(payload)
        check(workspace, name)
    print(f"PASS: 4 file types, 4 exact, 30 near misses, {len(invalid)} malformed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
