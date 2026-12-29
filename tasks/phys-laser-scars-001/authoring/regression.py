"""Exercise the actual shell entrypoint, including valid but wrong permutations."""

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

tests = Path(__file__).resolve().parents[1] / "tests"
truth = json.loads((tests / "gt.json").read_text())
pairs = truth["pairs"]


def encode(rows):
    return json.dumps({"pairs": rows}).encode()


def run(folder):
    path = folder / "answer.json"
    count = 0

    def check(raw=None, points=None):
        nonlocal count
        if raw is not None:
            path.write_bytes(raw)
        for name in ("reward.txt", "report.json"):
            (folder / name).unlink(missing_ok=True)
        subprocess.run(
            ["bash", tests / "test.sh"],
            check=True,
            timeout=120,
            env=dict(
                os.environ,
                VLE_PYTHON=sys.executable,
                VLE_WORKSPACE_DIR=str(folder),
                VLE_LOG_DIR=str(folder),
            ),
        )
        report = json.loads((folder / "report.json").read_text())
        reward = int(points == 10)
        assert (folder / "reward.txt").read_bytes() == f"{reward}\n".encode()
        assert report["valid_format"] == (points is not None)
        assert report["correct_points"] == (points or 0)
        assert (
            report["reward"] == reward
            and report["continuous_score"] == (points or 0) / 10
        )
        count += 1

    check()
    for create in (
        lambda: path.symlink_to(tests / "gt.json"),
        lambda: os.mkfifo(path),
        path.mkdir,
    ):
        create()
        check()
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink()
    ok = encode(pairs)
    for raw in [
        b"",
        b"{",
        b"null",
        b"[]",
        b"{}",
        b"\xff",
        ok + b"X",
        ok.ljust(65537),
        b"[" * 4096 + b"]" * 4096,
        b'{"pairs":[],' + ok[1:],
        b'{"extra":0,' + ok[1:],
        encode(pairs[:-1]),
        encode(pairs + pairs[:1]),
        encode([pairs[1]] + pairs[1:]),
        encode([pairs[0][::-1]] + pairs[1:]),
        encode([[pairs[0][0], pairs[1][1]]] + pairs[1:]),
        encode([pairs[0] + [0]] + pairs[1:]),
    ]:
        check(raw)
    for token in (
        b"true",
        b"false",
        b"null",
        b"0",
        b"-1",
        b"241",
        b"1.0",
        b"1e2",
        b"1e999",
        b"NaN",
        b"Infinity",
        b"-Infinity",
        b'"1"',
        b"1" * 5000,
    ):
        check(ok.replace(str(pairs[0][0]).encode(), token, 1))
    check(ok, 10)
    check(ok.ljust(65536), 10)
    for i, j in combinations(range(10), 2):
        rows = pairs.copy()
        rows[i], rows[j] = rows[j], rows[i]
        check(encode(rows), 8)
    for i, row in enumerate(pairs):
        for axis, value in enumerate(row):
            start = 1 + 12 * ((value - 1) // 12)
            for v in range(start, start + 12):
                if v != value:
                    rows = [x.copy() for x in pairs]
                    rows[i][axis] = v
                    check(encode(rows), 9)
    print(count, "verifier cases passed")


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        run(Path(d))
