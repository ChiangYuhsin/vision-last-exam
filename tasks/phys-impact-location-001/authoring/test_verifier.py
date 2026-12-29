"""Exercise the real verifier against an independent temporary answer key."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def main():
    source = Path(__file__).resolve().parents[1] / "tests"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tests, logs, workspace = root / "tests", root / "logs", root / "workspace"
        tests.mkdir()
        workspace.mkdir()
        for name in ("test.sh", "evaluate.py"):
            shutil.copyfile(source / name, tests / name)
        # Deliberately unbalanced down each column. Only row counts matter.
        loads = [[0, 1, 2, 3] * 4 for _ in range(60)]
        groups = [[j * 156 + (i * 5 + j) % 156 for j in range(4)] for i in range(13)]
        good = encode([loads, groups])
        (tests / "gt.json").write_bytes(good)
        answer = workspace / "answer.json"
        reward = logs / "reward.txt"
        report = logs / "report.json"
        env = dict(
            os.environ,
            VLE_PYTHON=sys.executable,
            VLE_WORKSPACE_DIR=str(workspace),
            VLE_LOG_DIR=str(logs),
        )
        count = 0

        def check(name, *, score=0, valid=False):
            nonlocal count
            for path in (reward, report):
                path.unlink(missing_ok=True)
            subprocess.run(
                ["bash", str(tests / "test.sh")],
                check=True,
                cwd=workspace,
                env=env,
                timeout=10,
            )
            data = json.loads(report.read_text(encoding="utf-8"))
            assert reward.read_bytes() == f"{score}\n".encode(), name
            assert data["reward"] == score and data["total"] == 1012, name
            assert data["valid_format"] is valid, name
            assert data["loads"]["total"] == 960 and data["groups"]["total"] == 52
            count += 1
            return data

        check("absent")
        answer.mkdir()
        check("directory")
        answer.rmdir()
        os.mkfifo(answer)
        check("fifo")
        answer.unlink()
        answer.symlink_to(tests / "gt.json")
        check("symlink")
        answer.unlink()
        for blob in (
            good,
            good.ljust(65536),
            json.dumps([loads, groups], indent=2).encode(),
        ):
            answer.write_bytes(blob)
            data = check("exact", score=1, valid=True)
            assert data["correct"] == 1012 and data["exact_rows"] == 73
            assert data["mae"] == 0 and data["accuracy"] == 1
            assert (
                data["loads"]["exact_rows"] == 60 and data["groups"]["exact_rows"] == 13
            )

        for a, b in ((1, 0), (0, 1), (1, 1)):
            left, right = json.loads(good)
            if a:
                row = left[-1]
                row[0], row[15] = row[15], row[0]
            if b:
                right[0][3], right[1][3] = right[1][3], right[0][3]
            answer.write_bytes(encode([left, right]))
            data = check("incorrect cells", valid=True)
            assert data["correct"] == 1012 - 2 * (a + b)
            assert data["accuracy"] == data["correct"] / 1012
            assert data["exact_rows"] == 73 - a - 2 * b
            assert data["mae"] == (6 * a + 10 * b) / 1012
            lpart, gpart = data["loads"], data["groups"]
            assert lpart["wrong_rows"] == [59] * a and gpart["wrong_rows"] == [0, 1] * b
            assert lpart["correct"] == 960 - 2 * a and gpart["correct"] == 52 - 2 * b
            assert lpart["mae"] == 6 * a / 960 and gpart["mae"] == 10 * b / 52
            assert lpart["deltas"][59] == [3 * a] + [0] * 14 + [-3 * a]
            assert gpart["deltas"][0][3] == 5 * b and gpart["deltas"][1][3] == -5 * b

        invalid = [
            b"",
            b"null",
            b"{}",
            b"[]",
            b'{"x":0,"x":1}',
            b"\xff",
            good[:-1],
            good + b"[]",
            b"\xef\xbb\xbf" + good,
            good.ljust(65537),
            good.decode().encode("utf-16"),
            b"[" * 5000 + b"]" * 5000,
            encode([loads]),
            encode([loads, groups, 0]),
            encode([groups, loads]),
            good.replace(b"1", b"true", 1),
        ]
        for k, matrix in enumerate((loads, groups)):
            for rows in (
                matrix[:-1],
                matrix + [matrix[0]],
                [None] + matrix[1:],
                [matrix[0][:-1]] + matrix[1:],
                [matrix[0] + [0]] + matrix[1:],
            ):
                pair = [loads, groups]
                pair[k] = rows
                invalid.append(encode(pair))
        for token in (
            b"false",
            b"null",
            b'"0"',
            b"-0",
            b"-1",
            b"0.0",
            b"0e0",
            b"1e500",
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b"4",
            b"9" * 5000,
            b'"\\ud800"',
            b"1",
            b"[0]",
            b'{"a":1,"a":0}',
        ):
            invalid.append(good.replace(b"0", token, 1))
            if token in (b"1", b"4"):
                continue  # Both are legitimate unused first-band IDs.
            invalid.append(
                encode([loads])[:-1]
                + b","
                + encode(groups).replace(b"0", token, 1)
                + b"]"
            )
        for j in range(4):
            for value in (groups[1][j], 156 * j - 1, 156 * (j + 1)):
                right = json.loads(encode(groups))
                right[0][j] = value
                invalid.append(encode([loads, right]))
        invalid.append(encode([loads, [row[::-1] for row in groups]]))
        for i, blob in enumerate(invalid, start=1):
            answer.write_bytes(blob)
            data = check(f"malformed case {i}")
            assert data["error"] and data["mae"] is None
        print(f"PASS {count} verifier cases")


if __name__ == "__main__":
    main()
