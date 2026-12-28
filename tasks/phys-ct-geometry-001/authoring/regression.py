"""Exercise the actual verifier entry point with valid, malformed and near-miss answers."""

import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from itertools import permutations
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "tests"
GT = json.loads((TESTS / "gt.json").read_text())
VIEWS = set(range(1, 90, 2)) - {5, 45, 81}
USED = {r[0] for g in GT.values() for r in g}
UNUSED = min(VIEWS - USED)


def dump(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def malformed():
    raw = dump(GT)
    yield from (b"", b"null", b"{", b"{}", b"[]", b"\xff", b"[" * 2000 + b"]" * 2000)
    yield raw.ljust(65537)
    yield raw + b"garbage"
    yield raw.decode().encode("utf-16")
    yield dump({k: v for k, v in GT.items() if k != "q01"})
    for key in ("extra", "q01", " q01", "q01 ", "q0\\u0031"):
        yield ('{"' + key + '":').encode() + dump(GT["q01"]) + b"," + raw[1:]
    group = GT["q01"]
    for invalid in (None, {}, group[:2], group + group[:1]):
        yield dump(dict(GT, q01=invalid))
    for invalid in (None, {}, group[0][:-1], group[0] + [0]):
        yield dump(dict(GT, q01=[invalid] + group[1:]))
    bad = (
        (0, 2, 5, 45, 81, 90, 91, -1),
        (44, 78),
        (-1, 23),
        (-1, 2),
        (-1, 2),
    )
    for field, values in enumerate(bad):
        for value in values:
            obj = deepcopy(GT)
            obj["q01"][0][field] = value
            yield dump(obj)
    for token in (
        "true",
        "false",
        "null",
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "1.0",
        '"1"',
        "1" * 5000,
        "[]",
        "{}",
    ):
        obj = deepcopy(GT)
        obj["q01"][0][-1] = "MARK"
        yield dump(obj).replace(b'"MARK"', token.encode())


def exercise(directory):
    env = dict(
        os.environ,
        VLE_PYTHON=sys.executable,
        VLE_WORKSPACE_DIR=str(directory),
        VLE_LOG_DIR=str(directory),
    )
    answer = directory / "answer.json"
    reward = directory / "reward.txt"
    report = directory / "report.json"
    count = 0

    def check(payload=None, expected=0):
        nonlocal count
        if payload is not None:
            answer.write_bytes(payload)
        subprocess.run(
            ["bash", str(TESTS / "test.sh")], env=env, check=True, timeout=15
        )
        count += 1
        result = json.loads(report.read_text())
        assert reward.read_text() == f"{expected}\n" and result["reward"] == expected, (
            count
        )
        assert not (directory / "reward.json").exists()
        report.unlink()
        reward.unlink()
        return result

    check()
    answer.mkdir()
    check()
    answer.rmdir()
    answer.symlink_to(TESTS / "gt.json")
    check()
    answer.unlink()
    other_file = directory / "second_name"
    other_file.write_bytes(dump(GT))
    os.link(other_file, answer)
    check()
    answer.unlink()
    other_file.unlink()
    os.mkfifo(answer)
    check()
    answer.unlink()
    for payload in malformed():
        assert not check(payload)["valid_format"]
    raw = dump(GT)
    perfect = check(raw, 1)
    assert perfect["correct"] == 32 and perfect["correct_records"] == 96
    assert check(raw.ljust(65536), 1) == perfect
    for order in permutations(range(3)):
        shuffled = {k: [g[i] for i in order] for k, g in reversed(GT.items())}
        assert check(dump(shuffled), 1) == perfect

    obj = deepcopy(GT)
    obj["q01"][0] = obj["q01"][1]
    dup = check(dump(obj))
    assert dup["violations"]["repeated_view_in_group"] == ["q01"]
    assert dup["correct_records"] == 95 and dup["view_hits"] == 95

    # A complete group swap preserves all global constraints.
    obj = deepcopy(GT)
    other = next(k for k, g in obj.items() if sorted(g) != sorted(obj["q01"]))
    obj["q01"], obj[other] = obj[other], obj["q01"]
    swapped = check(dump(obj))
    assert swapped["valid_format"] and swapped["correct"] == 30

    # A sensor-wide substitution also preserves all global constraints.
    obj = deepcopy(GT)
    for g in obj.values():
        for record in g:
            if record[0] == min(USED):
                record[0] = UNUSED
    changed = check(dump(obj))
    assert changed["valid_format"] and changed["correct_records"] == 92

    # Swapping two orientations preserves the inventory but changes two records.
    obj = deepcopy(GT)
    source = min(USED)
    records = [r for g in obj.values() for r in g if r[0] == source]
    a, b = records[:2]
    a[3:], b[3:] = b[3:], a[3:]
    exchanged = check(dump(obj))
    assert exchanged["valid_format"] and exchanged["correct_records"] == 94

    # Two flips on each axis can still miss two of the four joint orientations.
    for record in records:
        record[4] = record[3]
    paired = check(dump(obj))
    assert paired["violations"] == {"wrong_orientations": [source]}
    assert paired["view_hits"] == 96 and not paired["valid_format"]

    for key, group in GT.items():
        for index, (view, x, y, h, v) in enumerate(group):
            variants = (
                UNUSED,
                x + 1 if x < 77 else 76,
                y + 1 if y < 22 else 21,
                1 - h,
                1 - v,
            )
            for field, value in enumerate(variants):
                obj = deepcopy(GT)
                obj[key][index][field] = value
                result = check(dump(obj))
                assert result["correct"] == 31 and result["continuous_score"] == 31 / 32
                assert (
                    result["correct_records"] == 95
                    and result["record_accuracy"] == 95 / 96
                )
                assert result["view_hits"] == 96 - (field == 0)
                assert not result["valid_format"]
                if field >= 3:
                    assert result["violations"] == {"wrong_orientations": [view]}
                assert result["field_hits"][("view", "x", "y", "h", "v")[field]] == 95
                if field in (1, 2):
                    assert result["violations"]["inconsistent_origin"] == [view]
                if field == 0:
                    assert result["violations"]["wrong_orientations"] == sorted(
                        [view, UNUSED]
                    )
                    assert result["violations"]["wrong_view_count"]
                    assert result["violations"]["wrong_multiplicity"] == sorted(
                        [view, UNUSED]
                    )
    print("Verifier cases passed", count)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
