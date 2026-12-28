"""Replay submitted JSON with the shipped verifier. No model access is needed."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
archive = root / "authoring/blind"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    files = [
        root / "instruction.md",
        *sorted((root / "environment/assets").glob("*.png")),
    ]
    assert len(files) == 84
    lines = "".join(f"{p.name} {sha(p)}\n" for p in files)
    return hashlib.sha256(lines.encode("ascii")).hexdigest()


def summarize(pred, truth):
    """Count consistently recovered windows without depending on tuple order."""

    def collect(data):
        groups, positions = {}, {}
        for key, rows in data.items():
            for view, x, y, h, v in rows:
                groups.setdefault(view, set()).add(key)
                positions[view] = x, y
        return groups, positions

    want, coords = collect(truth)
    have, found = collect(pred)
    common = set(want) & set(have)
    same = {i for i in common if have[i] == want[i]}
    same_groups = sum(
        {r[0] for r in pred[q]} == {r[0] for r in truth[q]} for q in truth
    )
    correct = sum(
        len({tuple(r) for r in pred[q]} & {tuple(r) for r in truth[q]}) for q in truth
    )
    return dict(
        shared_view_ids=len(common),
        matching_four_query_sets=len(
            set(map(frozenset, want.values())) & set(map(frozenset, have.values()))
        ),
        correct_view_with_all_four_queries=len(same),
        correct_view_with_all_four_queries_and_origin=sum(
            found[i] == coords[i] for i in same
        ),
        groups_with_all_three_views=same_groups,
        exact_records=correct,
    )


def run(name, meta):
    saved = archive / name
    answer = saved / "answer.json"
    digest = sha(answer) if answer.exists() else None
    assert meta["answer_sha256"] == digest
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        if digest:
            (workspace / "answer.json").write_bytes(answer.read_bytes())
        logs = Path(tmp) / "logs"
        env = dict(
            os.environ,
            VLE_PYTHON=sys.executable,
            VLE_WORKSPACE_DIR=str(workspace),
            VLE_LOG_DIR=str(logs),
        )
        subprocess.run(["bash", str(root / "tests/test.sh")], env=env, check=True)
        report = json.loads((logs / "report.json").read_text())
        assert report == json.loads((saved / "report.json").read_text())
        assert report["reward"] == meta["reward"]
        assert (logs / "reward.txt").read_bytes() == f"{report['reward']}\n".encode()
    if report["valid_format"]:
        stats = summarize(
            json.loads(answer.read_text()),
            json.loads((root / "tests/gt.json").read_text()),
        )
        assert stats["exact_records"] == report["correct_records"]
        assert stats == meta["window_diagnostics"]
        print(
            name,
            report["correct_records"],
            "records,",
            report["correct"],
            "groups,",
            "reward",
            report["reward"],
        )
    else:
        print(name, report.get("error", "invalid format"), "reward", report["reward"])


def check_stages(meta):
    """Verify intermediate differences separately from scored submissions."""
    folder = archive / "xhigh"
    turns = json.loads((folder / "rounds.json").read_text())
    steps = [t for t in turns if "python_exit" in t]
    assert len(turns) == meta["api_calls"] and len(steps) == meta["python_rounds"]
    assert all(s["verified_inputs"] == 83 for s in steps)
    assert sum(s["total_tokens"] for s in turns) == meta["api_total_tokens"]
    assert sum(s["inspected_images"] for s in steps) == meta["returned_images"]
    assert [s["python_exit"] for s in steps] == meta["python_exit_codes"]

    initial = json.loads((folder / "initial_candidates.json").read_text())
    final = json.loads((folder / "answer.json").read_text())
    truth = json.loads((root / "tests/gt.json").read_text())
    assert initial.keys() == final.keys() == truth.keys()
    metrics = summarize(initial, truth)
    exact = sum(sorted(initial[k]) == sorted(truth[k]) for k in truth)
    assert metrics["exact_records"] == 84 and exact == 21
    edits = {}
    for query in initial:
        assert len(initial[query]) == len(final[query]) == 3
        for a, b in zip(initial[query], final[query]):
            if a != b:
                assert a[2:] == b[2:]
                change = tuple(a[:2]), tuple(b[:2])
                edits.setdefault(change, []).append(query)
    assert len(edits) == 3 and all(len(items) == 4 for items in edits.values())
    print(
        "XHigh initial candidates (post hoc only)",
        metrics["exact_records"],
        "records,",
        exact,
        "groups",
    )
    for (old, new), queries in sorted(edits.items()):
        print("  (view, x)", old, "->", new, ", ".join(queries))


if __name__ == "__main__":
    manifest = json.loads((archive / "runs.json").read_text())
    assert manifest["input_sha256"] == fingerprint()
    assert manifest["verifier_sha256"] == sha(root / "tests/evaluate.py")
    assert manifest["ground_truth_sha256"] == sha(root / "tests/gt.json")
    for key, entry in manifest["trials"].items():
        run(key, entry)
    check_stages(manifest["trials"]["xhigh"])
