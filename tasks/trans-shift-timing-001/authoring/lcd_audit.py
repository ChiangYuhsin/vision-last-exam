"""Check the LCD timing ledger independently of segments.json and the oracle.

Run from the task root with python authoring/lcd_audit.py .
Optional --sheet /tmp/edges.png writes video rows in release order. Compare
with display.png from build.py. Digit interpretation still needs inspection.
"""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

STEP = Fraction(1001, 60000)
SAMPLE = Fraction(1, 48000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reconstruct(rows, routes):
    """Identify the unique routed interval containing each full 220-frame window."""
    for video, row in enumerate(rows, 1):
        start = int(row["first_frame_0based"])
        assert video == int(row["video"])
        assert int(row["last_frame_inclusive"]) == start + 219
        first = round((Fraction(7, 1000) + start * STEP) / SAMPLE)
        (match,) = [
            (block, delay, first - origin)
            for block, feeds in enumerate(routes, 1)
            for origin, delay in feeds
            if origin <= first and first + 176176 <= origin + 272272
        ]
        block, delay, lead = match
        times = []
        for bracket in filter(None, row["up_last_old_to_first_new"].split("|")):
            old, new = map(int, bracket.split("-"))
            assert start <= old < new < start + 220
            midpoint = Fraction(old + new, 2)
            times.append(lead * SAMPLE + (midpoint - start) * STEP)
        assert len(times) == int(row["upshifts"])
        yield dict(audio=block, delays=delay, start=lead * SAMPLE, upshifts=times)


def audit(root):
    with (root / "authoring/display.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    reconstructed = list(reconstruct(rows, read(root / "authoring/routing.json")))
    truth = read(root / "tests/gt.json")
    assert len(reconstructed) == len(truth) == 14
    assert sorted(r["audio"] for r in reconstructed) == list(range(1, 15))
    assert sum(len(r["upshifts"]) for r in reconstructed) == 9
    for row, ref in zip(reconstructed, truth, strict=True):
        assert row["audio"] == ref["audio"] and row["delays"] == ref["delays"]
        for field in ("start", "upshifts"):
            a, b = row[field], ref[field]
            if field == "start":
                a, b = [a], [b]
            assert all(abs(float(x) - y) < 1e-8 for x, y in zip(a, b, strict=True))

    print("14 routes, delays and starts verified. Nine LCD midpoints agree.")
    for run in ("high1", "xhigh1"):
        folder = root / "authoring/blind" / run
        if (
            not (folder / "report.json").exists()
            or not read(folder / "report.json")["valid_format"]
        ):
            print(run, "no valid graded output")
            continue
        answer = read(folder / "answer.json")
        print(
            run,
            "video, event, reference s, signed error ms, best abs ms +/-1 and +/-2 frames",
        )
        for i, (pred, ref) in enumerate(zip(answer, reconstructed, strict=True), 1):
            if pred["audio"] != ref["audio"] or pred["delays"] != ref["delays"]:
                print(i, "different source")
                continue
            if len(pred["upshifts"]) != len(ref["upshifts"]):
                print(
                    i,
                    "count mismatch",
                    len(pred["upshifts"]),
                    "vs",
                    len(ref["upshifts"]),
                )
                continue
            for j, (x, t) in enumerate(zip(pred["upshifts"], ref["upshifts"]), 1):
                err = Fraction(str(x)) - t
                # Let each event move independently in the prediction's favor.
                lower = [float(max(0, abs(err) - n * STEP)) * 1000 for n in (1, 2)]
                print(
                    i,
                    j,
                    f"{float(t):.8f}",
                    f"{float(err) * 1000:+.3f}",
                    f"{lower[0]:.3f}",
                    f"{lower[1]:.3f}",
                )


def sheet(root, output):
    import av
    import numpy as np
    from PIL import Image

    with av.open(str(root / "environment/assets/mount.avi")) as src:
        frames = np.stack([f.to_ndarray(format="gray") for f in src.decode(video=0)])
    clips = frames.reshape(14, 220, 120, 128)
    Image.fromarray(
        np.vstack([np.hstack(c[[0, 1, 109, 110, 218, 219]]) for c in clips])
    ).save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    audit(args.root)
    if args.sheet:
        sheet(args.root, args.sheet)
