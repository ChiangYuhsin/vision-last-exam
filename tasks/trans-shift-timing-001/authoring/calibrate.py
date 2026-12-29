"""Measure acoustic versus display timing outside target audio intervals."""

import csv
import json
from pathlib import Path
import sys
import av
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solution"))
import decode as d  # noqa: E402


def main(path):
    cfg = json.loads((HERE / "segments.json").read_text())
    starts = sorted(
        round(336 + k * 800.8) - cfg["lead_samples"][str(k)] for k in cfg["video"]
    )
    assert min(np.diff(starts)) >= 272272
    with av.open(path) as src:
        frames = list(src.decode(audio=0))
        assert frames[0].time == 0
        mono = np.hstack([f.to_ndarray() for f in frames]).mean(0)
    with (HERE / "calibration.csv").open() as source:
        rows = list(csv.DictReader(source))
    errors = []
    eligible = 0
    all_starts = [
        s for block in json.loads((HERE / "routing.json").read_text()) for s, _ in block
    ]
    separate = []
    for row in rows:
        old, new = int(row["old_frame"]), int(row["new_frame"])
        ts = 0.007 + (old + new) * 0.5 / d.fps
        begin = round((ts - 0.75) * 48000)
        if not all(begin + 72000 <= i - 96 or begin >= i + 272272 + 96 for i in starts):
            print(old, "overlaps target, excluded")
            continue
        eligible += 1
        t, f, q, _, ok = d.engine(mono[begin : begin + 72000])
        candidates = [
            e["time"] + begin / 48000 - ts
            for e in d.shifts(t, f, q, ok)
            if e["direction"] == "up"
        ]
        err = min(candidates, key=abs, default=None)
        if err is not None:
            errors.append(abs(err))
            if all(
                begin + 72000 <= s - 96 or begin >= s + 272272 + 96 for s in all_starts
            ):
                separate.append(abs(err))
        print(old, round(err, 5) if err is not None else "no detection")
    print("detected", len(errors), "/", eligible, "max deviation", max(errors))
    print("Outside all audio", len(separate), "max deviation", max(separate))


if __name__ == "__main__":
    main(sys.argv[1])
