"""Metadata, intensity and single-sheet attacks. Key used only for scoring."""

from pathlib import Path
from collections import Counter
import json
import struct
import math
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT / "environment/assets"


def attacks():
    # Balanced schedule, independent of the released one. Adjacent pairs
    # are two separate orbits of the eight-cycle.
    base = np.eye(8, dtype=int)
    g = np.stack([np.roll(base[0] + base[1] + base[k], j) for k in (2, 4) for j in range(8)])

    def guess(x):
        return [
            [
                "".join(map(str, q)),
                "110",
                2,
                "64",
                12,
                [[0, -3], [0, -69], [64, 6], [32, 46], [-64, 6], [-32, 46]],
            ]
            for q in x
        ]

    yield "prompt only", guess(g)
    sizes = []
    for p in sorted(WS.glob("*.png")):
        data = p.read_bytes()
        pos = 8
        while pos < len(data):
            n, tag = struct.unpack(">I4s", data[pos : pos + 8])
            assert tag in (b"IHDR", b"IDAT", b"IEND")
            pos += n + 12
        assert pos == len(data)
        if p.name != "point.png":
            sizes.append(len(data))
    yield "PNG bytes", guess(g[:, np.argsort(np.bincount(np.arange(35) % 8, weights=sizes))])
    sheets = np.stack([np.array(Image.open(WS / f"{i:02d}.png"), float) for i in range(35)])
    pix = sheets.reshape(35, 2, 2, 16, 4, 16).transpose(0, 1, 2, 4, 3, 5).reshape(35, 2, 8, -1)
    for title, rank in [
        ("mean", pix.mean((0, 1, 3))),
        ("variance", pix.var((0, 1, 3))),
        ("first", pix[0].mean((0, 2))),
        ("last", pix[-1].mean((0, 2))),
    ]:
        yield title, guess(g[:, np.argsort(rank)])
    # Correlate PSF templates for individual lead locations.
    p = np.array(Image.open(WS / "point.png"), float)
    L = np.stack(
        [
            p[96 + y : 192 + y : 6, 96 - x : 192 - x : 6].ravel()
            for x, y in [(52, 8), (-8, 52), (-52, -8)]
        ]
    )
    for name, img in [("opening", pix[0].mean(0)), ("mean image", pix.mean((0, 1)))]:
        fit = (img - img.mean(1, keepdims=True)) @ (L - L.mean(1, keepdims=True)).T
        rows = guess(g)
        for q, r in zip(g, rows):
            blank = (q @ fit).argmin()
            r[1] = "".join("0" if j == blank else "1" for j in range(3))
        yield name + " correlation", rows


if __name__ == "__main__":
    predictions = list(attacks())
    truth = json.loads((ROOT / "tests/gt.json").read_text())["plays"]
    assert len(set(tuple(r[1:4]) for r in truth)) == 16
    for name, rows in predictions:
        assert len(set(r[0] for r in rows)) == 16
        assert all(col.count("1") == 6 for col in zip(*(r[0] for r in rows)))
        correct = sum(r in truth for r in rows)
        codes = sum(r[0] in [v[0] for v in truth] for r in rows)
        core = sum(r[:4] in [v[:4] for v in truth] for r in rows)
        print(
            name,
            "gates",
            codes,
            "sports and gate",
            core,
            "exact records",
            correct,
            "reward",
            int(correct == 16),
        )
        assert correct < 16
    print(
        "Even given both unordered inventories, random pairing probability", 1 / math.factorial(16)
    )
    print(
        "Most common exact sports tuple frequency",
        max(Counter(tuple(r[1:4]) for r in truth).values()),
    )
