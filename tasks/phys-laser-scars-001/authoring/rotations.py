"""Check invariance to nuisance parameters in the final visual input."""

import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
import decode  # noqa: E402
import model  # noqa: E402

x, y = decode.read(root / "environment/assets")
cases = json.loads((root / "authoring/source.json").read_text())["cases"]
rng = np.random.default_rng(64663)
summary = []
for k in range(10):
    hits = paired = 0
    ratios = []
    for b, block in enumerate(x):
        before, after = rng.permutation(12), rng.permutation(12)
        a, z = (
            np.stack([np.rot90(piece[i], rng.integers(4)) for i in idx])
            for idx, piece in [(before, block[:12]), (after, block[12:])]
        )
        j, _, stats = model.solve_case(a, z)
        s = stats[:, 0]
        best = s.argmax()
        score = np.sort(s)
        ratios.append(score[-1] / score[-2])
        ci = cases[b]
        first, last = np.array(ci["first"])[before], np.array(ci["last"])[after[j]]
        hits += int(first[best] == last[best] == 0)
        paired += int((first == last).sum())
    summary.append((hits, paired, float(min(ratios))))
    print(k, summary[-1], flush=True)
print("Combined", np.sum(summary, axis=0)[:2], np.min(summary, axis=0)[-1])
