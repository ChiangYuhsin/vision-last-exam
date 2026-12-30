"""Vary only the optimizer's initialization. Require exact agreement with the logged events."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
import recover  # noqa: E402

raw, x, y = recover.load(root / "environment/assets")
state = recover.strokes(raw)
key = json.loads((root / "tests/gt.json").read_text())["taps"]
for seed in [0, 1, 2, 3]:
    with patch.object(np.random, "default_rng", return_value=np.random.default_rng(seed)):
        a = recover.invert(x, y, np.flatnonzero(state != "-"))
    rows = [[[i, *d, str(state[i])] for i, *d in lane] for lane in a]
    assert sorted(rows) == sorted(key)
    print("init", seed, "exact")
