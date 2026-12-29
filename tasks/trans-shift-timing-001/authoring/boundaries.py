"""Run additional endpoint and exhaustive two-delay checks against a task root."""

import json
from decimal import Decimal, localcontext
from pathlib import Path
import sys
import tempfile

root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root / "tests"), str(root / "authoring")]
import regression as tests  # noqa: E402
import evaluate as ev  # noqa: E402

gt = ev.read(root / "tests/gt.json")
with tempfile.TemporaryDirectory() as d:
    x = Path(d) / "answer.json"
    n = 0
    for k, row in enumerate(gt):
        events = [("start", None, row["start"], "0.08")] + [
            ("upshifts", i, t, "0.15") for i, t in enumerate(row["upshifts"])
        ]
        for field, index, y, tol in events:
            for direction in (-1, 1):
                for places in (60, 120, 4096, 50000):
                    with localcontext() as ctx:
                        ctx.prec = places + 24
                        v = (
                            y
                            + direction * Decimal(tol)
                            + Decimal(direction).scaleb(-places)
                        )
                    x.write_bytes(tests.token(k, field, str(v), index))
                    try:
                        assert ev.grade(ev.read(x), gt)["reward"] == 0
                    except ValueError:
                        assert field == "start" and not 0 <= v <= Decimal("2.002")
                    n += 1
    print(n, "extra strict endpoint probes passed through 50,000 places")
    n = 0
    for k, row in enumerate(gt):
        for a in range(-18, 19):
            for b in range(-18, 19):
                x.write_bytes(tests.token(k, "delays", json.dumps([a, b])))
                expected = int([a, b] == row["delays"])
                assert ev.grade(ev.read(x), gt)["reward"] == expected
                n += 1
    print(n, "ordered delay replacements passed")
