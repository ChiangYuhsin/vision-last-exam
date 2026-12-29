"""A WAV-only prediction. Fix the guesses before reading any labels."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]


def predict(wav):
    rate, x = wavfile.read(wav)
    assert rate == 100000 and x.dtype == np.int32
    z = x.astype(np.int64).reshape(10, 29, 6000)
    p = abs(z[:, :, 600:1900]).max(axis=(1, 2))
    assert len(set(p)) == 10
    return {"pairs": [[24 * i + 1, 24 * i + 13] for i in np.argsort(-p).tolist()]}


def main():
    pred = predict(ROOT / "environment/assets/pressure.wav")
    with TemporaryDirectory() as tmp:
        ans, score, report = (Path(tmp) / n for n in ("answer", "score", "report"))
        ans.write_text(json.dumps(pred))
        subprocess.run(
            [
                sys.executable,
                "-I",
                ROOT / "tests/evaluate.py",
                ans,
                ROOT / "tests/gt.json",
                score,
                report,
            ],
            check=True,
        )
        result = json.loads(report.read_text())
        assert result["valid_format"]
        gt = json.loads((ROOT / "tests/gt.json").read_text())["pairs"]
        ranks = sum(
            (a - 1) // 24 == (b - 1) // 24 for (a, _), (b, _) in zip(pred["pairs"], gt)
        )
        print(
            json.dumps(
                dict(
                    prediction=pred,
                    correct_ranks=ranks,
                    correct_points=result["correct_points"],
                    reward=int(score.read_text()),
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
