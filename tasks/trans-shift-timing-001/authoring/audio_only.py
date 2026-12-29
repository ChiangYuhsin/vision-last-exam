"""Ablate vision. Run from authoring/ with the task's pinned packages.

Optional argument: path to the task root. Only engine.wav is opened as media.
The oracle's audio functions give the attack its own separated tracks. The
grader is imported only after prediction. The second score table gives away
the entire audio permutation but no individual delays, times or counts.
"""

import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io.wavfile import read

ROOT = (
    Path(sys.argv[1]).resolve() if sys.argv[1:] else Path(__file__).resolve().parents[1]
)
ASSETS = ROOT / "environment/assets"
N = 14
FPS = 60000 / 1001
START = np.arange(121) / FPS
LENGTH = 220 / FPS
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def no_media():
    text = (ROOT / "instruction.md").read_bytes()
    order = list(range(1, N + 1))

    def rows():
        return [dict(audio=i, delays=[0, 0], start=1.001, upshifts=[]) for i in order]

    prompt = rows()
    sidecars = sorted(
        p for p in ASSETS.rglob("*") if p.suffix.lower() in {".json", ".txt", ".csv"}
    )
    print("sidecars", len(sidecars))
    seed = hashlib.sha256(text + b"".join(p.read_bytes() for p in sidecars)).digest()
    random.Random(seed).shuffle(order)
    return {"prompt": prompt, "metadata": rows()}


def scan(wave):
    t, f, q, margin, ok = d.engine(wave / 32768)
    inside = (t >= START[:, None]) & (t < START[:, None] + LENGTH)
    x = wave[: len(t) * 480]
    x = np.pad(x, (0, len(t) * 480 - len(x))).reshape(len(t), 480)
    rms = np.sqrt(np.mean(x * x, axis=1))
    zcr = np.mean(np.diff(np.signbit(x), axis=1), axis=1)
    edge = np.minimum(abs(t - START[:, None]), abs(t - START[:, None] - LENGTH)) < 0.04
    features = {}
    alias = abs((2 * f + FPS / 2) % FPS - FPS / 2)
    for name, track in dict(
        rms=rms,
        peak=np.max(abs(x), axis=1),
        zcr=zcr,
        pitch=f,
        change=abs(np.gradient(f)),
        quality=q,
        margin=margin,
        alias=alias * ok,
    ).items():
        features[name] = inside @ track / inside.sum(1)
        features["edge_" + name] = edge @ track / edge.sum(1)
    events = d.shifts(t, f, q, ok)
    for direction in ("up", "down"):
        features[direction] = sum(
            (
                e["score"]
                * np.maximum(0, 1 - abs(e["time"] - START - LENGTH / 2) / (LENGTH / 2))
                for e in events
                if e["direction"] == direction
            ),
            start=np.zeros(len(START)),
        )
    return features, [e["time"] for e in events if e["direction"] == "up"]


def guesses():
    rate, pcm = read(ASSETS / "engine.wav")
    assert rate == 24000 and pcm.shape == (N * 136136, 3)
    delays, waves = d.unpack(pcm.reshape(N, 136136, 3))
    scans = [scan(s) for block in waves for s in block]
    # Cross each best-lag rule with fixed delay ranks, periodic source
    # positions, absolute delay extrema and the rule's own winning source.
    order = np.arange(N)
    policies = {f"rank{r}": np.full(N, r) for r in range(3)}
    policies.update(
        {
            f"cycle{step},{r}": (step * order + r) % 3
            for step in (-1, 1)
            for r in range(3)
        }
    )
    policies.update(
        nearest=np.linalg.norm(delays, axis=2).argmin(1),
        farthest=np.linalg.norm(delays, axis=2).argmax(1),
    )

    def make(src, lag):
        rows = []
        for i, j, k in zip(order, src, lag):
            s = round(float(START[k]), 7)
            ev = [round(h, 6) for h in scans[i * 3 + j][1] if s <= h < s + LENGTH]
            rows.append(
                dict(
                    audio=int(i) + 1, delays=delays[i, j].tolist(), start=s, upshifts=ev
                )
            )
        return rows

    out = {}
    for name in scans[0][0]:
        scores = np.array([x[name] for x, _ in scans]).reshape(N, 3, -1)
        for sign in (1, -1):
            values = scores * sign
            best = values.max(2).argmax(1)
            lag = values.argmax(2)
            for rule, src in dict(policies, best=best).items():
                out[f"{name}/{sign}/{rule}"] = make(src, lag[order, src])
    return out


def main():
    baseline = no_media()
    audio = guesses()
    sys.path.insert(0, str(ROOT / "tests"))
    import evaluate

    truth = evaluate.read(ROOT / "tests/gt.json")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "answer.json"

        def score(rows):
            path.write_text(json.dumps(rows, allow_nan=False))
            r = evaluate.grade(evaluate.read(path), truth)
            return [
                r[k]
                for k in (
                    "correct_pairs",
                    "correct_sources",
                    "correct_starts",
                    "correct_points",
                    "reward",
                )
            ]

        print("pairs, pairs+delay, pairs+start, complete, reward")
        for name, rows in baseline.items():
            print(name, score(rows))
        for tag, perm in [
            ("audio, identity order", range(N)),
            ("supplied pairing", [r["audio"] - 1 for r in truth]),
        ]:
            results = np.array(
                [score([rows[i] for i in perm]) for rows in audio.values()]
            )
            print(
                tag,
                len(results),
                "median",
                np.median(results, axis=0),
                "column maxima",
                results.max(0),
            )
            print("best complete-row rule", list(audio)[results[:, 3].argmax()])
            assert not results[:, -1].any()


if __name__ == "__main__":
    main()
