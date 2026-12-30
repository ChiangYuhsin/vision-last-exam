"""Rank individual frames without fitting a joint exposure log."""

import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
assets = root / "environment/assets"
with av.open(str(assets / "line.mp4")) as f:
    ps = [(p.pts, p.size) for p in f.demux(video=0) if p.pts is not None]
with av.open(str(assets / "line.mp4")) as f:
    x = np.stack([a.to_ndarray(format="gray") for a in f.decode(video=0)]).astype("f")
y = np.array(Image.open(assets / "meter.png"), dtype=float).ravel()
z = x[:, 12:268, 82:258].reshape(len(x), -1)
q = np.abs(z - z.mean(0))
q -= q.mean(1)[:, None]
scores = {
    "uniform": -np.arange(512) % 14,
    "packet": np.array([s for _, s in sorted(ps)]),
    "mean": x.mean((1, 2)),
    "contrast": x.std((1, 2)),
    "motion": np.abs(np.diff(x, axis=0, prepend=x[:1])).mean((1, 2)),
    "from_first": np.abs(x - x[0]).mean((1, 2)),
    "single_image": (q @ (y - y.mean())) / np.linalg.norm(q, axis=1),
}
truth = {f for rows in json.loads((root / "tests/gt.json").read_text())["taps"] for f, *_ in rows}
for name, score in scores.items():
    selected = np.linspace(0, 511, 36, dtype=int) if name == "uniform" else np.argsort(score)[-36:]
    print(name, len(set(selected) & truth), "/36 frame IDs ignoring all other requirements")
