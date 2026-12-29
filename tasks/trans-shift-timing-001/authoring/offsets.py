"""Estimate start-time localization error for the same visual signals under new cuts."""

import sys
import json
from pathlib import Path
import numpy as np
import av
from build import combine

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solution"))
import decode as d  # noqa: E402


def main(path):
    config = json.loads((HERE / "segments.json").read_text())
    video, _ = d.load(HERE.parent / "environment/assets")
    with av.open(path) as src:
        mono = np.hstack([f.to_ndarray() for f in src.decode(audio=0)]).mean(0)
    table = json.loads((HERE / "routing.json").read_text())
    rng = np.random.default_rng(870)
    errors = []
    failures = 0
    for k, frames in zip(config["video"], video, strict=True):
        y = d.motion(d.shift(frames))[None]
        # Known pair for this calibration only. Search the entire offset range.
        for lead in rng.integers(0, 96097, 6):
            first = round(336 + 800.8 * k)
            mix = table[config["audio"].index(k)]
            original = first - config["lead_samples"][str(k)]
            target = dict(mix)[original]
            feeds = [(first - lead if i == original else i, delay) for i, delay in mix]
            ds, signals = d.separate(combine(mono, [feeds]))
            if sorted(ds.tolist()) != sorted(z[1] for z in mix):
                failures += 1
                if target not in ds.tolist():
                    continue
            samples = signals[ds.tolist().index(target)]
            tr = d.phase_track(samples)
            p = d.profile(y, [tr], np.arange(121) / d.fps + 0.020, (32, 48, 64, 96))
            where = d.gaussian_filter1d(p.mean(0)[1], 1.5, axis=-1).argmax(-1)
            errors.append(abs(where[0, 0] / d.fps - lead / 48000))
    print(
        "imperfect delay sets",
        failures,
        "estimated leads out of 84",
        len(errors),
        "quantiles",
        np.quantile(errors, [0.5, 0.90, 0.95, 1]),
        "within tolerance",
        int(np.sum(np.array(errors) <= 0.08)),
    )


if __name__ == "__main__":
    main(sys.argv[1])
