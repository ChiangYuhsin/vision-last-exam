"""Run the media-only decoder before opening the acquisition records."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import build
import sampling

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def read(p):
    return json.loads(p.read_text())


def normalized(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def verify(src):
    g, y, w = d.load(ROOT / "environment/assets")
    lab, diag, x, images = d.recover(g, y, w)
    order = np.array(diag["reference_ids"]) - 1
    cropped, margins = d.classify(x[:, :, 1600:-1600], order)
    rng = np.random.default_rng(821)
    noisy, other, _, _ = d.recover(
        g,
        y + rng.integers(-1, 2, size=y.shape),
        w + rng.integers(-1, 2, size=w.shape),
        seed=211,
    )
    # This is the first use of the labels and construction parameters.
    allocation = sampling.check(src)
    info = read(HERE / "captures.json")
    cfg = read(HERE / "settings.json")
    csvfile = src / "annotations/localisation.csv"
    assert (
        hashlib.sha256(csvfile.read_bytes()).hexdigest()
        == "a0d185b84ab65162cf65146792119e1d51ca0a089541693514739a6e2488470a"
    )
    with csvfile.open() as f:
        rows = list(csv.DictReader(f))
    ids = set()
    for rec in info["catalog"] + sum(info["banks"], []):
        (row,) = [
            r for r in rows if rec["source"].startswith("videos/" + r["video_id"] + "_")
        ]
        assert row["container_id"] == f"container_{rec['vessel']}"
        assert [
            row[k]
            for k in [
                "setting",
                "clean",
                "bg-noise",
                "water_temperature",
                "liquid",
                "flow_rate_appx",
            ]
        ] == ["vgg-mrcr", "yes", "no", "normal", "water_normal", "constant"]
        ids.add(row["video_id"])
    assert len(ids) == 70
    assert np.array_equal(g, np.stack([build.read(src, i) for i in info["catalog"]]))
    gal = [i["vessel"] for i in info["catalog"]]
    key = np.array(
        [[gal.index(i["vessel"]) + 1 for i in bank] for bank in info["banks"]]
    )
    assert np.array_equal(
        key[3:], np.array(list(read(ROOT / "tests/gt.json").values()))
    )
    assert np.array_equal(key[:3], order + 1)

    def correct(a):
        return int(np.sum(a == key[3:]))

    assert correct(lab) == correct(cropped) == correct(noisy) == 30
    assert np.all(np.bincount(key[3:].ravel())[1:] == 3)
    rng = np.random.default_rng(cfg["outputs"])
    delays = []
    for _ in range(6):
        delays.append(int(64 * rng.integers(5, 11)))
        build.matrix(rng)
    assert delays == [v["delay"] for v in diag["audio"]]
    rng = np.random.default_rng(cfg["seed"])
    build.matrix(rng)
    axes = (rng.permutation([0, 1] * 8)[::-1] + 2).tolist()
    assert axes == [i["axis"] for i in diag["stages"]]
    photos = []
    clean = []
    for i, bank in enumerate(info["banks"]):
        ims, a = zip(*(build.read(src, item) for item in bank))
        if i < 3:
            photos.append(ims)
        spectrum = np.fft.rfft(a)
        bands = spectrum[:, 600:18600].reshape(10, 15, 1200).copy()
        spectrum[:] = 0
        spectrum[:, 600:18600] = normalized(bands).reshape(10, -1)
        clean.append(np.fft.irfft(spectrum))
    cosine = abs(normalized(np.array(clean)) @ normalized(x).swapaxes(1, 2))
    err = images - np.array(photos)
    idx = key[3:] - 1
    color = np.stack([np.bincount(row, minlength=10) for row in idx], axis=1)
    for _ in range(10):
        if len(np.unique(color, axis=0)) == 10:
            break
        _, c = np.unique(color, axis=0, return_inverse=True)
        color = np.column_stack((c.reshape(-1), c.reshape(-1)[idx].T))
    assert len(np.unique(color, axis=0)) == 10
    return dict(
        acquisition_sessions=allocation,
        source_records=len(ids),
        reference_ids_correct=int(np.sum(key[:3] == order + 1)),
        stage_axes_correct=16,
        block_delays_correct=6,
        diagnostics=diag,
        portrait_rmse=float(np.mean(err**2) ** 0.5),
        minimum_portrait_cosine=float(
            (
                normalized((images - 128).reshape(30, -1))
                * normalized((np.array(photos, dtype=float) - 128).reshape(30, -1))
            )
            .sum(-1)
            .min()
        ),
        minimum_waveform_abs_cosine=float(np.diagonal(cosine, axis1=1, axis2=2).min()),
        largest_off_diagonal_waveform_abs_cosine=float(
            cosine[:, ~np.eye(10, dtype=bool)].max()
        ),
        points=correct(lab),
        independent_row_matches=correct(
            d.similarities(d.features(x), order).argmax(1).reshape(3, 10) + 1
        ),
        exact_source_matches=correct(d.classify(np.array(clean), order)[0]),
        trimmed_points=correct(cropped),
        trimmed_min_margin=float(margins.min()),
        perturbed_points=correct(noisy),
        perturbed_min_margin=other["minimum_margin"],
        distinct_station_signatures=len(np.unique(color, axis=0)),
        exchangeable_order_probability=math.prod(
            math.factorial(n) for n in Counter(idx.flat).values()
        )
        / math.factorial(30),
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
