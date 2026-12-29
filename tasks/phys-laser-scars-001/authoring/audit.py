"""Independent checks of what survives in the two public files."""

from pathlib import Path
import sys
import json
import av
import numpy as np
from scipy.ndimage import gaussian_filter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
import decode  # noqa: E402
import model  # noqa: E402


def observe(images, sound, scale=1.0, controls=False):
    rows = []
    for b, (imageset, records) in enumerate(zip(images, sound)):
        before, after = imageset[:12], imageset[12:]
        k, aligned, corr = model.pair_images(before, after)
        stats = np.stack([model.fit(x, after[i], scale) for i, x in zip(k, aligned)])
        score = stats[:, 0]
        i = int(score.argmax())
        vals = np.sort(score)
        record = dict(
            block=b + 1,
            first=i,
            last=int(k[i]),
            permutation=k.tolist(),
            min_match=float(corr.min()),
            ratio=float(vals[-1] / vals[-2]),
            distance=float(np.linalg.norm(stats[i, 3:5])),
            pressure=float(abs(records[:, 600:1900]).max() / 2**30),
        )
        if controls:
            f = model.intensity(np.array(aligned))
            later = model.intensity(after[k])
            R = model.R
            d = f - later

            def peak(w):
                return gaussian_filter(d, (0, w, w))[:, R < 13].max(1)

            # These controls even receive the oracle's texture matches and acoustic order.
            stats = dict(
                central_mean=d[:, R < 12].mean(1),
                central_sd=d[:, R < 14].std(1),
                relative_sd=d[:, R < 14].std(1) / d[:, (R > 17) & (R < 33)].std(1),
                blur2=peak(2),
                blur4=peak(4),
                blur6=peak(6),
                dimmest_after=-later[:, R < 10].mean(1),
                dimmest_core=-later[:, R < 6].mean(1),
                lowest_correlation=-corr,
                highest_correlation=corr,
                brightest_before=f[:, R < 10].mean(1),
            )
            record["choices"] = {key: int(z.argmax()) for key, z in stats.items()}
        rows.append(record)
    return rows


def audit():
    assets = root / "environment/assets"
    media = {}
    for p in assets.iterdir():
        raw = p.read_bytes()
        assert raw[:4] == b"RIFF" and int.from_bytes(raw[4:8], "little") == len(raw) - 8
        with av.open(str(p)) as f:
            assert not f.metadata
            (stream,) = f.streams
            assert not stream.metadata
            if stream.type == "audio":
                assert raw[12:16] == b"fmt " and raw[36:40] == b"data"
            else:
                assert not any(
                    s in raw[: raw.index(b"movi")] for s in (b"INFO", b"ISFT", b"INAM")
                )
            media[p.name] = dict(codec=stream.codec_context.name, bytes=len(raw))
    x, y = decode.read(assets)
    assert all(
        (np.bincount(z.ravel(), minlength=256) == 25).all()
        for z in x.reshape(-1, 80, 80)
    )
    rng = np.random.default_rng(1471)
    trials = {"base": observe(x, y, controls=True)}
    for w in [0.8, 0.9, 1.1, 1.2]:
        trials[str(w)] = observe(x, y, w)
    for n in [1, 3]:
        z = np.clip(
            x.astype(int) + rng.integers(-n, n + 1, size=x.shape), 0, 255
        ).astype("u1")
        trials[f"jitter_{n}"] = observe(z, y)
    pred = decode.solve(assets)
    # Open the labels only after all measurement choices are fixed.
    truth = json.loads((root / "tests/gt.json").read_text())
    assert pred == truth
    source = json.loads((root / "authoring/source.json").read_text())
    ref = source["cases"]
    counts = {}
    for key, rows in trials.items():
        sites = matches = 0
        for t, c in zip(rows, ref):
            matches += sum(
                c["last"][j] == i for j, i in zip(t["permutation"], c["first"])
            )
            sites += c["first"][t["first"]] == c["last"][t["last"]] == 0
        counts[key] = dict(
            correct_sites=sites,
            paired_fields=matches,
            minimum_ratio=min(t["ratio"] for t in rows),
        )
    rows = trials["base"]
    baselines = {
        method: sum(
            c["first"][t["choices"][method]] == 0
            and c["last"][t["permutation"][t["choices"][method]]] == 0
            for t, c in zip(rows, ref)
        )
        for method in rows[0]["choices"]
    }
    for sol in source["products"]:
        centers = np.vstack(
            [np.array(c["slots"])[:, :4] for c in ref if c["s"] == int(sol)]
        )
        for z in np.split(centers, 2, axis=1):
            assert (np.abs(z[:, None] - z).max(2) < 80).sum() == len(z)
    gap = float(np.min(np.diff(sorted(t["pressure"] for t in rows))))
    p = abs(y).max((1, 2))
    assert np.array_equal(p, abs(y[:, :, 600:1900]).max((1, 2)))
    assert (
        counts["base"]["correct_sites"] == 10 and counts["base"]["paired_fields"] == 120
    )
    assert np.array_equal(np.argsort(-p), np.argsort(-np.rint(p / 32768)))
    print(
        json.dumps(
            dict(
                inputs=media,
                no_crop_overlap=True,
                histogram_per_bin=25,
                minimum_gap_Pa=gap,
                controls=baselines,
                stress=counts,
                rows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    audit()
