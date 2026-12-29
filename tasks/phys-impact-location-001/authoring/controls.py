"""Fixed-prior, side-channel, amplitude-only and collinear transfer controls.

Run with the task root as argument. Every control respects the required row
counts and distinct tone selections. Only the audio factor explicitly imposes all
cross-record balance conditions. Purely statistical ranks use reading order
as a null hypothesis. The default sweep uses equal spacing within each band.
"""

import json
import sys
from math import factorial
from pathlib import Path

import av
import numpy as np
from scipy.linalg import hadamard
from scipy.optimize import linear_sum_assignment, nnls
from scipy.sparse import csgraph, csr_matrix
from scipy.sparse.linalg import spsolve

LEVELS = np.repeat(np.arange(4), 4)
Y, X = np.meshgrid([6, 20, 34, 48], [2, 16, 30, 44], indexing="ij")
X, Y = X.ravel(), Y.ravel()


def ranked(score):
    order = np.broadcast_to(score, (60, 16)).argsort(kind="stable")
    return LEVELS[order.argsort()]


BANDS = np.arange(624).reshape(4, 156).T
ORDER = BANDS[6::12]


def schedule(values):
    # One rank per scan, averaging the features over its 24 offsets.
    ranks = values.reshape(13, 24).mean(axis=1).argsort(kind="stable").argsort()
    return ORDER[ranks]


def priors(root):
    yield "text ascending", ranked(LEVELS), ORDER
    yield "text descending", ranked(-LEVELS), ORDER[::-1]
    yield "text first thirteen", ranked(LEVELS), BANDS[:13]
    rng = np.random.default_rng(42)
    guess = np.column_stack([rng.permutation(col)[:13] for col in BANDS.T])
    yield "text shuffled", ranked(rng.random((60, 16))), guess
    assets = root / "environment" / "assets"
    assert [p.name for p in assets.iterdir()] == ["scan.mkv"]
    size = (assets / "scan.mkv").stat().st_size
    print("No auxiliary files. Movie bytes", size)
    # A cyclic phase from byte count is strictly a null control.
    yield (
        "file size shift",
        ranked(np.roll(LEVELS, size % 16)),
        np.roll(BANDS, size % 156, axis=0)[:13],
    )


def packets(file):
    streams = {"video": [], "audio": []}
    entropy, byte_mean, prefix = [], [], []
    pcm = bytearray()
    with av.open(str(file)) as c:
        assert c.metadata == {"encoder": "Lavf"}
        assert len(c.streams) == 2
        for s in c.streams:
            assert set(s.metadata) == {"ENCODER", "DURATION"}
        for p in c.demux():
            if p.size:
                streams[p.stream.type].append((p.pts, p.size))
                if p.stream.type == "audio":
                    pcm.extend(bytes(p))
                else:
                    data = np.frombuffer(bytes(p), dtype=np.uint8)
                    prob = np.bincount(data, minlength=256) / data.size
                    pos = prob[prob > 0]
                    entropy.append(-np.sum(pos * np.log2(pos)))
                    byte_mean.append(data.mean())
                    prefix.append(data[:64].mean())
    for channel, interval in (("video", 125), ("audio", 64)):
        pts, size = np.array(streams[channel]).T
        assert np.all(np.diff(pts) == interval)
        print(channel, "packets", len(size), "bytes", size.min(), size.max())
    sizes = [size for _, size in streams["audio"]]
    assert sizes[:-1] == [8192] * 609 and sizes[-1] == 3072
    assert len(pcm) == 60 * 83200
    byte_bins = np.frombuffer(pcm, dtype=np.uint8).reshape(60, 16, -1)
    yield (
        "packet byte means",
        ranked(byte_bins.mean(axis=2)),
        schedule(np.array(byte_mean)),
    )
    yield "video packet prefix", ranked(LEVELS), schedule(np.array(prefix))
    yield "video packet entropy", ranked(LEVELS), schedule(np.array(entropy))
    # Fixed-width PCM, identical bytes per record. For the four bands use
    # compressed frame size as an ascending spatial-complexity predictor.
    yield (
        "packet lengths",
        ranked(np.ones(16)),
        schedule(np.array([n for _, n in streams["video"]])),
    )


def audio_basis(transfer):
    # Equal projector leverage follows from uniform row norm, row sum and
    # the specified column Gram matrix. Remove per-record gains by scaling.
    u = np.linalg.svd(np.c_[transfer.real, transfer.imag], full_matrices=False)[0][
        :, :16
    ]
    gain = np.ones(60)
    for _ in range(100):
        q = np.linalg.qr(u * gain[:, None])[0]
        gain /= np.sqrt(np.sum(q * q, axis=1) * 60 / 16)
    # The centered settings have 15 equal nonzero squared singular values
    # of 80. Row inner products are integers because the row sum is fixed.
    gram = 80 * (q @ q.T - 1 / 60)
    residual = np.max(abs(gram - np.rint(gram)))
    print("audio projector maximum departure from integer Gram", residual)
    gram = np.rint(gram).astype(int)
    # Inspect the recovered Gram structure. Each quartet has an antipodal
    # pair and a second pair with absolute inner product 12. Choose axes in
    # record order, then a canonical binary basis for the unknown columns.
    i = [r for r in range(60) if np.flatnonzero(abs(gram[r]) >= 12)[0] == r]
    j = [np.flatnonzero(gram[r] == 12)[0] for r in i]
    axes = (gram[:, i] + gram[:, j]) // 16
    w = (axes @ hadamard(16)[1:] + 3) // 2
    assert np.array_equal((w - 1.5) @ (w - 1.5).T, gram)
    assert (w.T @ w == 80 * np.eye(16) + 130).all()
    assert all((np.sum(w == v, axis=0) == 15).all() for v in range(4))
    return w, transfer * gain[:, None]


def audio(file):
    with av.open(str(file)) as c:
        pcm = np.concatenate([p.to_ndarray().ravel() for p in c.decode(audio=0)])
    slots = pcm.reshape(60, 10400, 2).astype(float)
    assert not np.any(slots[:, :2640]) and not np.any(slots[:, 7760:])
    waves = slots[:, 2640:7760]
    rms = np.sqrt(np.mean(waves**2, axis=1))
    print("PCM channel RMS range", rms.min(), rms.max())
    spectra = np.fft.rfft(waves, axis=1)[:, 17:641]
    transfer = spectra[:, :, 1] / spectra[:, :, 0]
    # Negative controls. Rank temporal or spectral bins in reading order.
    for name, feature in [
        ("RMS envelope", waves[:, :, 1] ** 2),
        ("zero crossings", np.diff(np.signbit(waves[:, :, 1]))),
        ("output power", abs(spectra[:, :, 1]) ** 2),
        ("spectral ratio", abs(transfer)),
    ]:
        bins = [b.mean(axis=1) for b in np.array_split(feature, 16, axis=1)]
        yield "audio " + name, ranked(np.stack(bins, axis=1))
    return transfer


def video(file):
    with av.open(str(file)) as c:
        frames = np.stack([f.to_ndarray() for f in c.decode(video=0)])
    assert frames.shape == (312, 55, 53) and frames.dtype == np.uint16
    hist = np.stack([np.histogram(f, 16, (0, 65536))[0] for f in frames])
    yield "video histogram", ranked(hist.sum(axis=0)), schedule(hist.argmax(axis=1))
    for name, stat in [("mean", frames.mean((1, 2))), ("std", frames.std((1, 2)))]:
        yield "video global " + name, ranked(LEVELS), schedule(stat)
    maps = np.expm1(frames.reshape(13, 24, 55, 53).astype(float) / 8192) / 40
    offsets = [(x, y) for y in range(4) for x in range(-3, 4) if y or x > 0]
    # Normalize each map by its spatial RMS under a stationarity assumption.
    d = {}
    for (dx, dy), m in zip(offsets, maps.transpose(1, 0, 2, 3), strict=True):
        n = (53 - abs(dx)) * (55 - dy)
        d[dx, dy] = m**2 / (np.sum(m * m, axis=(1, 2), keepdims=True) / n)
    steps = d[1, 0][:, Y[:, None], X[:, None] + np.arange(7)]
    for name, f in [("first", steps[0]), ("last", steps[-1]), ("mean", steps.mean(0))]:
        yield "video " + name + " path", ranked(f.sum(axis=1)), ORDER
    return d, steps


def magnitude(label, template, response):
    # Treat the estimated pair energies as adding incoherently.
    for p in [1, 2]:
        a, b = template**p, response**p
        key = f"{label} p{p}"
        corr = np.corrcoef(np.vstack([b, a.T]))[:60, 60:]
        yield key + " correlation", ranked(corr)
        yield key + " OLS", ranked(np.linalg.lstsq(a, b.T, rcond=None)[0].T)
        yield key + " NNLS", ranked(np.stack([nnls(a, y)[0] for y in b]))


def energy_fit(d):
    # Stronger phase-blind control using all 24 maps. Assume uncorrelated
    # sites, so squared distances add endpoint powers. Fit all sites jointly.
    grid = np.arange(55 * 53).reshape(55, 53)
    pairs, samples = [], []
    for (dx, dy), frame in d.items():
        y, x = np.indices((55 - dy, 53 - abs(dx))).reshape(2, -1)
        x += max(-dx, 0)
        pairs.append((grid[y, x], grid[y + dy, x + dx]))
        samples.append(frame[:, y, x])
    i, j = np.concatenate(pairs, axis=1)
    rows = np.tile(np.arange(len(i)), 2)
    a = csr_matrix((np.ones(len(rows)), (rows, np.r_[i, j])))
    power = spsolve(a.T @ a, a.T @ np.hstack(samples).T)
    power = np.maximum(power, 0)
    return np.sqrt(power[grid[Y, X]] + power[grid[Y, X + 7]]).T


def signs(d):
    # Transfer a collinear-mode attack to the differential measurements.
    # Represent each horizontal unit step by a scalar. Four distances
    # give the inner product between two steps by polarization.
    grid = np.arange(55 * 52).reshape(55, 52)
    pairs, dots = [], []
    for dx, dy in [(1, 0), (0, 1)]:
        y, x = np.indices((55 - dy, 52 - dx)).reshape(2, -1)
        pairs.append((grid[y, x], grid[y + dy, x + dx]))
        cross = d[dx + 1, dy][:, y, x].copy()
        if dy:
            cross += d[dx - 1, dy][:, y, x + 1]
        cross -= d[dx, dy][:, y, x] + d[dx, dy][:, y, x + 1]
        dots.append(cross)
    a, b = np.concatenate(pairs, axis=1)
    out = []
    for r, dot in zip(np.sqrt(d[1, 0][:, :, :-1]), np.hstack(dots), strict=True):
        r = r.ravel()
        confidence = abs(dot) / np.maximum(r[a] * r[b], 1e-18)
        graph = csr_matrix((-confidence, (a, b)), shape=(r.size, r.size))
        tree = csgraph.minimum_spanning_tree(graph)
        _, parent = csgraph.breadth_first_order(tree, 0, directed=False)
        assert (parent < 0).sum() == 1
        parent[0] = 0
        s = np.ones_like(r)
        for i, j in [(a, b), (b, a)]:
            mask = parent[j] == i
            s[j[mask]] = np.sign(dot[mask])
        while parent.max():
            s *= s[parent]
            parent = parent[parent]
        path = grid[Y[:, None], X[:, None] + np.arange(7)]
        out.append((r * s)[path].sum(axis=1))
    return np.stack(out)


def signed_fit(a, response):
    # Alternate between output polarity and nonnegative settings.
    w = np.ones((60, 16))
    pinv = np.linalg.pinv(a)
    for _ in range(30):
        w = np.maximum((np.sign(w @ a.T) * response) @ pinv.T, 0)
    yield "signed projected OLS", ranked(w)
    answers = []
    for y in response:
        w = np.ones(16)
        for _ in range(60):
            w = nnls(a, np.sign(a @ w) * y)[0]
        answers.append(w)
    yield "signed NNLS", ranked(answers)


def assignment_cost(visible, tones):
    # Fit an injection from 13 scans into each band of 156 tones. Each pass
    # optimizes a single band conditional on the three others.
    out = ORDER.copy()
    for _ in range(10):
        before = out.copy()
        for col, candidates in enumerate(BANDS.T):
            residual = visible - tones[out].sum(axis=1) + tones[out[:, col]]
            delta = residual[:, None, :] - tones[candidates][None, :, :]
            perm = linear_sum_assignment((delta**2).sum(axis=2))[1]
            out[:, col] = candidates[perm]
        if np.array_equal(before, out):
            break
    return out


def predictions(root):
    yield from priors(root)
    file = root / "environment" / "assets" / "scan.mkv"
    yield from packets(file)

    def no_scan(controls):
        while True:
            try:
                name, w = next(controls)
            except StopIteration as exc:
                return exc.value
            yield name, w, ORDER

    raw = yield from no_scan(audio(file))
    w, calibrated = audio_basis(raw)
    yield "audio balanced factor", w, ORDER
    d, steps = yield from video(file)
    # Transfer previous controls under the explicit ascending-order assumption.
    response = np.linalg.norm(raw[:, ORDER], axis=2)
    endpoints = energy_fit(d)
    yield from no_scan(magnitude("7 steps", np.sqrt(steps.sum(axis=2)), response))
    short = d[3, 0][:, Y, X] + d[1, 0][:, Y, X + 3] + d[3, 0][:, Y, X + 4]
    yield from no_scan(magnitude("3 steps", np.sqrt(short), response))
    yield from no_scan(magnitude("all maps", endpoints, response))
    yield from no_scan(signed_fit(signs(d), response))

    # Even the wrong balanced factor preserves total pair power by tone.
    # Compare a label-invariant total and the naive per-pair alignment.
    physical = abs(np.linalg.lstsq(w, calibrated, rcond=None)[0].T) ** 2
    visible = endpoints**2
    physical *= visible.mean() / (4 * physical.mean())
    for name, f, t in [
        ("total", visible.mean(1, keepdims=True), physical.mean(1, keepdims=True)),
        ("profile", visible, physical),
    ]:
        order = assignment_cost(f, t)
        yield name + " matched balanced", w, order
        measured = np.linalg.norm(raw[:, order], axis=2)
        for label, guess in magnitude(name, endpoints, measured):
            yield label, guess, order


def audit(root):
    print("Single row possibilities", factorial(16) // factorial(4) ** 4)
    print(
        "Uniform partial schedules, log10 exact",
        -4 * np.log10(np.arange(144, 157)).sum(),
    )
    attempts = list(predictions(root))
    w, t = map(np.array, json.loads((root / "tests" / "gt.json").read_text()))
    print("controls", len(attempts))
    print(
        "control                   settings rows      tones   scans   total    reward"
    )
    for name, guess, sweep in attempts:
        assert guess.shape == w.shape == (60, 16)
        assert (np.sort(guess, axis=1) == LEVELS).all()
        assert sweep.shape == t.shape == (13, 4)
        assert (sweep // 156 == np.arange(4)).all()
        assert np.unique(sweep).size == 52
        a, b = guess == w, sweep == t
        print(
            f"{name:25s} {a.sum():3d}/960 {a.all(1).sum():2d}/60    "
            f"{b.sum():3d}/52  {b.all(1).sum():3d}/13  {a.sum() + b.sum():4d}/1012   {int(a.all() and b.all())}"
        )


if __name__ == "__main__":
    audit(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    )
