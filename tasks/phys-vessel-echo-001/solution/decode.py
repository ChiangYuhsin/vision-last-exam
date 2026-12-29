"""Infer the shared network from the portraits, then resolve each acoustic block."""

import json
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def portrait(frame):
    pixels = np.asarray(frame, dtype=float)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    channels = pixels.shape[2]
    blocks = pixels.reshape(10, 16, 10, 16, channels)
    # Texture near the rim and base helps separate transparent glasses.
    gray = gaussian_filter(pixels.mean(axis=2), sigma=1)
    edges = np.hypot(*np.gradient(gray)).reshape(10, 16, 10, 16)
    return np.concatenate(
        [
            blocks.mean((1, 3)).ravel() / np.sqrt(channels),
            blocks.std((1, 3)).ravel() / np.sqrt(channels),
            8 * edges.mean((1, 3)).ravel(),
        ]
    )


def visual_cost(gallery, references):
    return cdist(
        np.stack([portrait(tile) for tile in references]),
        np.stack([portrait(tile) for tile in gallery]),
    )


N = 10


def boundary(x, d):
    a = np.moveaxis(x, d, -1)
    # Opposite borders see complementary subspaces of the last stage.
    u = a[..., 0].reshape(N, -1)
    v = a[..., -1].reshape(N, -1)
    eigen, r = np.linalg.eigh(v @ v.T - u @ u.T)
    p = r[:, eigen > 0] @ r[:, eigen > 0].T
    score = (np.linalg.norm(p @ u) ** 2 + np.linalg.norm(v - p @ v) ** 2) / (
        (u * u).sum() + (v * v).sum()
    )
    return score, d, p


def invert(y, log):
    history = []
    for _ in range(16):
        choices = [boundary(y, d) for d in (2, 3) if y.shape[d] > 160]
        loss, d, p = min(choices, key=lambda v: v[0])
        history.append((d, p))
        log.append(
            dict(
                axis=d,
                rank=round(np.trace(p)),
                loss=float(loss),
                other=[float(s) for s, k, _ in choices if k != d],
            )
        )

        def step(a, d, g):
            return a + (p @ (np.roll(a, -g, axis=d) - a).reshape(N, -1)).reshape(
                a.shape
            )

        y = step(y, d, 1).take(np.arange(y.shape[d] - 1), axis=d)

    return np.roll(y, (80, 80), axis=(2, 3)), history


def load(root):
    gallery = (
        np.array(Image.open(root / "catalog.png"))
        .reshape(2, 160, 5, 160, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(10, 160, 160, 3)
    )
    with av.open(str(root / "monitor.avi")) as c:
        im = np.stack([v.to_ndarray() for v in c.decode(video=0)]).astype(float) - 32768
    sr, z = wavfile.read(root / "recorder.wav")
    return (
        gallery,
        im.reshape(9, N, 168, 168).transpose(1, 0, 2, 3),
        z.reshape(6, -1, N).transpose(2, 0, 1).astype(float),
    )


def demix(x, g):
    # Jointly diagonalize local directional derivative covariances.
    dx = np.diff(x, axis=3, prepend=x[:, :, :, :1])
    dy = np.diff(x, axis=2, prepend=x[:, :, :1, :])
    data = (
        np.stack((dx, dy), axis=1)
        .reshape(N, -1, 16, 10, 16, 10)
        .transpose(1, 2, 4, 0, 3, 5)
        .reshape(-1, N, 100)
    )
    c = data @ data.transpose(0, 2, 1)
    c /= np.linalg.norm(c, axis=(1, 2))[:, None, None] + 1
    v = np.eye(N)
    for _ in range(80):
        diag = np.einsum("ij,bjk,ik->bi", v, c, v)
        t = np.einsum("bi,bjk->ijk", diag, c)
        f = np.einsum("ijk,ik->ij", t, v)
        u, _, vt = np.linalg.svd(f)
        v = u @ vt
    a = (v @ x.reshape(N, -1)).reshape(N, 3, 3, 160, 160).transpose(1, 0, 3, 4, 2)
    aa = a * np.linalg.norm(g.astype(float) - 128) / np.linalg.norm(a[0])
    costs = np.stack([visual_cost(g, 128 + q * aa[0]) for q in (1, -1)])
    j, u = linear_sum_assignment(costs.min(0).T)
    s = 1 - 2 * costs.argmin(0)[u, j]
    b = 128 + aa[:, u] * s[None, :, None, None, None]
    order = np.stack([linear_sum_assignment(visual_cost(g, k))[1] for k in b])
    return v[u] * s[:, None], order, b


def features(x, n_fft=256, slices=6, width_hz=200):
    # A 16 ms window captures the changing pour resonance. Pool over
    # successive half seconds and subtract a local frequency envelope.
    hz, _, z = signal.stft(
        x, 16000, nperseg=n_fft, noverlap=3 * n_fft // 4, boundary=None, padded=False
    )
    power = abs(z[..., (hz >= 200) & (hz < 6200), :]) ** 2
    logp = np.log(power + 1e-10 * power.mean((-1, -2), keepdims=True))
    a = np.stack([p.mean(-1) for p in np.array_split(logp, slices, axis=-1)], axis=-1)
    high = a - nd.gaussian_filter1d(a, width_hz * n_fft / 16000, axis=-2)
    return high.reshape(6, 10, -1)


def similarities(z, order):
    # The three known reference blocks give a pooled estimate of the
    # repeatability of each time-frequency bin across different pours.
    ref = z[:3][np.arange(3)[:, None], np.argsort(order, axis=1)]
    mean = ref.mean(0)
    scatter = np.mean((ref - mean) ** 2, axis=(0, 1))
    center = mean.mean(0)

    def normalize(a):
        a = (a - center) / np.sqrt(np.maximum(scatter, 1e-12))
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    return normalize(z[3:].reshape(30, -1)) @ normalize(mean).T


def assign(score):
    # Three slots per vessel across all runs. Forbid each winning label
    # in turn to measure the cost of the best different labeling.
    def solve(s):
        return linear_sum_assignment(-np.tile(s, (1, 3)))[1] % 10

    result = solve(score)
    rows = np.arange(len(result))
    best = score[rows, result].sum()
    gaps = []
    for i, j in enumerate(result):
        alternative = score.copy()
        alternative[i, j] = -np.inf
        gaps.append(best - score[rows, solve(alternative)].sum())
    return result.reshape(3, 10) + 1, np.array(gaps)


def classify(x, order):
    return assign(similarities(features(x), order))


def spectral_coherence(w):
    z = np.fft.rfft(w).T[600:18600]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    # Lagged squared inner products are invariant to an output rotation.
    Y = (z[:, :, None] * z[:, None, :].conj()).reshape(len(z), -1)
    v = np.fft.ifft(np.square(abs(np.fft.fft(Y, n=36864, axis=0))).sum(1)).real[
        :601
    ] / (len(Y) - np.arange(601))
    return v[1:] - 0.1


def stride_candidates(bank):
    E = spectral_coherence(bank)
    r = np.arange(320, 641, 64)
    t = np.arange(1, 601)
    phi = r[:, None] * t[None, :] / 48000
    peak = np.cos(np.pi * phi) ** 10
    peak -= peak.mean(axis=1, keepdims=True)
    sc = peak[:, 75:] @ (E[75:] * np.exp(-t[75:] / 350))
    return r[np.argsort(-sc)], np.sort(sc)[::-1]


def transfer(history, v, ix, stride):
    f = ix / 48000
    H = np.broadcast_to(np.eye(10), (len(f), 10, 10)).copy()
    for d, p in history:
        freq = np.exp(2j * np.pi * f * (stride if d == 2 else 1))
        H = H + (freq[:, None, None] - 1) * (p @ H)
    return v @ H


def norms(y):
    y = np.fft.rfft(y).T
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8)


def polar(x):
    u, _, v = np.linalg.svd(x)
    return u @ v


def score(q, Y, F, b=10):
    # Sum local channel concentration and its Euclidean gradient / 4.
    z = np.einsum("fij,fj->fi", F, Y @ q)
    a = abs(z) ** 2
    a = a.reshape(-1, b, 10).mean(1)
    g = np.einsum("fi,fij->fj", a.repeat(b, axis=0) * z, F.conj())
    m = (Y.conj().T @ g).real / len(Y)
    return (a * a).sum() / len(a), m


def optimize_rotation(q, Y, F, b=10, it=60):
    for _ in range(it):
        val, m = score(q, Y, F, b)
        # Subtract the nearly isotropic contribution before retraction.
        q = polar(m - 0.0098 * q)
    return q, val


def audio_basis(bank, h, v, n, rng):
    ix = np.arange(600, 18600)
    F = transfer(h, v, ix, n)
    Y = norms(bank)[ix]
    sample = (
        rng.choice(1800, size=520, replace=False)[:, None] * 10 + np.arange(10)[None, :]
    )
    sub = sample.ravel()
    best = 0
    for j in range(120):
        if j % 10 == 9:
            sub = (
                rng.choice(1800, size=520, replace=False)[:, None] * 10
                + np.arange(10)[None, :]
            ).ravel()
        q, s = optimize_rotation(
            polar(rng.normal(size=(10, 10))), Y[sub], F[sub], it=44
        )
        if s > 0.123:
            q, s = optimize_rotation(q, Y, F, it=14)
            if s > 0.122 and s < 0.14:
                g = score(q, Y, F)[1]
                u, _, vh = np.linalg.svd(g)
                # Try the other component of the orthogonal group.
                u[:, -1] *= -1
                z, p = optimize_rotation(u @ vh, Y, F, it=14)
                if p > s:
                    q, s = z, p
            if s > best:
                best = s
                saved = q
            if s > 0.140:
                break

    if best == 0:
        return None, 0, j + 1
    return saved, float(best), j + 1


def recover(g, y, w, seed=375):
    log = []
    a, h = invert(y, log)
    v, order, out = demix(a, g)
    rng = np.random.default_rng(seed)
    rows = []
    recovered = []
    for bank in w.transpose(1, 0, 2):
        rates, scores = stride_candidates(bank)
        for n in rates:
            q, contrast, tries = audio_basis(bank, h, v, n, rng)
            if contrast > 0.140:
                break
        else:
            raise RuntimeError("No consistent acoustic basis")
        H = transfer(h, v, np.arange(24001), n)
        recovered.append(
            np.fft.irfft(np.einsum("fij,fj->if", H, np.fft.rfft(bank).T @ q))
        )
        rows.append(
            dict(
                delay=int(n),
                peak=float(scores[0]),
                runner=float(scores[1]),
                contrast=contrast,
                starts=tries,
            )
        )
    x = np.stack(recovered)
    lab, margin = classify(x, order)
    diag = dict(
        stages=log,
        reference_ids=(order + 1).tolist(),
        audio=rows,
        minimum_margin=float(margin.min()),
    )
    return lab, diag, x, out


def main(root):
    lab, diag, _, _ = recover(*load(root))
    answer = {f"run{i + 1}": row.tolist() for i, row in enumerate(lab)}
    (root / "answer.json").write_text(json.dumps(answer) + "\n")
    print(json.dumps(diag, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
