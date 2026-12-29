"""Recover pairing and shift times using only the two workspace files."""

import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.io.wavfile import read
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, resample_poly, sosfiltfilt

cv2.setNumThreads(1)
fps = 60000 / 1001


def motion(v):
    a = v[:, 0]
    b = np.median(v[:, 1:4], axis=1)
    y = np.hstack([a - b, a, a - v[:, 1]])
    y -= median_filter(y, (9, 1))
    y = np.clip(y, -1.8, 1.8)
    y = sosfiltfilt(butter(3, 5, fs=fps, btype="high", output="sos"), y, axis=0)
    return y / np.sqrt(0.002 + gaussian_filter1d(y * y, 6, axis=0))


def score(y, p, f, ok, win=48, k=2):
    idx = np.arange(3, y.shape[1] - win - 3, max(5, win // 6))[:, None] + np.arange(win)
    h = np.hanning(win)
    z = y[:, idx]
    z = z / np.sqrt(
        (z * z * h[None, None, :, None]).sum(2, keepdims=True) / h.sum() + 0.04
    )
    ali = abs((k * f + fps / 2) % fps - fps / 2)
    w = ok * np.clip((ali - 3) / 8, 0, 1) ** 1.5
    # integrate over rolling spans with a random phase per window
    ref = np.exp(2j * np.pi * p * k) * np.sign(np.sin(np.pi * f * k / fps))
    A = ref[:, idx] * h
    S = np.abs(np.einsum("awi,bwic->abwc", A, z, optimize=True)) ** 2 / (h @ h)
    wt = (w[:, idx] * h).sum(2) / h.sum()
    return (np.log(0.65 + S) * wt[:, None, :, None]).sum(2) / np.maximum(
        0.01, wt.sum(1)
    )[:, None, None]


def shift(a):
    grid = np.float32([[64, 103], [64, 52], [49, 54], [80, 54]])
    flow = []
    for left, r in zip(a, a[1:]):
        new, st, err = cv2.calcOpticalFlowPyrLK(
            left,
            r,
            grid,
            None,
            winSize=(31, 31),
            maxLevel=1,
            criteria=(3, 16, 0.003),
            minEigThreshold=1e-6,
        )
        flow.append(new - grid)
    return np.array(flow)


def _smooth(scores):
    """Choose a smooth cycle path on a coarse grid, with a restart at hard cuts."""
    offsets = np.arange(-7, 8)
    penalty = 0.025 * offsets**2
    states = np.arange(scores.shape[1])
    indices = np.clip(states[:, None] + offsets, 0, len(states) - 1)
    parents = np.empty_like(scores, dtype=np.int16)
    row = scores[0]
    for i in range(1, len(scores)):
        view = row[indices] - penalty
        choice = view.argmax(axis=1)
        best = view[states, choice]
        restart = row.max() - 2
        parents[i] = np.where(best < restart, row.argmax(), indices[states, choice])
        row = np.maximum(best, restart) + scores[i]
        row -= row.max()
    k = row.argmax()
    path = [k]
    for parent in parents[:0:-1]:
        k = parent[k]
        path.append(k)
    return np.array(path[::-1])


def _score(x, times, cycles, window, lo, hi, whiten):
    n = int(4000 * window / 2)
    y = np.pad(x, n + 2)
    taper = np.hanning(n * 2).astype(np.float32)
    hz = np.fft.rfftfreq(2048, 1 / 4000)
    keep = (hz > lo) & (hz < hi)
    phase = np.outer(hz[keep] * 2 * np.pi, 1 / cycles)
    # At the correct period, harmonics of all orders add constructively.
    basis = np.cos(phase).astype(np.float32)
    if whiten:
        basis -= 0.08 * np.cos(phase / 2).astype(np.float32)
        prior = -0.20 * np.maximum(0.0, (cycles - 76) / 10) ** 2
    else:
        prior = 0.035 * np.log(cycles / 50)
    parts = []
    for block in np.array_split(times, max(1, len(times) // 384)):
        idx = np.rint(block * 4000).astype(int)
        chunk = y[idx[:, None] + np.arange(n * 2) + 2] * taper
        p = np.abs(np.fft.rfft(chunk, 2048, axis=1)[:, keep])
        if whiten:
            p /= np.maximum(
                gaussian_filter1d(p, 18, axis=1),
                p.mean(axis=1, keepdims=True) * 0.75 + 1e-10,
            )
        p **= 1.45 if whiten else 1.4
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        parts.append(p @ basis + prior)
    return np.vstack(parts)


def engine(mono, sr=48000):
    """Return seconds, cycles/s, periodicity score, alternative margin, trusted mask.

    Convert cycles/s to crankshaft rpm by multiplying by 120. The estimate
    alone is not a gear label. At low confidence the returned frequencies
    are interpolated, so also inspect the mask before fitting gear ratios.
    """
    mono = np.asarray(mono, dtype=np.float32)
    if mono.ndim != 1 or sr < 4000 or len(mono) < sr * 0.25:
        raise ValueError("Expected at least 0.25 s of mono audio at >= 4 kHz")
    x = resample_poly(mono, 4000, sr)
    t = np.arange(0, len(x) / 4000, 0.01)
    f = np.arange(10, 91, 0.1)
    raw = _score(x, t, f, 0.140, 65, 1450, False)
    s = _score(x, t, f, 0.175, 48, 1520, True)
    s += 0.45 * raw
    # Recover within-bin precision at each point of the smooth path.
    groups = s.reshape((len(s), -1, 5))
    k = _smooth(groups.max(axis=2))
    row = np.arange(len(s))
    ix = 5 * k + groups[row, k].argmax(axis=1)
    quality = s[row, ix]
    residual = np.where(np.abs(f[None, :] / f[ix, None] - 1) > 0.05, s, -10)
    margin = quality - residual.max(axis=1)
    ok = (quality > 0.11) & (margin > 0.009)
    if not np.any(ok):
        raise ValueError("No supported periodicity")
    fitted = np.interp(t, t[ok], f[ix[ok]])
    return t, gaussian_filter1d(fitted, 1.3), quality, margin, ok


def shifts(t, f, q, ok):
    """Return plausible pitch changes in time order.

    Crossing times are measured at half the drop or rise between two
    local running levels. They are acoustic landmarks, not measurements
    of the transmission switch or the time of a visual indicator update.
    """
    from scipy.signal import find_peaks

    out = []
    if len(f) < 60:
        return out
    # An upshift lowers engine frequency at nearly constant road speed.
    # Test both directions, requiring a sustained change after the edge.
    logf = np.log(f)
    diff = logf[:-24] - logf[24:]
    for sign, kind in [(1, "up"), (-1, "down")]:
        for i in find_peaks(sign * diff, height=0.08, distance=48)[0] + 12:
            if min(i, len(t) - i - 1) < 27:
                continue
            left = f[max(0, i - 32) : i - 4]
            right = f[i + 10 : i + 35]
            pre = np.quantile(left, 0.85 if sign > 0 else 0.15)
            post = np.quantile(right, 0.28 if sign > 0 else 0.72)
            drop = sign * np.log(pre / post)
            if not 0.087 < drop < 0.365:
                continue
            # A throttle blip can momentarily pass the ratio test. Compare
            # to nearby baselines and reject ongoing deceleration or rebound.
            advance = f[max(0, i - 56) : max(1, i - 38)]
            tail = f[i + 39 : i + 57]
            before = np.median(advance) if len(advance) >= 8 else np.median(left[:9])
            after = np.median(tail) if len(tail) >= 8 else np.median(right[-8:])
            approach = sign * np.log(pre / before)
            release = sign * np.log(after / post)
            # A steep but continuous ramp is a weaker candidate than a step.
            width = sign * diff[i - 12] / drop
            shoulder = np.r_[max(0, i - 50) : i - 18, i + 18 : min(i + 50, len(t))]
            confidence = np.mean(ok[shoulder]) * np.clip(np.mean(q[shoulder]), 0.15, 1)
            score = (
                np.clip(width, 0, 1)
                * np.exp(-7 * (max(0, -approach) + max(0, -release)))
                * np.exp(-10 * max(0, release - 0.08))
                * np.exp(-9 * max(0, approach - 0.16))
                * np.clip(drop / 0.17, 0, 1)
                * confidence
            )
            if score < 0.48:
                continue
            ids = np.arange(max(0, i - 28), min(len(f), i + 29))
            x = (f[ids] - post) / (pre - post)
            hits = np.flatnonzero((x[:-1] > 0.5) & (x[1:] <= 0.5))
            if not len(hits):
                continue
            k = hits[np.argmin(abs(ids[hits] - i))]
            j = ids[k]
            time = t[j] + (t[j + 1] - t[j]) * (0.5 - x[k]) / (x[k + 1] - x[k])
            out.append(
                dict(
                    time=float(time),
                    direction=kind,
                    before_hz=float(pre),
                    after_hz=float(post),
                    score=float(score),
                )
            )
    return sorted(out, key=lambda row: row["time"])


def phase_track(samples, width=0.045):
    """Two crank clocks, in revolutions. Also measure the residual acoustic phase."""
    t, f, _, _, ok = engine(samples / 32768)
    sr = 2000
    audio = resample_poly(samples, 1, 24)
    tm = np.arange(len(audio)) / sr
    # Integrate the estimated pitch at 10 ms spacing, then demodulate a
    # narrow band about the changing crank tone. The phase of that envelope
    # measures timing variations lost in the smooth harmonic-comb estimate.
    carrier = np.interp(tm, t + 0.005, np.cumsum(f) * 0.02)
    baseband = audio * np.exp(-2j * np.pi * carrier)
    envelope = gaussian_filter1d(baseband, sr * width)
    phase = np.unwrap(2 * np.pi * carrier + np.angle(envelope)) / (2 * np.pi)
    return t, f, ok, tm, phase


def profile(y, tracks, grid, spans):
    x = grid[:, None] + (0.5 + np.arange(219)) / fps
    out = []
    for t, f, ok, tm, phase in tracks:
        estimated = np.interp(x, t + 0.005, np.cumsum(f) * 0.02)
        observed = np.interp(x, tm, phase)
        hz = np.interp(x, t, 2 * f)
        mask = np.interp(x, t, ok)
        levels = []
        for win in spans:
            # Horizontal differential motion is least affected by the road.
            # Both clocks vote on identity. Use all axes and measured phase
            # for the more local estimate of the recording origin.
            measured = score(y, observed, hz, mask, win, k=1)
            model = score(y[:, :, [0, 4]], estimated, hz, mask, win, k=1)
            identity = 0.5 * (measured[..., [0, 4]].mean(-1) + model.mean(-1))
            origin = measured @ np.array([1, 0.26, 0.5, 0.08, 0.7, 0.22]) / 2.76
            levels.append([identity, origin])
        out.append(levels)
    # span, statistic, audio, video, lag
    return np.array(out).transpose(1, 2, 0, 4, 3)


def load(work):
    with av.open(str(work / "mount.avi")) as src:
        video = np.stack(
            [frame.to_ndarray(format="gray") for frame in src.decode(video=0)]
        )
    rate, audio = read(work / "engine.wav")
    assert rate == 24000
    return video.reshape(14, 220, 120, 128), audio.reshape(14, 136136, 3)


def direction_pairs(correlation):
    """Fit three directions jointly, enforcing all pairwise lag differences."""
    from itertools import combinations

    peaks = []
    for j, limit in enumerate((18, 18, 36)):
        r = np.arange(-limit, limit + 1)
        order = r[np.argsort(-correlation[r, j])]
        keep = []
        for t in order:
            if all(abs(t - z) > 2 for z in keep):
                keep.append(t)
            if len(keep) == 6:
                break
        peaks.append(keep)
    candidates = [
        (a, b, b - a) for a in peaks[0] for b in peaks[1] if b - a in peaks[2]
    ]

    def fit(group):
        return sum(
            np.log(max(correlation[k, j], 1e-9))
            for j, lags in enumerate(zip(*group))
            for k in lags
        )

    best = max(combinations(candidates, 3), key=fit)
    return np.array(sorted((a, b) for a, b, _ in best))


def separate(block):
    n = len(block)
    X = np.fft.rfft(block.astype(float), axis=0)
    omega = 2 * np.pi * np.arange(len(X)) / n
    # Use all three pairwise delays. Exclude DC and the weak resampling
    # transition band, where phase normalization amplifies quantization noise.
    width = 4096
    frames = np.lib.stride_tricks.sliding_window_view(block, width, axis=0)[
        :: width // 2
    ]
    F = np.fft.rfft(frames * np.hanning(width), axis=-1)
    freq = np.fft.rfftfreq(width, 1 / 24000)
    support = (freq > 100) & (freq < 10000)
    cross = F[:, [0, 2, 2]] * F[:, [1, 1, 0]].conj()
    phase = (cross / np.maximum(abs(cross), 1e-9)).mean(0)
    correlation = np.fft.irfft(phase * support, width, axis=-1).T
    ds = direction_pairs(correlation)
    lags = np.stack([ds[:, 0], np.zeros(3), ds[:, 1]])
    basis = np.exp(-1j * omega[:, None, None] * lags[None, :, :])
    A = basis.conj().transpose(0, 2, 1)
    z = np.linalg.solve(A @ basis + 0.00003 * np.eye(3), A @ X[:, :, None])[:, :, 0]
    signals = np.fft.irfft(z, n, axis=0)
    return ds, resample_poly(signals, 2, 1, axis=0).T


def unpack(raw):
    delays, components = zip(*map(separate, raw))
    return np.stack(delays), np.stack(components)


def calc(a, components, delay=0.020, spans=(32, 48, 64, 96)):
    # Search over source, block and the 120 extra frame periods.
    y = np.stack([motion(shift(w)) for w in a])
    grid = np.arange(121) / fps + delay
    scores = []
    for streams in components.transpose(1, 0, 2):
        tracks = [phase_track(w) for w in streams]
        scores.append(profile(y, tracks, grid, spans))
    return np.stack(scores, axis=3)


def match(P, width=1.5):
    identity, timing = gaussian_filter1d(P, width, axis=-1)
    # A component can produce a high response for unrelated clips at a
    # particular lag. Shrink its lag-specific mean towards its pooled mean.
    background = identity.mean(2, keepdims=True)
    evidence = (
        identity - 0.25 * background - 0.75 * background.mean(-1, keepdims=True)
    ).max(-1)
    best = evidence.max(1)
    idx = linear_sum_assignment(-best.T)[1]
    video = np.arange(len(idx))
    sources = evidence.argmax(1)[idx, video]
    offsets = timing.argmax(-1)[idx, sources, video]
    return idx, sources, offsets, best, evidence


def solve(P, delays, components):
    idx, sources, offsets, _, _ = match(P)
    out = []
    for i, h, lag in zip(idx, sources, offsets):
        k = round(lag * 48000 / fps)
        start = k / 48000
        t, f, q, _, ok = engine(components[i, h, k : k + 176176] / 32768)
        events = [
            round(start + e["time"], 4)
            for e in shifts(t, f, q, ok)
            if e["direction"] == "up"
        ]
        out.append(
            dict(
                audio=int(i) + 1,
                delays=delays[i, h].tolist(),
                start=round(start, 6),
                upshifts=events,
            )
        )
    return out


def main(work):
    video, audio = load(work)
    delays, components = unpack(audio)
    result = solve(calc(video, components).mean(0), delays, components)
    (work / "answer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
