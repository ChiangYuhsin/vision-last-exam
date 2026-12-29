"""Reviewer-side audio permutation and offset probes for trans-shift-timing-001.

Run with the Python packages pinned in the task Dockerfile:
    python shortcut_audit.py /path/to/trans-shift-timing-001

Runs outside the agent environment. The media are processed in release order.
The answer key is opened only after all candidate assignments have been made.
This measures a necessary subproblem; no attempt is made to guess shift times.

Each run uses a single 24 kHz mixture channel without source separation.
Default channel 2 defines the timing reference. Optional outer-channel runs
are stress tests without delay correction. Neither source delays nor upshift
times are predicted or scored.
"""

import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

N = 14
FRAMES = 220
SAMPLES = 136136
AUDIO_FRAMES = 340
LAGS = AUDIO_FRAMES - FRAMES + 1
FPS = 60000 / 1001
TRIALS = 2000


def video_features(images, packet_sizes):
    """Global appearance, coding complexity and unsigned local motion."""
    y, x = np.indices(images.shape[1:])
    mask = y <= 118 - 0.56 * np.maximum(abs(x - 64) - 12, 0)
    pixels = images[:, mask].astype(float)
    change = np.abs(np.diff(pixels, axis=0)).mean(axis=1)
    features = {
        "mean": pixels.mean(axis=1),
        "contrast": pixels.std(axis=1),
        "change": np.r_[change[0], change],
        "sharpness": np.array(
            [cv2.Laplacian(im, cv2.CV_32F)[mask].std() for im in images]
        ),
        "packet_bytes": packet_sizes.astype(float),
    }
    # Fixed local probes on the round badge and nearby upper housing.
    points = np.float32(
        [[64, 103], [64, 52], [49, 54], [80, 54], [36, 46], [90, 46], [64, 34]]
    )
    motion = []
    for left, right in zip(images, images[1:]):
        nxt, valid, _ = cv2.calcOpticalFlowPyrLK(
            left,
            right,
            points,
            None,
            winSize=(31, 31),
            maxLevel=1,
            criteria=(3, 16, 0.003),
            minEigThreshold=1e-6,
        )
        motion.append(np.where(valid.astype(bool), nxt - points, 0))
    flow = np.array(motion)
    for name, track in [
        ("badge", flow[:, 0]),
        ("housing", np.median(flow[:, 1:], axis=1)),
        ("global", np.median(flow, axis=1)),
    ]:
        track = np.clip(np.vstack([track[:1], track]), -5, 5)
        features[name + "_speed"] = np.linalg.norm(track, axis=1)
        residual = track - gaussian_filter1d(track, 1.6, axis=0)
        features[name + "_x"] = np.abs(residual[:, 0])
        features[name + "_y"] = np.abs(residual[:, 1])
        features[name + "_amplitude"] = np.linalg.norm(residual, axis=1)
    return features


def audio_features(samples, rate):
    """Amplitude, zero crossings, PCM byte statistics and coarse spectral cues."""
    half = round(rate / FPS)
    centers = np.rint(np.arange(AUDIO_FRAMES) * rate / FPS).astype(int)
    idx = centers[:, None] + np.arange(2 * half)
    pcm = np.pad(samples, half, mode="edge")[idx]
    wave = pcm.astype(float) / 32768
    spectrum = np.abs(np.fft.rfft(wave * np.hanning(2 * half), axis=1))
    freq = np.fft.rfftfreq(2 * half, 1 / rate)
    return {
        "rms": np.sqrt(np.mean(wave**2, axis=1)),
        "zero_crossings": np.mean((wave[:, 1:] > 0) != (wave[:, :-1] > 0), axis=1),
        "peak": np.max(np.abs(wave), axis=1),
        "centroid": (spectrum @ freq) / np.maximum(spectrum.sum(axis=1), 1e-10),
        "dominant_hz": freq[spectrum.argmax(axis=1)],
        "low": np.linalg.norm(spectrum[:, freq <= 200], axis=1),
        "mid": np.linalg.norm(spectrum[:, (freq > 200) & (freq <= 800)], axis=1),
        "high": np.linalg.norm(spectrum[:, freq > 800], axis=1),
        "pcm_bytes": pcm.view(np.uint8).mean(axis=1),
    }


def stack(items):
    return {key: np.stack([item[key] for item in items]) for key in items[0]}


def read_assets(path, channel):
    with av.open(str(path / "mount.avi")) as source:
        stream = source.streams.video[0]
        stream.thread_count = 1
        if abs(float(stream.average_rate) - FPS) > 1e-6:
            raise ValueError("Unexpected video frame rate")
        packets, frames = [], []
        for packet in source.demux(stream):
            if packet.size:
                packets.append(packet.size)
            frames.extend(f.to_ndarray(format="gray") for f in packet.decode())
    video = np.stack(frames).reshape(N, FRAMES, 120, 128)
    sizes = np.asarray(packets).reshape(N, FRAMES)
    rate, pcm = wavfile.read(path / "engine.wav")
    if rate != 24000 or pcm.dtype != np.int16 or pcm.shape != (N * SAMPLES, 3):
        raise ValueError("Expected three-channel 24 kHz signed 16-bit PCM")
    return (
        stack([video_features(clip, size) for clip, size in zip(video, sizes)]),
        stack(
            [
                audio_features(clip, rate)
                for clip in pcm[:, channel - 1].reshape(N, SAMPLES)
            ]
        ),
    )


def normalize(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def summarize(x):
    # Include all 121 possible integer-frame shifts in the audio features.
    x = np.lib.stride_tricks.sliding_window_view(x, FRAMES, axis=1)
    x = x.reshape(-1, FRAMES)
    stats = {
        "mean": x.mean(axis=1),
        "std": x.std(axis=1),
        "first": x[:, 0],
        "last": x[:, -1],
    }
    out = {key: (rankdata(v)[:, None] - 0.5) / len(v) for key, v in stats.items()}
    for radius in (1, 4, 12):
        smoothed = gaussian_filter1d(x, radius, axis=1)
        out[f"smooth{radius}"] = normalize(smoothed)
        out[f"diff{radius}"] = normalize(np.diff(smoothed, axis=1))
    return out


def predict(scores):
    """Optimize start time for each candidate pair, then find the best bijection."""
    scores = scores.reshape(N, N, LAGS)
    audio = linear_sum_assignment(-scores.max(axis=2))[1]
    lag = scores[np.arange(N), audio].argmax(axis=1)
    return audio, lag / FPS


def attacks(video, audio):
    v = {k: summarize(x) for k, x in video.items()}
    a = {k: summarize(x) for k, x in audio.items()}
    saved, predictions = {}, {}
    for visual, rows in v.items():
        for acoustic, cols in a.items():
            for method, left in rows.items():
                right = cols[method]
                label = f"{visual}/{acoustic}/{method}"
                if left.shape[1] == 1:
                    # Nearest percentile for one scalar summary per interval.
                    score = -np.abs(left - right.T)
                    reverse = -np.abs(left + right.T - 1)
                else:
                    score = left @ right.T
                    reverse = -score
                predictions[label] = predict(score)
                predictions["reverse/" + label] = predict(reverse)
                if method in ("smooth1", "smooth4") and acoustic in (
                    "rms",
                    "mid",
                    "high",
                ):
                    saved[label] = score

    groups = {
        "motion": ["badge_amplitude", "housing_amplitude", "global_amplitude"],
        "appearance": ["change", "sharpness", "contrast"],
        "mixed": ["change", "badge_amplitude", "global_amplitude"],
    }
    for label, group in groups.items():
        matrices = [
            saved[f"{visual}/{acoustic}/smooth{radius}"]
            for visual in group
            for acoustic in ("rms", "mid", "high")
            for radius in (1, 4)
        ]
        predictions["ensemble/" + label] = predict(np.mean(matrices, axis=0))
    return predictions


def report(predictions, truth_path, show=()):
    """Read labels after all probes run. Only score start errors for correct pairs."""
    key = json.loads(truth_path.read_text(encoding="utf-8"))
    truth = np.array([row["audio"] for row in key]) - 1
    if not np.array_equal(np.sort(truth), np.arange(N)):
        raise ValueError("The answer key must describe a one-to-one assignment")
    starts = np.array([row["start"] for row in key])
    names = list(predictions)
    guesses, predicted_starts = map(np.stack, zip(*predictions.values()))
    paired = guesses == truth
    errors = np.abs(predicted_starts - starts)
    hits = paired.sum(axis=1)
    joint = (paired & (errors <= 0.08)).sum(axis=1)
    print(f"{len(hits)} probes, {N} pairs, {LAGS} possible starts per pair")
    for title, counts in [("Pairing", hits), ("Pairing and start", joint)]:
        print(
            f"{title}: median {np.median(counts):.1f}, mean {counts.mean():.3f}, "
            f"maximum {counts.max()}, perfect {np.count_nonzero(counts == N)}"
        )

    def describe(index, title):
        e = errors[index, paired[index]]
        stats = f"MAE {e.mean():.4f} s, max {e.max():.4f} s" if len(e) else "MAE n/a"
        print(
            f"{title} {names[index]}: {hits[index]} paired, "
            f"{joint[index]} paired within 80 ms, {stats}"
        )

    # These maxima are post hoc diagnostics, not model pass-rate estimates.
    describe(np.lexsort((joint, hits))[-1], "Best pairing")
    describe(np.lexsort((hits, joint))[-1], "Best joint")
    for name in show:
        describe(names.index(name), "Fixed")
    for name in names:
        if name.startswith("ensemble/"):
            describe(names.index(name), "Fixed")

    # Under the null, assign the (audio, start) records uniformly to videos.
    # Preserve both the search over the entire grid and the observed starts.
    rng = np.random.default_rng(41)
    timely = np.abs(predicted_starts - starts[np.argsort(truth)][guesses]) <= 0.08
    null = np.empty((TRIALS, 2), dtype=int)
    for i in range(TRIALS):
        mask = guesses == rng.permutation(N)
        null[i] = mask.sum(axis=1).max(), (mask & timely).sum(axis=1).max()
    for i, observed in enumerate([hits.max(), joint.max()]):
        tail = (1 + np.count_nonzero(null[:, i] >= observed)) / (TRIALS + 1)
        q = np.quantile(null[:, i], [0.05, 0.5, 0.95])
        print(
            f"{['Pairing', 'Joint'][i]} null maxima: 5/50/95 percentiles {q}, "
            f"upper tail {tail:.4f} ({TRIALS} draws)"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Path to the task directory")
    parser.add_argument(
        "--channel",
        type=int,
        default=2,
        choices=(1, 2, 3),
        help="Use a single unseparated channel (default: center, 2)",
    )
    args = parser.parse_args()
    print(f"Input channel {args.channel} only; reference times on channel 2")
    cv2.setNumThreads(1)
    predictions = attacks(*read_assets(args.task / "environment/assets", args.channel))
    show = [
        "badge_speed/rms/smooth1",
        "badge_amplitude/rms/smooth4",
        "change/rms/smooth1",
        "mean/rms/mean",
        "packet_bytes/pcm_bytes/mean",
    ]
    report(predictions, args.task / "tests/gt.json", show)


if __name__ == "__main__":
    main()
