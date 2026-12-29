"""Blind alignment from short-time magnitudes folded into the camera band.

Place alongside shortcut_audit.py and run with the task Dockerfile packages:
    python folded.py /path/to/trans-shift-timing-001

No phase tracking, gear labels or engine-speed trajectories are used.
The shared audit helper reads the key only after generating predictions.

Each run uses a single 24 kHz mixture channel without source separation.
Default channel 2 defines the timing reference. Optional outer-channel runs
are stress tests without delay correction. Neither source delays nor upshift
times are predicted or scored.
"""

import argparse
from pathlib import Path

from shortcut_audit import AUDIO_FRAMES, FPS, FRAMES, LAGS, N, SAMPLES, predict, report

import av
import cv2
import numpy as np
from scipy.fft import rfft
from scipy.io.wavfile import read
from scipy.signal import resample_poly


def movement(clip):
    points = np.float32([[64, 103], [64, 52]])
    flow = []
    for left, right in zip(clip, clip[1:]):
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
        flow.append(np.where(valid.astype(bool), nxt - points, 0))
    badge, housing = np.stack(flow).transpose(1, 2, 0)
    return np.vstack([badge, housing, badge - housing])


def read_assets(path, channel):
    with av.open(str(path / "mount.avi")) as src:
        src.streams.video[0].thread_count = 1
        frames = np.stack([f.to_ndarray(format="gray") for f in src.decode(video=0)])
    video = frames.reshape(N, FRAMES, 120, 128)
    rate, pcm = read(path / "engine.wav")
    if rate != 24000 or pcm.dtype != np.int16 or pcm.shape != (N * SAMPLES, 3):
        raise ValueError("Unexpected audio format")
    # Reduce FFT cost while retaining the entire 30-720 Hz search band.
    wav = resample_poly(
        pcm[:, channel - 1].reshape(N, SAMPLES).astype(np.float32), 1, 2, axis=1
    )
    return np.stack([movement(x) for x in video]), wav


def magnitude(x, centers, length, nfft, bins):
    idx = centers[:, None] + np.arange(length) - length // 2
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(length, length)])
    window = np.hanning(length).astype(np.float32)
    # Process one recording at a time to bound temporary memory.
    return np.stack(
        [
            np.abs(rfft(row[..., idx + length] * window, n=nfft, axis=-1)[..., :bins])
            for row in padded
        ]
    )


def compare(video, folded, index):
    # Inputs: 14 x 6 x time x 31 and 14 x 340 x 31. For each candidate
    # audio block search every start from frame 0 through 120 inclusive.
    clips = folded[:, index].reshape(N * LAGS, -1)
    rows = video.reshape(N * 6, -1)
    return (rows @ clips.T).reshape(N, 6, N, LAGS).transpose(1, 0, 2, 3)


def attacks(flow, audio):
    methods = {}
    channels = ("badge_x", "badge_y", "housing_x", "housing_y", "diff_x", "diff_y")
    freq = np.arange(721)
    audio_centers = np.rint(np.arange(AUDIO_FRAMES) * 12000 / FPS).astype(int)
    pooled = {}
    for length in (16, 32, 48, 56):
        times = np.arange(length // 2, FRAMES - length // 2, 4)
        index = np.arange(LAGS)[:, None] + times
        h = magnitude(audio, audio_centers, round(length * 12000 / FPS), 12000, 721)
        h = np.sqrt(h / np.maximum(1e-12, h.mean(axis=-1, keepdims=True)))
        g = magnitude(flow, times, length, 60, 31)
        g /= np.maximum(1e-6, g.mean(axis=-1, keepdims=True))
        for order in (0.5, 1, 2):
            alias = np.abs((freq / order + FPS / 2) % FPS - FPS / 2)
            bins = np.rint(alias * 60 / FPS).astype(int)
            for lo, hi in ((40, 180), (50, 360), (30, 720)):
                keep = (freq >= lo) & (freq <= hi) & (bins > 5)
                # Group the many harmonics mapping to each camera bin once.
                projection = np.eye(31, dtype=np.float32)[bins] * keep[:, None]
                folded = h @ projection
                for center in (False, True):
                    visual, acoustic = g, folded
                    if center:
                        visual = g - g.mean(axis=0, keepdims=True)
                        acoustic = folded - folded.mean(axis=0, keepdims=True)
                    sims = compare(visual, acoustic, index)
                    for channel, scores in zip(channels, sims):
                        tag = f"{length}/{channel}/{order}/{lo}-{hi}/center={center}"
                        methods[tag] = predict(scores)
                        if center:
                            # Average standardized scores across all channels,
                            # all four window lengths and the three passbands.
                            key = f"ensemble/order={order}"
                            scale = max(float(scores.std()), 1e-8)
                            pooled[key] = pooled.get(key, 0) + scores / scale
    for key, matrix in pooled.items():
        methods[key] = predict(matrix)
    return methods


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
    report(predictions, args.task / "tests/gt.json")


if __name__ == "__main__":
    main()
