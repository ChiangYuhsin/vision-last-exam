"""Test direct band-limited audio vs. optical flow, without engine tracking.

Run with python authoring/hilbert.py [task_root]. The reference separator and
motion preprocessing are given. The key is loaded only after all predictions.
This test measures matching and localization. It does not predict upshifts.
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

ROOT = (
    Path(sys.argv[1]).resolve() if sys.argv[1:] else Path(__file__).resolve().parents[1]
)
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def differences(wave, low, high):
    # Use analytic phase in a fixed frequency band. Sampling on the camera
    # clock and differencing mirrors the displacement between adjacent frames.
    filt = butter(3, [low, high], btype="bandpass", fs=2000, output="sos")
    z = hilbert(sosfiltfilt(filt, wave, axis=2), axis=2)
    z /= np.abs(z).mean(axis=2, keepdims=True) + 1e-8
    t = np.rint(2000 * np.arange(340) / d.fps).astype(int)
    delta = np.diff(z[:, :, t], axis=2)
    return delta / np.maximum(abs(delta), 0.2)


def predict(x, y, length, delays):
    # Use half-overlapping windows. For each pair maximize the mean log
    # correlation power over sources and lags, then enforce a bijection.
    scores = []
    for i in range(0, 219 - length, length // 2):
        segment = y[:, :, i : i + 120 + length]
        audio = np.lib.stride_tricks.sliding_window_view(segment, length, axis=-1)
        visual = x[:, i : i + length]
        z = np.einsum("abtw,vwc->vabtc", audio, visual, optimize=True)
        scores.append(abs(z) ** 2 / length)
    score = np.log(1 + np.array(scores)).mean(axis=0).mean(axis=-1)
    score = gaussian_filter1d(score, 1.5, axis=-1)
    v, a = linear_sum_assignment(-score.max(axis=(2, 3)))
    best = score[v, a].reshape(len(v), -1).argmax(axis=1)
    source, lag = np.unravel_index(best, score.shape[2:])
    return a + 1, delays[a, source], lag / d.fps


def main():
    video, pcm = d.load(ROOT / "environment/assets")
    delays, audio = d.unpack(pcm)
    wave = resample_poly(audio, 1, 24, axis=2)
    motion = np.stack([d.motion(d.shift(v)) for v in video])[:, :, ::2]
    results = []
    for lo, hi in [(45, 135), (70, 150), (35, 185), (150, 285), (300, 600)]:
        y = differences(wave, lo, hi)
        for length in (13, 23, 41):
            results.append((lo, hi, length, predict(motion, y, length, delays)))

    key = json.loads((ROOT / "tests/gt.json").read_text())
    print("low_Hz high_Hz frames pairs pairs+delays+start")
    for lo, hi, length, (index, ds, start) in results:
        pair = index == [row["audio"] for row in key]
        delay = np.all(ds == [row["delays"] for row in key], axis=1)
        aligned = abs(start - [row["start"] for row in key]) <= 0.08
        print(lo, hi, length, pair.sum(), (pair & delay & aligned).sum())


if __name__ == "__main__":
    main()
