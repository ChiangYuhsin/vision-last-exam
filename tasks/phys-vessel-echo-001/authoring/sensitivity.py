"""Reproduce the old readout and test the new readout at different resolutions."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy import ndimage as nd, signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def previous(x, order):
    _, _, stft = signal.stft(
        x, 16000, nperseg=1024, noverlap=896, boundary=None, padded=False
    )
    logp = np.log((abs(stft) ** 2).mean(-1) + 1e-16)
    z = np.concatenate(
        [
            (logp - nd.gaussian_filter1d(logp, 15, axis=-1))[..., 12:380],
            0.35 * (logp - logp.mean(-1, keepdims=True))[..., 12:380],
        ],
        axis=-1,
    )
    z -= z[:3].mean((0, 1))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    ref = z[:3][np.arange(3)[:, None], np.argsort(order, axis=1)]
    return z[3:].reshape(30, -1) @ ref.mean(0).T


def test():
    _, diag, x, _ = d.recover(*d.load(ROOT / "environment/assets"))
    order = np.array(diag["reference_ids"]) - 1
    scores = {"original": previous(x, order)}
    for n in (128, 256, 512, 1024, 2048, 4096):
        for slices in (1, 3, 6, 12):
            scores[f"fft{n}_segments{slices}"] = d.similarities(
                d.features(x, n, slices), order
            )
    for hz in (100, 150, 250, 300, 400):
        scores[f"smoothing{hz}"] = d.similarities(d.features(x, width_hz=hz), order)
    truth = np.array(
        list(json.loads((ROOT / "tests/gt.json").read_text()).values())
    ).ravel()
    print("setting independent_hits balanced_hits best_vs_alternative")
    for name, score in scores.items():
        lab, margins = d.assign(score)
        print(
            name,
            (score.argmax(1) + 1 == truth).sum(),
            (lab.ravel() == truth).sum(),
            f"{margins.min():.6f}",
        )


if __name__ == "__main__":
    test()
