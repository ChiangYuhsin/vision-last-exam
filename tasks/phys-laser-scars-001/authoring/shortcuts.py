"""Repeat the registration-only attack and shallow image / sound baselines."""

from pathlib import Path
import sys
import json

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter
from scipy import fft

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
from decode import read  # noqa: E402


def register(block):
    first, last = block[:12], block[12:]
    rotated = np.stack([np.rot90(last, k, axes=(1, 2)) for k in range(4)], axis=1)
    y, x = np.indices((80, 80))
    mask = (
        (x >= 10)
        & (y >= 10)
        & (x < 70)
        & (y < 70)
        & ((x - 39.5) ** 2 + (y - 39.5) ** 2 > 16**2)
    )

    def norm(z):
        return (z - z.mean((-2, -1), keepdims=True)) / z.std((-2, -1), keepdims=True)

    def whiten(z):
        return z - gaussian_filter(z, [0] * (z.ndim - 2) + [4, 4])

    loc = np.arange(-10, 11) % 80
    score = 0
    for transform in (whiten, lambda z: z):
        a = fft.rfft2(norm(transform(first)) * mask)
        b = fft.rfft2(norm(transform(rotated)))
        q = fft.irfft2(a[:, None, None] * np.conj(b[None]))
        score += q[..., loc[:, None], loc[None, :]] / mask.sum() / 2
    score = score.reshape(12, 12, -1).max(-1)
    rows, cols = linear_sum_assignment(-score)
    return cols, score[rows, cols]


def inspect():
    x, sound = read(root / "environment/assets")
    pcm = sound.reshape(10, -1)
    rank = np.argsort(-abs(sound[:, :, 600:1900]).max((1, 2)))
    orders = dict(
        rms=np.sqrt((pcm**2).mean(1)),
        zcr=(np.diff(np.signbit(pcm), axis=1)).mean(1),
        first_record=abs(sound[:, 0]).max(1),
        duration=np.ones(10),
    )
    attacks = {}
    for b, z in enumerate(x.astype("f")):
        index, score = register(z)
        a = z[:12]
        c = z[12:][index]

        def texture(im):
            return np.abs(np.diff(im, axis=1)).mean((1, 2)) + np.abs(
                np.diff(im, axis=2)
            ).mean((1, 2))

        def energy(im):
            return im[:, 20:60, 20:60].std((1, 2))

        stats = dict(
            fft=score,
            first_texture=texture(a),
            last_texture=texture(c),
            first_std=energy(a),
            last_std=energy(c),
            first_center=a[:, 35:45, 35:45].mean((1, 2)),
            last_center=c[:, 35:45, 35:45].mean((1, 2)),
            frame_order=np.arange(12),
        )
        for name, values in stats.items():
            for label, i in (("min", np.argmin(values)), ("max", np.argmax(values))):
                attacks.setdefault(name + "_" + label, []).append(
                    [24 * b + int(i) + 1, 24 * b + int(index[i]) + 13]
                )
    truth = json.loads((root / "tests/gt.json").read_text())["pairs"]
    ref = [(a - 1) // 24 for a, c in truth]
    assert list(rank) == ref
    return dict(
        sites_with_exact_audio={
            name: sum(pairs[j] == row for j, row in zip(rank, truth))
            for name, pairs in attacks.items()
        },
        rank_hits_given_exact_sites={
            name: int((np.argsort(-values, kind="stable") == rank).sum())
            for name, values in orders.items()
        },
    )


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
