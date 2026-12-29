"""Additional schedules. Never used to select clips or optimize the decoder."""

import sys
from pathlib import Path

import numpy as np
import rebuild

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))
from solve import reconstruct, balance  # noqa: E402


def trial(seed, plate, wav):
    rng = np.random.default_rng(seed)
    original = np.random.default_rng(47119023).uniform(0, 0.004, (55, 53))
    replacement = rng.uniform(0, 0.004, (55, 53))
    freq = np.arange(17, 641)[:, None, None] * 3.125
    z = plate * np.exp(-2j * np.pi * freq * (replacement - original))
    settings = rng.permutation(rebuild.design())[:, rng.permutation(16)]
    plan = np.stack([rng.permutation(156)[:13] + 156 * k for k in range(4)], axis=1)
    rebuild.groups = lambda: plan
    video = rebuild.displays(z).reshape(13, 24, -1)
    pcm = rebuild.stereo(wav, z, settings)
    # Exactly the arrays in the lossless codec, no model state passed.
    frames = np.expm1(video.astype(float) / 8192) / 40
    spec = np.fft.rfft(pcm[:, 2640:7760], axis=1)[:, 17:641, :]
    pads = np.stack([reconstruct(f)[0] for f in frames])
    real, schedule = balance(pads, spec)
    print(
        seed,
        "settings",
        np.sum(real.argsort().argsort() // 4 == settings),
        "tones",
        np.sum(schedule == plan),
        "maximum pre-sort error",
        abs(real - settings).max(),
    )


if __name__ == "__main__":
    z = rebuild.load_plate(Path(sys.argv[1]))
    for seed in range(3):
        try:
            trial(seed, z, Path(sys.argv[2]))
        except (ValueError, np.linalg.LinAlgError) as exc:
            print(seed, "failed", exc)
