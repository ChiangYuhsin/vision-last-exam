"""Check carrier tracking against the beam logs after extracting the estimates."""

import json
from pathlib import Path
import sys
import numpy as np
from streams import stream

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
import decode as d  # noqa: E402


def trial(image, gen):
    y = (image[-20:].astype(float) - 128) / 100.0
    c = d.carrier(y)
    recovered = np.rint(
        np.stack([c[:, 0, 1] - c[:, 0, 0], c[:, 1, 0] - c[:, 0, 0]], axis=1)
        * d.N
        / (2 * np.pi)
    ).astype(int)
    p = np.fft.fft2(y * y[-1])
    s = abs(p)
    s[:, d.N // 2 :] = 0
    s[:, 0, d.N // 2 :] = 0
    peak = np.column_stack(
        np.unravel_index(np.argmax(s.reshape(20, -1), axis=1), (d.N, d.N))
    )[:, ::-1]
    peak = (peak + d.N // 2) % d.N - d.N // 2
    shape = (d.N, d.N)
    gen.uniform(-np.pi, np.pi, shape)
    gen.uniform(78, 116, shape)
    counts = np.bincount(gen.integers(4, size=shape).ravel())
    settings = []
    for _ in d.T:
        settings.append(gen.integers(-21, 22, (2, 4)))
        gen.uniform(-np.pi, np.pi, 4)
    ref = np.stack(settings[-20:])
    ref = ref - ref[-1]

    def hits(x):
        return (x[:-1, :, None] == ref[:-1]).all(axis=1)

    rows = hits(peak) | hits(-peak)
    signed = np.stack([hits(recovered), hits(-recovered)])
    best = signed.sum(1)
    assert best.max() == 19
    return dict(
        pixel_counts=counts.tolist(),
        peak_hits_per_tap=rows.sum(0).tolist(),
        peak_best=int(rows.sum(0).max()),
        tracked=int(best.max()),
        selected_tap=int(best.argmax() % 4),
    )


if __name__ == "__main__":
    imgs, _ = d.read(root / "environment/assets")
    gen = stream(5)
    print(json.dumps([trial(i, gen) for i in imgs], indent=2))
