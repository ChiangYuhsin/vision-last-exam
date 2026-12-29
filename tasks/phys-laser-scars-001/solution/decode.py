"""Register each real image bank, identify the scar and rank the logged bursts."""

from pathlib import Path
import sys
import json
import numpy as np
import av
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import solve_case  # noqa: E402


def read(root):
    with av.open(str(root / "fields.avi")) as movie:
        frames = np.stack(
            [f.to_ndarray(format="bgr24")[:, :, 0] for f in movie.decode(video=0)]
        )
    rate, pcm = wavfile.read(root / "pressure.wav")
    assert rate == 100000
    return frames.reshape(10, 24, 80, 80), pcm.astype(float).reshape(10, 29, 6000)


def solve(root):
    frames, pcm = read(root)
    peak = abs(pcm[:, :, 600:1900]).max(axis=(1, 2))
    result = []
    for j, group in enumerate(frames):
        k, _, measurements = solve_case(group[:12], group[12:])
        i = int(measurements[:, 0].argmax())
        result.append([24 * j + i + 1, 24 * j + 13 + int(k[i])])
    return dict(pairs=[result[i] for i in np.argsort(-peak)])


if __name__ == "__main__":
    p = Path(sys.argv[1])
    (p / "answer.json").write_text(json.dumps(solve(p)))
