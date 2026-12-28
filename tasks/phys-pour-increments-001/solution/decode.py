"""Infer each nominal increment from the distributed assets only."""

import json
from pathlib import Path
import sys
import av
import numpy as np
from scipy.io.wavfile import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ridge import ridge  # noqa: E402
from unmix import recover  # noqa: E402
from vision import estimate  # noqa: E402


def decode(root):
    with av.open(str(root / "optics.avi")) as src:
        frames = np.stack([a.to_ndarray(format="gray") for a in src.decode(video=0)])
    heights = np.array([estimate(v) for v in frames.reshape(32, 43, 160, 64)])
    sr, refs = read(root / "reference.wav")
    assert sr == 48000
    reference = np.array([ridge(v) for v in refs.reshape(20, -1)])
    # Learn the inverse relation between cavity mode and free air column.
    line = np.polyfit((500 / reference) ** 2, heights[:20], 1)
    sr, array = read(root / "array.wav")
    assert sr == 48000
    probes = recover(array)
    centers = np.array([ridge(x) for x in probes])
    later = np.polyval(line, (500 / centers) ** 2)
    volume = (heights[20:] - later) * np.pi * 3.25**2 / 10
    return {f"q{i:02d}": round(float(v), 3) for i, v in enumerate(volume)}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "answer.json").write_text(json.dumps(decode(root), allow_nan=False) + "\n")
