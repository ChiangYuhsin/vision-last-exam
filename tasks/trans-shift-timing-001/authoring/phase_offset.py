"""Sensitivity of start localization to the common phase alignment correction.

Run with python authoring/phase_offset.py [task_root]. Give the decoder the
correct pairing and delay identities. No true start is used for estimation.
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = (
    Path(sys.argv[1]).resolve() if sys.argv[1:] else Path(__file__).resolve().parents[1]
)
sys.path.insert(0, str(ROOT / "solution"))
import decode as d  # noqa: E402


def main():
    key = json.loads((ROOT / "tests/gt.json").read_text())
    video, pcm = d.load(ROOT / "environment/assets")
    delays, audio = d.unpack(pcm)
    motion = np.stack([d.motion(d.shift(v)) for v in video])
    tracks = []
    for row in key:
        block = row["audio"] - 1
        source = delays[block].tolist().index(row["delays"])
        tracks.append(d.phase_track(audio[block, source]))

    # Mirror calc() and match() with the identity held fixed. The correction
    # shifts phase sampling only. Report the uncorrected grid lag as start.
    lags = np.arange(121) / d.fps
    idx = np.arange(len(key))
    print("correction_ms within_80ms worst_abs_ms signed_errors_ms_in_video_order")
    for ms in (0, 10, 20, 30, 40):
        scores = d.profile(motion, tracks, lags + ms / 1000, (32, 48, 64, 96))
        timing = scores.mean(0)[1]
        smooth = gaussian_filter1d(timing, 1.5, axis=-1)
        start = lags[smooth[idx, idx].argmax(axis=-1)]
        error = 1000 * (start - [row["start"] for row in key])
        hits = np.sum(abs(error) <= 80)
        print(ms, hits, round(max(abs(error)), 3), error.round(2).tolist(), flush=True)


if __name__ == "__main__":
    main()
