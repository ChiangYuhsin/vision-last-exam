"""Cross-check the original instrument using video alone. No audio or solution code."""

import argparse
import csv
import hashlib
from pathlib import Path

import av
import cv2
import numpy as np

MASTER = "e8329d1ed244e550739196dafb70541d5df7a9808881aa835a0202239d103365"
FPS = 60000 / 1001
cv2.setNumThreads(1)


def windows(master, root):
    with master.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == MASTER
    # Only window starts and badge geometry are needed for recognition.
    with (root / "display.csv").open() as f:
        starts = [int(r["first_frame_0based"]) for r in csv.DictReader(f)]
    coords = np.loadtxt(root / "crops.txt").reshape(-1, 220, 4)
    with av.open(str(master)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        stream.thread_type = "FRAME"
        for start, points in zip(starts, coords, strict=True):
            src.seek(int((start - 2) / FPS * 1e6))
            patches = []
            for frame in src.decode(stream):
                k = round((frame.time - 0.007) * FPS)
                if k < start:
                    continue
                assert k == start + len(patches)
                x, y, u, v = points[k - start]
                plane = frame.planes[0]
                gray = np.ndarray(
                    (1440, 2560), np.uint8, buffer=plane, strides=(plane.line_size, 1)
                )
                patches.append(
                    cv2.getRectSubPix(gray, (120, 84), (x + u - 224, y + v - 192 + 36))
                )
                if len(patches) == 220:
                    break
            assert len(patches) == 220
            yield start, patches


def templates():
    # The three rows of two endpoints define seven LCD strokes.
    # Render six possible gear digits at three scales with rightward slant.
    paths = ((0, 1), (1, 3), (3, 5), (4, 5), (2, 4), (0, 2), (2, 3))
    result = []
    for w, h in [(20, 16), (17, 14), (23, 18)]:
        p = np.array(
            [
                [x * w / 2 - y * h * 0.35 / 2 + 17, 14 + y * h / 2]
                for y in [-1, 0, 1]
                for x in [-1, 1]
            ]
        )
        for indices in (
            (1, 2),
            (0, 1, 6, 4, 3),
            (0, 1, 6, 2, 3),
            (5, 6, 1, 2),
            (0, 5, 6, 2, 3),
            (0, 5, 6, 2, 3, 4),
        ):
            a = np.zeros((112, 136), dtype="uint8")
            for j in indices:
                x, y = np.rint(4 * p[list(paths[j])]).astype(int)
                off = np.rint(3 * (x - y) / np.linalg.norm(x - y)).astype(int)
                cv2.line(a, x - off, y + off, 255, 11)
            result.append(
                cv2.GaussianBlur(
                    cv2.resize(a, (34, 28), interpolation=cv2.INTER_AREA), (0, 0), 1.0
                )
            )
    return result


TEMPLATES = templates()


def ocr(im):
    out = []
    for theta in np.arange(-25, 26, 5):
        mat = cv2.getRotationMatrix2D((60, 6), float(theta), 1)
        mat[:, 2] -= (33, 18)
        patch = cv2.warpAffine(im, mat, (54, 48))
        im1 = cv2.subtract(patch, cv2.GaussianBlur(patch, (0, 0), 4))
        out.append(
            [cv2.matchTemplate(im1, t, cv2.TM_CCOEFF_NORMED).max() for t in TEMPLATES]
        )
    return np.max(np.reshape(out, (-1, 6)), axis=0)


def path(scores, penalty):
    # A sequential gearbox can advance or retreat by one step.
    diff = np.abs(np.arange(scores.shape[1])[:, None] - np.arange(scores.shape[1]))
    cost = np.where(diff <= 1, penalty * diff, np.inf)
    parents = []
    total = scores[0].copy()
    for obs in scores[1:]:
        z = total[:, None] - cost
        parents.append(z.argmax(0))
        total = obs + z.max(0)
    trace = [total.argmax()]
    for back in parents[::-1]:
        trace.append(back[trace[-1]])
    return np.array(trace[::-1]) + 1


def recognize(scores, penalty):
    # Squared normalized correlation, weighted by best explained variance.
    evidence = np.clip(scores, 0, 1) ** 2
    trace = path(evidence * evidence.max(axis=1, keepdims=True), penalty)
    changes = np.flatnonzero(np.diff(trace)) + 1
    sequence = ">".join(map(str, trace[np.r_[0, changes]]))
    return sequence, changes - 0.5


def report(results, root):
    with (root / "display.csv").open() as f:
        ledger = list(csv.DictReader(f))
    for penalty in (0.5, 0.75, 1, 1.25, 1.5, 1.75):
        up, down = [], []
        failures = []
        for (k, scores), row in zip(results, ledger, strict=True):
            seq, change = recognize(scores, penalty)
            fields = ("up_last_old_to_first_new", "down_last_old_to_first_new")
            expected = sorted(
                (sum(map(int, value.split("-"))) / 2, direction)
                for field, direction in zip(fields, (1, -1), strict=True)
                for value in row[field].split("|")
                if value
            )
            if penalty == 1:
                print(k, seq, (change + k).tolist())
            steps = np.diff([int(digit) for digit in seq.split(">")])
            if seq != row["observed_sequence"] or list(steps) != [
                d for _, d in expected
            ]:
                failures.append(k)
            else:
                for edge, (ref, d) in zip(change + k, expected, strict=True):
                    (up if d > 0 else down).append(abs(edge - ref))
        print(
            "penalty",
            penalty,
            "mismatched windows",
            failures,
            "up/down in matching windows",
            len(up),
            len(down),
            "max absolute frames (up/down)",
            max(up, default=None),
            max(down, default=None),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    results = [
        (k, np.stack([ocr(im) for im in frames]))
        for k, frames in windows(args.master, args.root)
    ]
    report(results, args.root)
