"""Rebuild the two assets, instrument contact sheet and GT from the Commons master."""

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import resample_poly

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
MASTER = "e8329d1ed244e550739196dafb70541d5df7a9808881aa835a0202239d103365"
FPS = 60000 / 1001


def image(raw, xy):
    # Crop centered on a smoothed location of the upper housing.
    x0, y0 = xy
    return cv2.getRectSubPix(raw, (128, 120), (float(x0) - 0.5, float(y0) - 44.5))


def mask():
    y, x = np.indices((120, 128))
    x = x - 64
    y = y - 104
    return y <= 14 - 0.56 * np.maximum(abs(x) - 12, 0)


def lum(a):
    m = mask()
    b = a[:, m].astype(float)
    b = 92 + 34 * (b - b.mean()) / b.std()
    a[:, m] = np.rint(b).clip(1, 254).astype("uint8")
    return a


def movie(path, seq):
    with av.open(str(path), "w", format="avi", options={"fflags": "+bitexact"}) as out:
        stream = out.add_stream("ffv1", rate=Fraction(60000, 1001))
        stream.width, stream.height = 128, 120
        stream.pix_fmt = "gray"
        stream.codec_context.thread_count = 1
        stream.options = {"flags": "+bitexact", "g": "1"}
        for clip in seq:
            for img in clip:
                for packet in stream.encode(
                    av.VideoFrame.from_ndarray(img, format="gray")
                ):
                    out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    with av.open(str(path)) as src:
        f = np.stack([a.to_ndarray(format="gray") for a in src.decode(video=0)])
        assert np.array_equal(f, np.concatenate(seq))


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pictures(path, order, out):
    coords = np.loadtxt(HERE / "crops.txt").reshape((14, 220, 4))
    shots = {}
    raw = {}
    enhance = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(7, 5))
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        stream.thread_type = "FRAME"
        for index, start in sorted(enumerate(order["video"]), key=lambda z: z[1]):
            marks = order["up"][str(start)]
            marked = {k for j, h, _, _ in marks for k in range(j - 1, h + 2)}
            frames = []
            src.seek(int((start - 2) / FPS * 1e6))
            for f in src.decode(stream):
                k = round((f.time - 0.007) * FPS)
                if k < start:
                    continue
                assert k == start + len(frames)
                assert abs(f.time - 0.007 - k / FPS) < 0.0011
                x, y, a, b = coords[index, k - start]
                x, y = int(x), int(y)
                plane = np.ndarray(
                    (1440, 2560),
                    dtype=np.uint8,
                    buffer=f.planes[0],
                    strides=(f.planes[0].line_size, 1),
                )
                tile = plane[y - 192 : y + 128, x - 224 : x + 224].copy()
                frames.append(image(tile, (a, b)))
                if k in marked:
                    cell = enhance.apply(
                        plane[y - 20 : y + 120, x - 105 : x + 245].copy()
                    )
                    cv2.putText(
                        cell,
                        str(k),
                        (5, 132),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        255,
                        1,
                        cv2.LINE_AA,
                    )
                    raw[k] = cell
                if len(frames) == 220:
                    break
            assert len(frames) == 220
            clip = np.stack(frames)
            clip[:, ~mask()] = 0
            shots[start] = lum(clip)
    rows = [
        np.hstack([raw[k] for k in range(j - 1, h + 2)])
        for start in order["video"]
        for j, h, _, _ in order["up"][str(start)]
    ]
    assert cv2.imwrite(str(out / "display.png"), np.vstack(rows))
    return [shots[i] for i in order["video"]]


def combine(x, table):
    blocks = []
    for feeds in table:
        buf = np.zeros((136136, 3))
        for start, d in feeds:
            y = resample_poly(x[start - 96 : start + 272272 + 96].astype(float), 1, 2)
            y -= y.mean()
            y /= np.sqrt(np.mean(y * y))
            for c in range(3):
                j = 48 - (d[0], 0, d[1])[c]
                buf[:, c] += y[j : j + 136136]
        buf *= 3100 / np.sqrt(np.mean(buf**2))
        assert abs(buf).max() < 32767
        blocks.append(np.rint(buf).astype("int16"))
    return np.concatenate(blocks)


def build(path, out):
    assert digest(path) == MASTER
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "segments.json").read_text())
    assert sorted(data["audio"]) == sorted(data["video"])
    clips = pictures(path, data, out)
    assert digest(out / "display.png") == digest(HERE / "display.png")
    movie(out / "mount.avi", clips)
    with av.open(str(path)) as src:
        frames = list(src.decode(audio=0))
        assert frames[0].time == 0
        mono = np.hstack([f.to_ndarray() for f in frames]).mean(0)
    import plan

    plan.check(len(mono))
    table = json.loads((HERE / "routing.json").read_text())
    starts = sorted(k for block in table for k, d in block)
    assert min(np.diff(starts)) >= 272272 + 192
    assert all(
        len(block) == 3 and len({tuple(d) for k, d in block}) == 3 for block in table
    )
    write(out / "engine.wav", 24000, combine(mono, table))
    rows = []
    for start in data["video"]:
        times = []
        offset = data["lead_samples"][str(start)] / 48000
        for old, new, lo, hi in data["up"][str(start)]:
            assert hi > lo and start <= old < new < start + 220
            times.append(round(offset + ((old + new) * 0.5 - start) * 1001 / 60000, 8))
        rows.append(
            dict(
                audio=data["audio"].index(start) + 1,
                start=round(offset, 8),
                upshifts=times,
                delays=dict(table[data["audio"].index(start)])[
                    round(336 + start * 800.8) - data["lead_samples"][str(start)]
                ],
            )
        )
    (out / "gt.json").write_text(json.dumps(rows, indent=2) + "\n")
    for name in ("mount.avi", "engine.wav", "gt.json"):
        target = (
            HERE.parent
            / ("tests" if name == "gt.json" else "environment/assets")
            / name
        )
        print(name, digest(out / name), flush=True)
        assert digest(out / name) == digest(target)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
