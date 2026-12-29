"""Construct an audiovisual multitrack identification challenge from independent pours."""

from pathlib import Path
import json
import hashlib
import sys
import av
import numpy as np
from scipy import signal
from scipy.io import wavfile
from PIL import Image
from crop import crop
import sampling

HERE = Path(__file__).resolve().parent
N = 10
D = 8


def matrix(rng):
    q, r = np.linalg.qr(rng.standard_normal((N, N)))
    return q * np.sign(np.diag(r))


def chain(seed):
    rng = np.random.default_rng(seed)
    h = matrix(rng)[None, None]
    for i in rng.permutation([0, 1] * D):
        v = matrix(rng)[:, : rng.integers(4, 7)]
        p = v @ v.T
        step = np.zeros((2, 2), int)
        step[i, 1] = 1
        pads = [tuple(s) for s in step] + [(0, 0), (0, 0)]
        h = np.pad((np.eye(N) - p) @ h, pads) + np.pad(p @ h, [t[::-1] for t in pads])
    return h


def channel(h, width, size):
    a = np.zeros((size, N, N))
    for (y, x), coef in np.ndenumerate(h[:, :, 0, 0]):
        a[y * width + x] = h[y, x]
    return np.fft.rfft(a, axis=0)


def mix(h, width, x):
    H = channel(h, width, x.shape[-1])
    return np.fft.irfft(np.einsum("fji,...if->...jf", H, np.fft.rfft(x)), n=x.shape[-1])


def read(src, info):
    p = src / info["source"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]
    im = None
    if "bounds" in info:
        with av.open(str(p)) as c:
            c.streams.video[0].thread_count = 1
            im = crop(
                next(c.decode(video=0)).to_ndarray(format="rgb24"), info["bounds"]
            )
    if "fraction" not in info:
        return im
    with av.open(str(p)) as c:
        rate = c.streams.audio[0].rate
        x = np.concatenate(
            [fr.to_ndarray().mean(0) for fr in c.decode(audio=0)]
        ).astype(float)
        x = signal.resample_poly(x, 16000, rate)
    n = 48000
    m = round((len(x) - n) * info["fraction"])
    x = signal.sosfiltfilt(
        signal.butter(6, [180, 6500], fs=16000, btype="bandpass", output="sos"),
        x[m : m + n],
    )
    return im, x / np.std(x)


def video(path, images):
    with av.open(str(path), "w", format="avi") as f:
        f.metadata.clear()
        f.flags |= 1024
        s = f.add_stream("ffv1", rate=30)
        s.width = s.height = 160 + D
        s.pix_fmt = "gray16le"
        s.thread_count = 1
        for im in images:
            frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(im), format="gray16le"
            )
            f.mux(s.encode(frame))
        f.mux(s.encode())


def build(src, out):
    sampling.check(src)
    info = json.loads((HERE / "captures.json").read_text())
    settings = json.loads((HERE / "settings.json").read_text())
    h = chain(settings["seed"])
    rng = np.random.default_rng(settings["outputs"])
    gal = info["catalog"]
    labels = [v["vessel"] for v in gal]
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        np.vstack(
            [np.hstack([read(src, v) for v in row]) for row in (gal[:5], gal[5:])]
        )
    ).save(out / "catalog.png", compress_level=0)
    frames = []
    waves = []
    gt = {}
    for i, bank in enumerate(info["banks"]):
        imgs, x = zip(*(read(src, v) for v in bank))
        if i < 3:
            field = np.roll(np.array(imgs, dtype=float) - 128, (80, 80), axis=(1, 2))
            field = np.pad(
                field.transpose(3, 0, 1, 2), ((0, 0), (0, 0), (0, D), (0, D))
            )
            y = mix(h, 160 + D, field.reshape(3, N, -1)).reshape(field.shape)
            frames.extend(y.reshape(-1, 160 + D, 160 + D))
        else:
            gt[f"run{i - 2}"] = [labels.index(v["vessel"]) + 1 for v in bank]
        x = np.array(x)
        # Equal energy per broad band. All other bins are suppressed.
        z = np.fft.rfft(x)
        f = np.fft.rfftfreq(x.shape[-1], 1 / 16000)
        z[:, (f < 200) | (f >= 6200)] = 0
        for lo in range(200, 6200, 400):
            mask = (f >= lo) & (f < lo + 400)
            z[:, mask] /= np.linalg.norm(z[:, mask], axis=1, keepdims=True)
        x = np.fft.irfft(z)
        delay = 64 * rng.integers(5, 11)
        waves.append((matrix(rng) @ mix(h, delay, x)).T)
    z = np.asarray(frames)
    video(
        out / "monitor.avi", np.rint(z * 30000 / np.max(abs(z)) + 32768).astype("<u2")
    )
    a = np.vstack(waves)
    wavfile.write(
        out / "recorder.wav", 16000, np.rint(a * 30000 / np.max(abs(a))).astype("<i2")
    )
    return gt


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    gt = build(src, dst / "assets")
    (dst / "gt.json").write_text(json.dumps(gt, indent=2) + "\n")
