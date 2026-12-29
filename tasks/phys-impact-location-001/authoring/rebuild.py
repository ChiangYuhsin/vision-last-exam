"""Build the calibrated differential scans and stereo replay, without a solver."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, wavfile
from scipy.signal import resample_poly

PLATE = "4cba325c7b2af632b96b4e98cbdeca78a64192388b46d1cbe0f0620b416683f7"
TAPS = "58d1575b6523adce7c3f2aa3e13e526b6b3560945ac73be15a0f57373bf20f6f"
TIMES = (
    2.212969,
    3.940542,
    4.718896,
    10.853917,
    12.450896,
    13.233219,
    14.819094,
    16.206646,
    17.060781,
    17.819178,
    27.061657,
    27.806562,
    29.438011,
)
SHEARS = [(x, y) for y in range(4) for x in range(-3, 4) if y or x > 0]


def verify(file, digest):
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest


def load_plate(file):
    verify(file, PLATE)
    raw = loadmat(file, squeeze_me=True)
    assert np.array_equal(raw["Frequencies"][:640], np.arange(1, 641) * 3.125)
    z = raw["Displacement_fields"][:, :, 16:640].transpose(2, 1, 0)[:, ::-1, :]
    # Fixed reciprocal all-pass delays at array ports.
    delay = np.random.default_rng(47119023).uniform(0, 0.004, (55, 53))
    z = z * np.exp(-2j * np.pi * raw["Frequencies"][16:640, None, None] * delay)
    return z / np.mean(abs(z) ** 2, axis=(1, 2), keepdims=True) ** 0.5


def groups():
    rng = np.random.default_rng(8371542002297159)
    return np.stack([rng.permutation(156) + 156 * k for k in range(4)], axis=1)[:13]


def design():
    from scipy.linalg import hadamard

    rng = np.random.default_rng(3864311554526701613)
    axes = rng.permutation(hadamard(16)[1:])
    result = []
    for u, v in zip(axes, np.roll(axes, 1, axis=0)):
        for x in [-1, 1]:
            for y in [-1, 1]:
                result.append((3 + 2 * x * u + y * v) // 2)
    m = rng.permutation(np.array(result))[:, rng.permutation(16)]
    assert np.array_equal(m.T @ m, 80 * np.eye(16) + 130)
    return m


def displays(z):
    panels = []
    for dx, dy in SHEARS:
        d = abs(z - np.roll(z, (-dy, -dx), axis=(1, 2)))
        d = np.sqrt(np.sum(d[groups()] ** 2, axis=1) / 2)
        if dx > 0:
            d[:, :, -dx:] = 0
        if dx < 0:
            d[:, :, :-dx] = 0
        if dy:
            d[:, -dy:] = 0
        panels.append(d)
    a = np.stack(panels, axis=1).reshape(-1, 4, 6, 55, 53)
    gain = np.random.default_rng(17758).uniform(0.55, 1.7, (13, 4, 6, 1, 1))
    v = (a * gain).reshape(-1, 55, 53)
    enc = np.rint(8192 * np.log1p(40 * v))
    assert enc.max() < 65536
    return enc.astype("<u2")


def stereo(file, z, gt):
    verify(file, TAPS)
    sr, src = wavfile.read(file)
    assert sr == 96000 and src.ndim == 1
    rows = z[:, [6, 20, 34, 48], :]
    transfer = (rows[:, :, [2, 16, 30, 44]] - rows[:, :, [9, 23, 37, 51]]).reshape(
        -1, 16
    )

    def leveled(a):
        b = a * (2**26 / np.sqrt(np.mean(a * a)))
        assert np.max(abs(b)) < 2**31
        return np.rint(b).astype("<i4")

    audio = np.zeros((len(gt), 10400, 2), "<i4")
    for i, t in enumerate((TIMES * 5)[: len(gt)]):
        start = round(sr * (t - 0.08))
        pulse = resample_poly(src[start : start + 30720].astype(float), 1, 6)
        pulse[:160] *= np.sin(np.linspace(0, np.pi / 2, 160)) ** 2
        pulse[-160:] *= np.cos(np.linspace(0, np.pi / 2, 160)) ** 2
        drive = np.fft.rfft(pulse)
        drive[:17] = drive[641:] = 0
        output = drive.copy()
        output[17:641] *= transfer @ gt[i]
        audio[i, 2640:7760, 0] = leveled(np.fft.irfft(drive))
        audio[i, 2640:7760, 1] = leveled(np.fft.irfft(output))
    return audio


def build(plate, wav, dest):
    dest.mkdir(parents=True, exist_ok=True)
    gt = design()
    (dest / "gt.json").write_text(json.dumps([gt.tolist(), groups().tolist()]) + "\n")
    z = load_plate(plate)
    frames = displays(z)
    samples = stereo(wav, z, gt)
    pcm = dest / "stereo.pcm"
    pcm.write_bytes(samples.tobytes())
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray16le",
            "-video_size",
            "53x55",
            "-framerate",
            "8",
            "-i",
            "pipe:0",
            "-f",
            "s32le",
            "-ar",
            "16000",
            "-ac",
            "2",
            "-i",
            str(pcm),
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-coder",
            "1",
            "-context",
            "0",
            "-threads",
            "1",
            "-g",
            "16",
            "-c:a",
            "pcm_s32le",
            "-flags:a",
            "+bitexact",
            "-metadata:s:v",
            "encoder=",
            "-metadata:s:a",
            "encoder=",
            str(dest / "scan.mkv"),
        ],
        input=frames.tobytes(),
        check=True,
    )
    pcm.unlink()


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
