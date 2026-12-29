"""Verify AFT pointing, control margins and source audio independently of the builder."""

from pathlib import Path
import numpy as np
import csv
import sys
import json
import re
import hashlib
from PIL import Image
from scipy.signal import fftconvolve
from scipy.ndimage import binary_dilation
from scipy.io import wavfile

src = Path(sys.argv[1])
task = Path(__file__).resolve().parents[1]
config = json.loads((task / "authoring/source.json").read_text())
for name, sha in config["sha256"].items():
    assert hashlib.sha256((src / name).read_bytes()).hexdigest() == sha
marks = {
    "87": [
        (1784, 1054),
        (1703, 1056),
        (1625, 1059),
        (1543, 1061),
        (1463, 1064),
        (1382, 1066),
        (1302, 1069),
        (1220, 1071),
        (1139, 1074),
        (1059, 1076),
    ],
    "162": [
        (1223, 1232),
        (1134, 1232),
        (1041, 1232),
        (1224, 1146),
        (1137, 1146),
        (1042, 1146),
        (1236, 1054),
        (1150, 1054),
        (1059, 1054),
    ],
    "168": [
        (1233, 1236),
        (1140, 1236),
        (1045, 1236),
        (1234, 1150),
        (1140, 1150),
        (1045, 1150),
        (1245, 1054),
        (1152, 1054),
        (1059, 1054),
    ],
    "188": [
        (1312, 1242),
        (1186, 1242),
        (1061, 1242),
        (1312, 1149),
        (1185, 1149),
        (1059, 1149),
        (1314, 1054),
        (1186, 1054),
        (1059, 1054),
    ],
}
records = list(csv.DictReader((task / "authoring/observations.csv").open()))


def table(p, extname):
    b = p.read_bytes()
    for k in range(0, len(b), 2880):
        if b[k : k + 8] not in {b"XTENSION", b"SIMPLE  "}:
            continue
        for i in range(k, len(b), 80):
            if b[i : i + 8] == b"END     ":
                break
        h = b[k:i].decode()
        if extname is None or re.search("EXTNAME *= *'" + extname + " *'", h):
            return b, h, (i // 2880 + 1) * 2880
    raise ValueError(extname)


def image(p):
    b, h, offset = table(p, "GREEN")
    assert b"SPECIAL_LINE=1055" in b[:offset] and b"SPECIAL_SAMPLE=1060" in b[:offset]
    return (
        np.frombuffer(b, ">i2", 2048**2, offset).reshape((2048,) * 2).astype(float)
        + 32768
    )


def crop(z, c, w):
    x, y = c
    return z[y - w : y + w + 1, x - w : x + w + 1]


def align(p, q, mask):
    def conv(a, b):
        return fftconvolve(a, b[::-1, ::-1], mode="valid")

    n = mask.sum()
    p = (p - p[mask].mean()) * mask
    r = conv(q, p) / np.sqrt(
        (p * p).sum() * (conv(q * q, mask) - conv(q, mask) ** 2 / n)
    )
    j, i = np.unravel_index(r.argmax(), r.shape)
    return np.array([i, j]) - len(r) // 2, r[j, i]


def distance(pt, marks):
    return np.linalg.norm(np.maximum(0, abs(marks - pt) - 40), axis=1).min()


rate, sound = wavfile.read(task / "environment/assets/pressure.wav")
assert rate == 100000 and len(sound) == 1740000
sound = sound.reshape(10, 29, 6000).astype(float) / 2**30
peaks = {}
audit = []
for s, p in config["products"].items():
    x, y = [image(src / k) for k in p["images"]]
    rgb = np.asarray(Image.open(src / p["geometry"]).convert("RGB"), float)
    sel = binary_dilation(
        (np.ptp(rgb, axis=2) > 105) & (rgb[:, :, 0] > 100), iterations=2
    )
    seq = p["geometry"].split("_")[2].upper()
    first, last = [int(k.split("_")[2]) for k in p["images"]]
    data = [
        r
        for r in records
        if r["sol"] == s and r["seqid"] == seq and first <= int(r["sclk"]) <= last
    ]
    libs = [r for r in data if r["type"] == "LIBS"]
    ri = [r for r in data if r["type"] == "RMI"]
    assert (
        len(libs) == len(marks[s])
        and int(ri[0]["sclk"]) == first
        and int(ri[-1]["sclk"]) == last
    )
    assert [int(r["point_number"]) for r in libs] == list(range(1, len(libs) + 1))
    for i in [0, -1]:
        assert all(ri[i][k] == libs[i][k] for k in ["rsm_az", "rsm_el", "point_number"])
    m = np.array(marks[s])
    before = m - m[0] + [1059, 1054]
    after = m - m[-1] + [1059, 1054]
    print("sol", s, "marks after", after.tolist())
    for a, b in zip(m, after):
        z = crop(rgb[:, :, 1], a, 58)
        d, cc = align(z, crop(y, b, 78), ~crop(sel, a, 58))
        assert not np.any(d) and cc > 0.97
        print("AFT", a, "->", b, "residual", d, "r", round(cc, 3))
    for block, c in enumerate(config["cases"]):
        if str(c["s"]) != s:
            continue
        site = c["site"]
        lib = libs[site - 1]
        mic = [
            r
            for r in data
            if r["type"] == "MIC"
            and r["sclk"] == lib["sclk"]
            and int(r["point_number"]) == site
        ]
        assert len(mic) == 1 and mic[0]["libs_mic"] == "TRUE"
        assert all(mic[0][k] == lib[k] for k in ["rsm_az", "rsm_el", "sclk"])
        assert int(mic[0]["sclk"]) == int(c["audio"].split("_")[2])
        assert mic[0]["cdr_fname"].lower()[:-8] == c["audio"][:-8]
        b, h, o = table(src / c["audio"], "SOUND")
        assert np.array_equal(
            np.frombuffer(b, ">f4", 174000, o).reshape(6000, 29).T, sound[block]
        )
        peaks[block] = float(abs(sound[block, :, 600:1900]).max())
        for j, (u, v, i, k, _) in enumerate(c["slots"]):
            dc1 = distance([u, v], before)
            dc2 = distance([i, k], after)
            A = crop(x, (u, v), 34)
            B = crop(y, (i, k), 46)
            my, mx = np.mgrid[-34:35, -34:35]
            msk = mx**2 + my**2 > 19**2
            shift, rho = align(A, B, msk)
            if j == 0:
                dt = np.array([i, k]) - after[site - 1]
                assert abs(dt).max() <= 1 and abs(shift).max() <= 8
                print(
                    "block",
                    block + 1,
                    "site",
                    site,
                    "aim error",
                    dt,
                    "shift",
                    shift,
                    "rho",
                    round(rho, 3),
                    "mic",
                    mic[0]["sclk"],
                )
            else:
                assert min(dc1, dc2) > 40
            audit.append([s, site, block + 1, j, dc1, dc2, *shift, rho])
a = np.array(audit, float)
control = a[:, 3] > 0
print("min distance", a[control, 4:6].min(axis=0))
print("max shift", np.max(abs(a[:, 6:8]), axis=0), "min rho", a[:, 8].min())
assert len(a) == 120 and control.sum() == 110 and len(peaks) == 10
ans = []
for i in sorted(peaks, key=peaks.get, reverse=True):
    c = config["cases"][i]
    ans.append([24 * i + 1 + c["first"].index(0), 24 * i + 13 + c["last"].index(0)])
print(
    "ordered block+peak",
    [(i + 1, peaks[i]) for i in sorted(peaks, key=peaks.get, reverse=True)],
)
assert ans == json.loads((task / "tests/gt.json").read_text())["pairs"]
