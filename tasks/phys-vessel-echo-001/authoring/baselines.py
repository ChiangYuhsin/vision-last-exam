"""Offline controls. No learned parameters, generator records or oracle code."""

import json
import struct
import tempfile
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "environment/assets"


def metadata():
    info = {}
    for name in ("catalog.png", "monitor.avi", "recorder.wav"):
        p = ASSETS / name
        with av.open(str(p)) as c:
            (s,) = c.streams
            assert not c.metadata and not s.metadata
            info[name] = dict(
                bytes=p.stat().st_size, codec=s.codec.name, metadata_keys=[]
            )
    b = (ASSETS / "catalog.png").read_bytes()
    tags, i = [], 8
    while i < len(b):
        size, tag = struct.unpack_from(">I4s", b, i)
        tags.append(tag.decode())
        i += size + 12
    assert i == len(b) and set(tags) == {"IHDR", "IDAT", "IEND"}
    info["catalog.png"]["chunks"] = sorted(set(tags))
    b = (ASSETS / "recorder.wav").read_bytes()
    assert b[:4] == b"RIFF" and b[8:16] == b"WAVEfmt " and b[36:40] == b"data"
    (size,) = struct.unpack_from("<I", b, 40)
    assert size == len(b) - 44 == 6 * 48000 * 10 * 2
    info["recorder.wav"]["chunks"] = ["fmt ", "data"]
    return info


def match(feat):
    # Treat the first reference outputs as station labels, ignoring mixing.
    f = feat.reshape(6, 10, -1)
    return np.array([cdist(x, f[0]).argmin(1) for x in f[3:]])


def spectrum(a, center=True):
    # Average per-Hz powers into 10 Hz bins, then remove common coloration.
    p = abs(np.fft.rfft(a, axis=-1)[..., 600:18600]) ** 2
    x = np.log(p.reshape(6, 10, 600, 30).mean(-1) + 1)
    return x - x.mean(1, keepdims=True) if center else x


def blind_components(block):
    # Conventional single-mixer blind separation by joint diagonalization
    # of symmetric lagged covariance matrices, without monitor calibration.
    vals, v = np.linalg.eigh(block @ block.T)
    x = (v.T @ block) / np.sqrt(vals[:, None])
    lags = list(range(1, 33)) + list(range(320, 641, 64))
    cov = np.stack([x[:, :-lag] @ x[:, lag:].T for lag in lags])
    cov = (cov + cov.swapaxes(1, 2)) / 2
    cov -= np.eye(10) * np.trace(cov, axis1=1, axis2=2)[:, None, None] / 10
    cov /= np.linalg.norm(cov, axis=(1, 2))[:, None, None]
    u = np.eye(10)
    for _ in range(80):
        diag = np.einsum("ij,bjk,ik->bi", u, cov, u)
        gradient = np.einsum("bi,bjk,ik->ij", diag, cov, u, optimize=True)
        p, _, q = np.linalg.svd(gradient)
        u = p @ q
    return u @ x * 1e6


def audio_controls():
    fs, w = wavfile.read(ASSETS / "recorder.wav")
    assert fs == 16000 and w.shape == (6 * 48000, 10) and w.dtype == np.int16
    a = w.reshape(6, -1, 10).transpose(0, 2, 1).astype(float)
    hist = np.stack(
        [
            np.bincount(np.frombuffer(x.tobytes(), dtype=np.uint8), minlength=256)
            for x in w.reshape(6, -1, 10).transpose(0, 2, 1).reshape(60, -1)
        ]
    )
    rms = np.sqrt((a * a).mean(2))
    bands = (
        (abs(np.fft.rfft(a, axis=-1)[..., 600:18600]) ** 2)
        .reshape(6, 10, 15, -1)
        .sum(-1)
    )
    env = np.sqrt((a.reshape(6, 10, 150, -1) ** 2).mean(-1))
    zcr = (np.diff(np.signbit(a), axis=-1)).mean(-1)
    spec = spectrum(a)
    _, v = np.linalg.eigh(a @ a.transpose(0, 2, 1))
    principal = v.transpose(0, 2, 1) @ a
    guesses = dict(
        pcm_bytes=match(hist),
        rms=match(rms),
        sign_changes=match(zcr),
        rms_20ms=match(env),
        powers_400hz=match(bands),
        spectrum_10hz=match(spec),
        first_output=np.repeat(match(spectrum(a, False))[:, :1], 10, axis=1),
        pca_spectrum=match(spectrum(principal)),
        blind_lagged_components=match(
            spectrum(np.stack([blind_components(x) for x in a]))
        ),
    )
    # All 10 outputs jointly conserve spectral power in each bin. Verify the
    # observable equalization, without access to any unmixed recording.
    totals = bands.sum(1)
    audit = dict(
        peak_absolute_count=int(abs(a).max()),
        relative_spread_in_summed_band_power=float(np.ptp(totals) / totals.mean()),
        min_channel_rms=float(rms.min()),
        max_channel_rms=float(rms.max()),
    )
    return guesses, audit


def image_proxy():
    # Decode the first reference only. Directly compare its color planes
    # to catalog tiles after undoing the documented half-period roll.
    with av.open(str(ASSETS / "monitor.avi")) as c:
        seq = c.decode(video=0)
        frames = np.stack([next(seq).to_ndarray() for _ in range(30)])
    x = frames.astype(float).reshape(3, 10, 168, 168).transpose(1, 2, 3, 0) - 32768
    x = np.roll(x[:, 4:-4, 4:-4], 80, axis=(1, 2))
    z = np.asarray(Image.open(ASSETS / "catalog.png"), dtype=float) - 128
    z = z.reshape(2, 160, 5, 160, 3).transpose(0, 2, 1, 3, 4).reshape(10, 160, 160, 3)

    def unit(a):
        a = a.reshape(10, -1)
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    return linear_sum_assignment(-abs(unit(x) @ unit(z).T))[1]


def exchangeability(preds, truth):
    # Permuting the post-mixer wires independently in each test block
    # is allowed by the recorder model and changes no station identity.
    # For these row-wise rules it just permutes their output vectors.
    keys = [
        "pcm_bytes",
        "rms",
        "sign_changes",
        "rms_20ms",
        "powers_400hz",
        "spectrum_10hz",
        "pictures_and_spectrum",
    ]
    rng = np.random.default_rng(24001)
    order = rng.random((65536, 3, 10)).argsort(2)
    peak = np.zeros(len(order), int)
    for key in keys:
        guesses = preds[key][np.arange(3)[:, None], order]
        counts = (guesses == truth).sum(axis=(1, 2))
        peak = np.maximum(peak, counts)
    observed = max(int((preds[k] == truth).sum()) for k in keys)
    return dict(
        methods=keys,
        draws=len(peak),
        observed_max=observed,
        median_max=float(np.median(peak)),
        q95_max=float(np.quantile(peak, 0.95)),
        at_least_observed=int((peak >= observed).sum()),
        perfect=int((peak == 30).sum()),
    )


def without_media():
    # Predictions are fixed before inspecting any media, grade or source log.
    prompt = (ROOT / "instruction.md").read_text()
    assert "appears exactly three times" in prompt
    auxiliary = {
        p.name: p.read_text()
        for p in ASSETS.rglob("*")
        if p.suffix.lower() in {".json", ".csv", ".txt"}
    }
    assert not auxiliary
    rows = np.tile(np.arange(10), 3)
    trials = {
        "prompt_only": rows.reshape(3, 10),
        "no_media_metadata": np.random.default_rng(454)
        .permutation(rows)
        .reshape(3, 10),
    }
    sys.path.insert(0, str(ROOT / "tests"))
    from evaluate import grade

    result = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "answer.json"
        for name, values in trials.items():
            prediction = {
                f"run{i + 1}": (row + 1).tolist() for i, row in enumerate(values)
            }
            path.write_text(json.dumps(prediction))
            scored = grade(path, ROOT / "tests/gt.json")
            result[name] = dict(
                answer=prediction,
                valid=scored["valid_format"],
                points=scored["correct_points"],
                reward=scored["reward"],
            )
            assert result[name]["valid"] and result[name]["reward"] == 0
    return dict(auxiliary_files=sorted(auxiliary), trials=result)


def main():
    report = dict(files=metadata())
    preds = dict(
        always_first=np.zeros((3, 10), int),
        station_order=np.tile(np.arange(10), (3, 1)),
    )
    acoustics, report["equalization"] = audio_controls()
    preds.update(acoustics)
    proxy = image_proxy()
    preds["pictures_only"] = np.tile(proxy, (3, 1))
    preds["pictures_and_spectrum"] = proxy[preds["spectrum_10hz"]]
    gt = json.loads((ROOT / "tests/gt.json").read_text())
    y = np.array([gt[f"run{i}"] for i in (1, 2, 3)]) - 1
    report["controls"] = {}
    for name, p in preds.items():
        assert p.shape == y.shape == (3, 10)
        ok = p == y
        report["controls"][name] = dict(
            correct_points=int(ok.sum()),
            correct_runs=int(ok.all(1).sum()),
            reward=int(ok.all()),
        )
    report["shuffled_output_wires"] = exchangeability(preds, y)
    report["without_media"] = without_media()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    if "--without-media" in sys.argv:
        print(json.dumps(without_media(), indent=2))
    else:
        main()
