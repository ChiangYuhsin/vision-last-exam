"""Audit SuperCam CA0 LIBS microphone products and their PDS index entries."""

from pathlib import Path

import numpy as np

from fits import parts


def read_audio(path):
    """Read 29 recorded shots (not the 30 laser telemetry rows), in Pa."""
    path = Path(path)
    tables = {h.get("EXTNAME"): (h, offset) for h, offset in parts(path)}
    h = tables[None][0]
    fixed = dict(
        LIBS_MIC="T",
        MIC_GAIN="1",
        MIC_SAMP="100000",
        MIC_DOWN="F",
        HSS_NUMW="174000",
        PARS_ERR="F",
        DP_M_SAT="T",
        DP_M_SAN="0",
        DP_M_SAL="0",
        DP_M_FTL="2000",
        DP_M_FTH="25000",
        ACTIVES="30",
    )
    if any(h.get(k) != v for k, v in fixed.items()):
        raise ValueError(f"{path}: sensor configuration or quality flags")
    fields = path.name.lower().split("_")
    if (
        fields[4] != "ca0"
        or fields[1:3] != h["EDRFILE"].split("_")[2:4]
        or int(h["SCMDPNTN"]) != int(path.name[-10:-8])
        or not 0 < int(fields[2]) - float(h["MIC_SCLK"]) < 32
    ):
        raise ValueError(f"{path}: product, clock or point mismatch")

    def read(name, prefix, form, dtype):
        hdr, offset = tables[name]
        if (
            hdr["XTENSION"] != "BINTABLE"
            or int(hdr["NAXIS1"]) != 29 * np.dtype(dtype).itemsize
            or int(hdr["NAXIS2"]) != 6000
            or int(hdr["TFIELDS"]) != 29
            or any(
                hdr[f"TTYPE{i + 1}"] != f"{prefix}{i}" or hdr[f"TFORM{i + 1}"] != form
                for i in range(29)
            )
        ):
            raise ValueError(f"{path}: unexpected {name} schema")
        raw = np.fromfile(path, dtype, count=29 * 6000, offset=offset)
        return raw.reshape(6000, 29).T

    if read("SATURATION", "Saturation", "B", "u1").any():
        raise ValueError(f"{path}: saturated samples")
    x = read("SOUND", "Shot", "E", ">f4").astype(float)
    if not np.isfinite(x).all() or np.any(np.ptp(x, axis=1) == 0):
        raise ValueError(f"{path}: missing or constant waveform")
    return x


def split(x):
    """Return window peak and diagnostics. Only the peak defines the ranking."""
    amp = np.abs(x)
    times = 600 + amp[:, 600:1900].argmax(axis=1)
    peaks = amp[np.arange(len(x)), times]
    winner = int(peaks.argmax())
    # Keep start/stop transients out of this independent background check.
    background = np.maximum(amp[:, 200:600].max(1), amp[:, 1900:5900].max(1))
    return {
        "peak": float(peaks[winner]),
        "shot": winner + 1,
        "sample": int(times[winner]),
        "first": int(times.min()),
        "last": int(times.max()),
        "margin": float(peaks[winner] - np.sort(peaks)[-2]),
        "min_ratio": float(np.min(peaks / np.maximum(background, 1e-30))),
        "outside": int(np.sum(background >= peaks)),
    }
