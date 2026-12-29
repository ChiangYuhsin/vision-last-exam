"""Local identifiability of each recorder output rotation at the logged setting."""

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import build


HERE = Path(build.__file__).resolve().parent
ROOT = HERE.parent


def jacobian(H, observed, undo):
    """Differentiate 15 x 10 band energies along the 45 skew generators."""
    # H[f,j,i] maps station i to intermediate channel j. The leading
    # unknown rotation here acts after the logged inverse output mixer.
    inverse = H.conj().swapaxes(1, 2)
    y = observed @ undo.T
    sources = (inverse @ y[..., None])[..., 0]
    energy = (abs(sources) ** 2).reshape(15, 1200, 10).sum(1)
    scale = energy.mean()
    rows = []
    u, v = np.triu_indices(10, 1)
    for start in range(0, len(y), 1200):
        b = slice(start, start + 1200)
        # Each station gradient is a real matrix. Restriction to the
        # tangent directions E_uv - E_vu gives the angular derivatives.
        gradient = (
            2
            * np.einsum(
                "fi,fij,fk->ijk", sources[b].conj(), inverse[b], y[b], optimize=True
            ).real
        )
        rows.append((gradient[:, u, v] - gradient[:, v, u]) / scale)
    return energy / scale, np.concatenate(rows)


def inspect(H, observed, undo):
    energy, J = jacobian(H, observed, undo)
    # One concentration sum per band is fixed by orthogonality.
    assert J.shape == (150, 45)
    assert np.max(abs(J.reshape(15, 10, 45).sum(1))) < 1e-10
    s = np.linalg.svd(J, compute_uv=False)
    rank = int(np.linalg.matrix_rank(J))
    assert rank == 45
    return {
        "rank": rank,
        "parameters": J.shape[1],
        "min_singular": float(s[-1]),
        "max_singular": float(s[0]),
        "condition": float(s[0] / s[-1]),
        "max_relative_energy_residual": float(np.max(abs(energy - 1))),
    }


def main():
    cfg = json.loads((HERE / "settings.json").read_text())
    h = build.chain(cfg["seed"])
    rng = np.random.default_rng(cfg["outputs"])
    fs, wav = wavfile.read(ROOT / "environment/assets/recorder.wav")
    assert fs == 16000 and wav.shape == (288000, 10)
    bands = slice(600, 18600)
    reports = []
    for index, block in enumerate(np.split(wav, 6)):
        delay = 64 * int(rng.integers(5, 11))
        undo = build.matrix(rng).T
        H = build.channel(h, delay, len(block))[bands]
        observed = np.fft.rfft(block, axis=0)[bands]
        result = inspect(H, observed, undo)
        reports.append(dict(block=index + 1, delay=delay, **result))
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
