from pathlib import Path
import sys
import json
import numpy as np
from scipy.signal import welch
from scipy.ndimage import gaussian_filter1d

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "solution"))
import decode as d  # noqa: E402

g, y, w = d.load(R / "environment/assets")
_, diag, x, _ = d.recover(g, y, w)
truth = np.array(list(json.loads((R / "tests/gt.json").read_text()).values()))
order = np.array(diag["reference_ids"]) - 1
for n in (512, 1024, 2048, 4096):
    hz, p = welch(x, fs=16000, nperseg=n, average="median")
    for sm in (0, 100, 200, 400):
        z = np.log(p[..., (hz >= 200) & (hz < 6000)] + 1e-12)
        if sm:
            z -= gaussian_filter1d(z, sm / (16000 / n), axis=-1)
        r = z[:3][np.arange(3)[:, None], order.argsort(axis=1)]
        z -= r.mean((0, 1))
        z /= np.linalg.norm(z, axis=-1, keepdims=True)
        r = z[:3][np.arange(3)[:, None], order.argsort(axis=1)]
        S = z[3:] @ r.mean(0).T
        print(
            "median PSD",
            n,
            sm,
            int((S.argmax(-1) + 1 == truth).sum()),
            "leave out",
            [
                int(
                    (
                        (z[3:] @ np.delete(r, k, axis=0).mean(0).T).argmax(-1) + 1
                        == truth
                    ).sum()
                )
                for k in range(3)
            ],
        )
