"""Run the media-only inverse, then certify independently against the instrument."""

import json
from pathlib import Path
import sys
import numpy as np
from rebuild import load_plate

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "solution"))
from solve import read, reconstruct, match, orient  # noqa: E402

frames, spec = read(root / "environment/assets/scan.mkv")
pads, scales, ev = map(np.array, zip(*(reconstruct(f) for f in frames)))
print("scan, candidates after three screens, best and second spectral residual")
est, sel = orient(*match(pads, spec, report=True))
pred = est.argsort().argsort() // 4
answer, schedule = map(np.array, json.loads((root / "tests/gt.json").read_text()))
print(
    "settings, tone numbers recovered", (pred == answer).sum(), (sel == schedule).sum()
)
assert np.array_equal(pred, answer) and np.array_equal(sel, schedule)
print("stress mode 10/9 minimum ratio", min(ev[:, 9] / ev[:, 8]))
print("max continuous setting error", abs(est - answer).max())
print(
    "minimum gap across sorted setting classes",
    np.diff(np.sort(est, axis=1), axis=1)[:, 3::4].min(),
)
gains = np.random.default_rng(17758).uniform(0.55, 1.7, (13, 24))
common = gains * gains * scales
print(
    "max relative gain-square error",
    abs(common / common.mean(axis=1, keepdims=True) - 1).max(),
)

# Independent inverse using all frequencies in the physical calibration,
# no calls to design(), groups(), displays() or stereo().
z = load_plate(Path(sys.argv[1]))
p = z[:, 6:49:14, :]
H = (p[:, :, 2:45:14] - p[:, :, 9:52:14]).reshape(-1, 16)
M = np.vstack([H.real, H.imag])
inv = np.linalg.pinv(M)
print("transfer rank, condition", np.linalg.matrix_rank(M), np.linalg.cond(M))
ratio = spec[:, :, 1] / spec[:, :, 0]
coef = np.hstack([ratio.real, ratio.imag]) @ inv.T
direct = coef.argsort().argsort() // 4
assert np.array_equal(direct, answer)
print("source inverse settings", direct.size)
# Bound both channel DFT perturbations by 5120/2 with one unit slack.
eps = 2561
drive = abs(spec[:, :, 0])
floor = drive - eps
assert floor.min() > 0
upper = np.linalg.norm(H, axis=1) * np.sqrt(56)
kappa = np.linalg.norm((drive + eps) * upper, axis=1) / np.linalg.norm(floor, axis=1)
delta = (kappa[:, None] + upper) * eps / floor
pcm = np.linalg.norm(delta, axis=1).max() * np.linalg.norm(inv, 2)
print("minimum drive DFT lower bound", floor.min())
print("PCM worst setting error in input units", pcm)
assert pcm < 0.5
# For each frame the first panel alone gives 2860 independent positions
# for a mixture of four out of 624 known power fields.
D = ((abs(np.diff(z, axis=2)) ** 2) / 2).reshape(624, -1).T
obs = frames[:, 0].reshape(-1, 55, 53)[:, :, :-1].reshape(13, -1)
W = np.linalg.pinv(D)
fit = obs**2 @ W.T
top = fit.argsort(axis=1)[:, -4:]
assert np.array_equal(np.sort(top, axis=1), schedule)
print("source inverse tone numbers", top.size)
print("source dictionary rank, condition", np.linalg.matrix_rank(D), np.linalg.cond(D))
# Gray-code rounding implies amplitude within da of decoded amplitude.
da = (obs + 1 / 40) * np.expm1(0.5 / 8192)
radius = (da * (2 * obs + da)) @ abs(W.T)
idx = np.arange(len(fit))[:, None]
margin = np.min((fit - radius)[idx, top], axis=1)
other = fit + radius
other[idx, top] = -np.inf
print("minimum certified squared-gain separation", min(margin - other.max(axis=1)))
assert np.all(margin > other.max(axis=1))
# End-to-end consistency with *unquantized* measured transfers.
h = answer @ H.T
k = np.sum(abs(h) ** 2, axis=1) / np.sum((ratio * h.conj()).real, axis=1)
print("max complex response error", abs(k[:, None] * ratio - h).max())
print(
    "class counts per column",
    [np.unique((answer == n).sum(axis=0)).tolist() for n in range(4)],
)
