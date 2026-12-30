"""Privileged ablation. Give greedy pursuit exact unprocessed exposures."""

from collections import Counter
import numpy as np
from certificate import columns, raw, gates, ix, key
from build import D
from scipy.ndimage import maximum_filter

# Whiten the dictionary, subtract its mean with the known photon count.
u = columns / 5000
mean = u.mean(0)
u -= mean
whitener = np.linalg.inv(np.linalg.cholesky(u.T @ u / len(u) + np.eye(u.shape[1]) * 0.002))
atoms = (u @ whitener.T).astype(np.float32)
residual = ((raw.reshape(-1, len(mean)) / 5000 - 60 * mean) @ whitener.T).astype(np.float32)
energy = np.sum(atoms**2, axis=1)
picks = []
for _ in range(60):
    chosen = (2 * (residual @ atoms.T) - energy).argmax(axis=1)
    picks.append(chosen)
    residual -= atoms[chosen]
truth = np.stack(
    [ix[g == 1, j].transpose(1, 0, 2).reshape(35, 60) for j, g in enumerate(gates)], axis=1
)
guess = np.stack(picks, axis=-1).reshape(35, 8, 60)
exact = np.all(np.sort(guess, axis=-1) == np.sort(truth, axis=-1), axis=-1)
print("Greedy exact exposures", exact.sum(), "of", exact.size)
print("Exact full ticks", exact.all(axis=1).sum(), "of", len(exact))
correct = sum(
    sum((Counter(a) & Counter(b)).values())
    for a, b in zip(guess.reshape(-1, 60), truth.reshape(-1, 60))
)
print("Matched sampled beacons", correct, "of", truth.size)

# A second control gets the exact event log and pickup times. For each
# defender, search the reachable square for a high response common to
# the three open slots, allowing motion during the exposure sweep.

projected = (raw / 5000 - 60 * mean) @ whitener.T
coords = np.indices((181, 181)).reshape(2, -1).T - 90
hits = []
for gate, _, _, _, tick, defense in key["plays"]:
    slots = np.flatnonzero(np.array(list(gate)) == "1")
    matched = (projected[tick, slots] @ atoms.T) / np.sqrt(energy)
    joint = matched[1].copy()
    for j in [0, 2]:
        radius = int(np.ceil(3 * abs(slots[j] - slots[1]) / 8 + 1))
        joint += maximum_filter(matched[j].reshape(181, 181), size=2 * radius + 1).ravel()
    ok = []
    for start, truth_xy in zip(D, defense):
        valid = np.max(abs(coords - start), axis=1) <= 3 * tick + 1
        pos = coords[np.argmax(np.where(valid, joint, -np.inf))]
        ok.append(np.array_equal(pos, truth_xy))
    hits.append(ok)
print(
    "Privileged matched filter",
    np.sum(hits),
    "of 96 positions,",
    np.all(hits, axis=1).sum(),
    "of 16 alignments",
)
