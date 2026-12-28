"""Test pair retrieval by shallow features. No image synthesis or record fitting."""

import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def png(path, expected_bits=16):
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    offset, layout, stream = 8, [], bytearray()
    while offset < len(raw):
        n = int.from_bytes(raw[offset : offset + 4], "big")
        tag = raw[offset + 4 : offset + 8]
        assert tag in {b"IHDR", b"IDAT", b"IEND"}, (path, tag)
        layout.append((tag, n))
        if tag == b"IDAT":
            stream.extend(raw[offset + 8 : offset + 8 + n])
        offset += n + 12
    assert offset == len(raw) and layout[-1] == (b"IEND", 0)
    assert raw[24:29] == bytes([expected_bits, 0, 0, 0, 0])
    if expected_bits == 8:
        return None
    filters = np.frombuffer(zlib.decompress(stream), np.uint8).reshape(26, 97)[:, 0]
    return raw[:33], tuple(layout), bytes(stream[:2]), filters


def features(files):
    headers, layouts, zheaders, filters = zip(*(png(p) for p in files))
    print(
        "IHDR, layout, zlib header variants:",
        *(len(set(x)) for x in (headers, layouts, zheaders)),
    )
    print("PNG contains only IHDR/IDAT/IEND")
    assert len(set(headers)) == len(set(zheaders)) == 1
    a = np.stack([np.asarray(Image.open(p), dtype=float) for p in files])
    assert a.shape == (32, 26, 48)
    axes = (1, 2)
    mu, sd = a.mean(axes), a.std(axes)
    z = (a - mu[:, None, None]) / sd[:, None, None]
    sizes = np.array([p.stat().st_size for p in files])
    print(
        "bytes, mean, SD ranges:",
        *[(float(x.min()), float(x.max())) for x in (sizes, mu, sd)],
    )
    return {
        "name": np.arange(len(a)),
        "bytes": sizes,
        "row_filters": filters,
        "mean": mu,
        "SD": sd,
        "RMS": np.sqrt((a**2).mean(axes)),
        "z_hist": [np.histogram(im, np.linspace(-6, 6, 49))[0] for im in z],
        "z_sorted": np.sort(z.reshape(len(a), -1)),
        "first_row": z[:, 0],
        "last_row": z[:, -1],
        "grad_energy": np.stack(
            [(np.diff(z, axis=d) ** 2).mean(axes) for d in axes], axis=1
        ),
        "block_energy": (z.reshape(len(a), 2, 13, 4, 12) ** 2).mean((2, 4)),
    }


def metrics(values, n, positive):
    # Nearest-neighbor ties share a unit vote. Pool directed votes by unordered pair.
    distances = pdist(np.asarray(values, float).reshape(n, -1))
    matrix = squareform(distances)
    np.fill_diagonal(matrix, np.inf)
    nearest = matrix == matrix.min(axis=1, keepdims=True)
    votes = nearest / nearest.sum(axis=1, keepdims=True)
    hit = (votes + votes.T)[np.triu_indices(n, 1)] / n
    # AUC of negative distance for all unordered pairs. Equal distances get half credit.
    ranks = rankdata(-distances)
    auc = (ranks - (positive + 1) / 2) / (positive * (len(ranks) - positive))
    return [hit, auc]


def run(root, repeats=99999):
    files = [root / "environment/assets" / f"q{i:02}.png" for i in range(1, 33)]
    assets = root / "environment/assets"
    slices = [assets / f"z{i:02}.png" for i in range(48)]
    refs = [assets / f"cal{i:02}.png" for i in (5, 45, 81)]
    assert set(assets.iterdir()) == set(files + slices + refs)
    for p in slices + refs:
        png(p, 8)
        with Image.open(p) as im:
            assert im.size == ((128, 128) if p in slices else (160, 48))
            im.verify()
    print("All 83 assets accounted for, no ancillary PNG chunks")
    feats = features(files)
    labels = json.loads((root / "tests/gt.json").read_text())
    records = np.array([labels[f.stem] for f in files])
    n = len(files)
    assert records.shape == (n, 3, 5)
    views = records[:, :, 0]
    unique, counts = np.unique(views, return_counts=True)
    assert len(unique) == 24 and np.all(counts == 4)
    incidence = (views[:, :, None] == unique).any(axis=1).astype(int)
    assert np.all(incidence.sum(axis=1) == 3)
    shared = incidence @ incidence.T > 0
    i, j = np.triu_indices(n, 1)
    positive = int(shared[i, j].sum())
    print(
        f"Shared-view pairs: {positive}/{len(i)}. Random nonself hit@1 = {positive / len(i):.6f}, AUC = 0.5"
    )
    print(
        "Distinct full records:",
        len(np.unique(records.reshape(-1, 5), axis=0)),
        "of",
        3 * n,
    )
    groups = [set(map(tuple, group)) for group in records]
    assert len({frozenset(g) for g in groups}) == n
    same_record = np.array([bool(groups[a] & groups[b]) for a, b in zip(i, j)])
    print(f"Pairs sharing a full record: {same_record.sum()}/{len(i)}")
    print(
        f"Uniform shuffle with the {n} distinct correct triples supplied: 1/{n}! = {1 / math.factorial(n):.5g}"
    )
    print("Retrieval only. Sharing a view does not recover a record or earn reward.")
    weights = np.vstack([metrics(f, n, positive) for f in feats.values()])
    observed = weights @ shared[i, j]
    record_hits = weights[::2] @ same_record
    print(
        f"Descriptive max nearest-neighbor full-record overlap: {record_hits.max():.5f}"
    )
    # Permute whole query labels together, preserving all co-occurrences and degrees.
    rng = np.random.default_rng(4271)
    exceed = np.zeros(len(weights), int)
    for start in range(0, repeats, 512):
        k = min(512, repeats - start)
        order = rng.permuted(np.broadcast_to(np.arange(n), (k, n)), axis=1)
        null = shared[order[:, i], order[:, j]] @ weights.T
        exceed += (null >= observed - 1e-12).sum(axis=0)
    p = (exceed + 1) / (repeats + 1)
    order = np.argsort(p)
    holm = np.empty_like(p)
    holm[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    print(f"{repeats} random permutations, one-sided p, Holm across {len(p)} tests")
    print("feature        hit@1        p     Holm     AUC        p     Holm")
    for k, name in enumerate(feats):
        print(
            f"{name:13}",
            *(
                f"{v:7.5f}"
                for m in (2 * k, 2 * k + 1)
                for v in (observed[m], p[m], holm[m])
            ),
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
