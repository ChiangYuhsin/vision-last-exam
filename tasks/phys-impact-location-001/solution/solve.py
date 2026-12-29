"""Solve from differential maps and two PCM channels."""

import json
import sys
from pathlib import Path

import av
import numpy as np


from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

N = 55 * 53
offsets = [(x, y) for y in range(4) for x in range(-3, 4) if y or x > 0]
cells = np.arange(N).reshape(55, 53)
patch = np.lib.stride_tricks.sliding_window_view(cells, (4, 4)).reshape(-1, 16)
a, b = np.triu_indices(16, 1)
panel = np.array(
    [offsets.index((j % 4 - i % 4, j // 4 - i // 4)) for i, j in zip(a, b)]
)
i, j = patch[:, a], patch[:, b]
q = np.eye(16) - 1 / 16
basis = -0.5 * np.einsum("ki,kj->kij", q[a], q[b])
basis = basis + basis.transpose(0, 2, 1)
ref = np.arange(len(patch)).reshape(52, 50)[1::5, 2::6].ravel()
ri, rj = np.broadcast_arrays(patch[:, :, None], patch[:, None, :])
g1, g2 = np.triu_indices(8)


def gains(s):
    # A local squared distance matrix must give a PSD centered Gram
    # matrix of rank at most eight. Fit the missing relative scales.
    y = s[ref]
    scale = np.bincount(panel) / np.bincount(panel, y.mean(axis=0))
    jac = np.zeros((len(ref), 24, 16, 16))
    for k in range(24):
        jac[:, k] = np.einsum("nk,kij->nij", y[:, panel == k], basis[panel == k])
    for _ in range(12):
        gram = np.einsum("nkij,k->nij", jac, scale)
        val, v = np.linalg.eigh(gram)
        bot = v[:, :, :8]
        w = bot[:, None].swapaxes(-1, -2) @ jac @ bot[:, None]
        mat = w.transpose(0, 2, 3, 1).reshape(-1, 24)
        step = np.linalg.lstsq(mat[:, :-1], -mat @ scale, rcond=None)[0]
        scale[:-1] += step
        if abs(step).max() < 1e-9:
            break
    return scale


def reconstruct(frame):
    s = frame[panel[None, :], i] ** 2
    scale = gains(s)
    target = s * scale[panel]
    # Sum local projectors that annihilate the affine coordinate space.
    gram = (target @ basis.reshape(120, -1)).reshape(-1, 16, 16)
    val, v = np.linalg.eigh(gram)
    null = q - v[:, :, -8:] @ v[:, :, -8:].transpose(0, 2, 1)
    stress = coo_matrix((null.ravel(), (ri.ravel(), rj.ravel())), shape=(N, N)).tocsc()
    lam, V = eigsh(stress, k=10, sigma=-1e-8, v0=np.linspace(0, 1, N))
    # One translation mode, eight oscillatory coordinates, one gap check.
    V = V[:, 1:9]
    edges = V[i[ref]] - V[j[ref]]
    mat = edges[:, :, g1] * edges[:, :, g2]
    coef = np.linalg.lstsq(mat.reshape(-1, 36), target[ref].ravel(), rcond=None)[0]
    metric = np.zeros((8, 8))
    metric[g1, g2] = coef / (1 + (g1 != g2))
    metric[g2, g1] = metric[g1, g2]
    xyz = V @ np.linalg.cholesky(metric)
    # Normalization neglects unobservable spatial means. The calibration
    # bound in authoring/certificate.py includes this approximation.
    xyz *= np.sqrt(2 / np.mean((xyz**2).sum(axis=1)))
    x = xyz.reshape(55, 53, 8)[6::14]
    pads = (x[:, 2:45:14] - x[:, 9:52:14]).reshape(16, 8)
    return pads, scale, lam


def read(file):
    with av.open(str(file)) as f:
        a = np.array([p.to_ndarray() for p in f.decode(video=0)])
    with av.open(str(file)) as f:
        b = np.concatenate([p.to_ndarray().ravel() for p in f.decode(audio=0)])
    a = a.reshape(-1, 24, N)
    b = b.reshape(60, 10400, 2)[:, 2640:7760, :]
    return np.expm1(a.astype(float) / 8192) / 40, np.fft.rfft(b, axis=1)[:, 17:641, :]


def audio_matrix(spec):
    y = spec[:, :, 1] / spec[:, :, 0]
    # Remove unknown record gains by balancing the statistical leverages.
    raw = np.hstack([y.real, y.imag])
    for _ in range(120):
        u = np.linalg.svd(raw, full_matrices=False)[0][:, :16]
        raw /= np.sqrt((u * u).sum(axis=1, keepdims=True) * 60 / 16)

    # Whiten the known second moment, retaining one common direction.
    e = u.sum(axis=0) / np.sqrt(60.0)
    z = (u.T @ raw).T
    z = z + (np.sqrt(80 / 2160) - 1) * (z @ e)[:, None] * e
    z = z.reshape(2, 624, 16).transpose(1, 2, 0)
    return z, e, u


def match(pads, spec, report=False):
    z, e, u = audio_matrix(spec)
    v = pads * np.sqrt(2)
    common = np.ones(16) / 4
    G = v @ v.transpose(0, 2, 1)
    H = z @ z.transpose(0, 2, 1)
    a = np.trace(H, axis1=1, axis2=2)
    c = (H @ e) @ e
    ix = np.arange(156**2)
    ij = np.stack([ix // 156, ix % 156 + 156], axis=1)
    # Reduce each projection equation to differences of two pair sums.
    sums = []
    for pair in (ij, ij + 312):
        Q = H[pair].sum(axis=1)
        m = Q @ e
        sums.append(
            (
                np.trace(Q, axis1=1, axis2=2),
                m,
                (m * m).sum(axis=1),
                Q.reshape(-1, 256),
                (Q * Q).sum(axis=(1, 2)),
            )
        )
    (a1, m1, d1, f1, s1), (a2, m2, d2, f2, s2) = sums
    results = []
    for h, V in enumerate(G):
        V = V / np.trace(V)
        r = V @ common
        g = c - a * (common @ r)
        lo, hi = g[ij].sum(axis=1), -g[ij + 312].sum(axis=1)
        idx = hi.argsort()
        start, end = np.searchsorted(
            hi[idx], [lo - 0.00015 * (a1 + a2.max()), lo + 0.00015 * (a1 + a2.max())]
        )
        n = end - start
        x = np.repeat(ix, n)
        y = idx[np.arange(len(x)) + np.repeat(start - (np.cumsum(n) - n), n)]
        scale = a1[x] + a2[y]
        keep = abs(lo[x] - hi[y]) < 0.00015 * scale
        x, y, scale = x[keep], y[keep], scale[keep]
        t0 = len(x)
        q = d1[x] + d2[y] + 2 * np.einsum("ij,ij->i", m1[x], m2[y])
        keep = abs(q / scale**2 - r @ r) < 0.00006
        x, y, scale = x[keep], y[keep], scale[keep]
        t1 = len(x)
        q = s1[x] + s2[y] + 2 * np.einsum("ij,ij->i", f1[x], f2[y])
        keep = abs(q / scale**2 - (V * V).sum()) < 0.0006
        x, y, scale = x[keep], y[keep], scale[keep]
        if not len(x):
            raise ValueError("no compatible tone quartet")
        q = (f1[x] + f2[y]).reshape(-1, 16, 16) / scale[:, None, None]
        eig = np.linalg.eigvalsh(q) - np.linalg.eigvalsh(V)
        score = np.linalg.norm(eig, axis=1)
        best = score.argmin()
        options = np.hstack([ij[x], ij[y] + 312])
        results.append((score[best], h, options[best]))
        if report:
            print(h, t0, t1, len(x), score[best], np.partition(score, 1)[1], flush=True)
    return results, z, e, u, G, H


def orient(results, z, e, u, G, H):
    # Build a sequence of equivariant vectors using powers of each
    # normalized operator. Fit the single orthogonal change of basis.
    first = np.ones(16) / 4
    mapping = np.stack([p for _, f, p in results])

    def signature(seq, unit):
        A = seq / np.trace(seq, axis1=1, axis2=2)[:, None, None]
        r = np.broadcast_to(unit, (len(seq), 16)).copy()
        out = []
        for k in range(6):
            r = np.einsum("nij,nj->ni", A, r)
            r /= np.linalg.norm(r, axis=1, keepdims=True)
            out.append(r)
        return np.vstack(out + [np.sqrt(len(seq)) * unit])

    aa = signature(G[[f for _, f, p in results]], first)
    bb = signature(H[mapping].sum(axis=1), e)
    L, _, R = np.linalg.svd(bb.T @ aa)
    rotation = L @ R
    weights = (
        u
        @ rotation
        @ (
            np.eye(16) * np.sqrt(80)
            + np.outer(first, first) * (np.sqrt(2160) - np.sqrt(80))
        )
    )
    return weights, mapping


def balance(pads, spec):
    return orient(*match(pads, spec))


if __name__ == "__main__":
    workspace = Path(sys.argv[1])
    frames, spec = read(workspace / "scan.mkv")
    pads = np.stack([reconstruct(frame)[0] for frame in frames])
    levels, tones = balance(pads, spec)
    answer = [(levels.argsort().argsort() // 4).tolist(), tones.tolist()]
    (workspace / "answer.json").write_text(json.dumps(answer) + "\n")
