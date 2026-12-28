"""Replay the independent submission, then compare horizontal matching scores."""

import json
import os
from itertools import product
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from PIL import Image
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    linear_sum_assignment,
    milp,
    minimize,
)
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSETS = ROOT / "environment" / "assets"


def read(names):
    return np.array([np.array(Image.open(ASSETS / (n + ".png"))) for n in names], float)


def norm(t, axis=-1):
    t = t - t.mean(axis, keepdims=True)
    return t / np.sqrt((t * t).sum(axis, keepdims=True) + 1e-7)


def score(s, c):
    return (
        norm(s.reshape(48 * 60, -1)) @ norm(c.transpose(1, 0, 2).reshape(48, -1)).T
    ).reshape(48, 60, 48)


def grade(S):
    rows = linear_sum_assignment(S.max(1).T, maximize=True)[1]
    oo = S.argmax(1)[rows, np.arange(48)]
    return rows, oo


def tr(g, f):
    return np.roll(
        f[..., :: 1 - 2 * ((g >> 3) & 1), :: 1 - 2 * ((g >> 2) & 1)],
        12 * (g % 4),
        axis=-1,
    )


def mul(g, h):
    return ((g ^ h) & 12) + ((g + (1 - 2 * ((g >> 2) & 1)) * h) % 4)


def inv(g):
    return (g & 12) + ((2 * ((g >> 2) & 1) - 1) * g) % 4


def hp(t):
    t = t.reshape(*t.shape[:-1], 4, 12)
    t = t - gf(t, 1.25)
    return norm(t.reshape(-1, 1248))


def cliques(M):
    L = {}
    for i in range(32):
        ns = [
            [
                (j, o + 4 * t)
                for o, j in zip(*np.where(M[t * 4 : t * 4 + 4, i] > 0.068))
                if j != i
            ]
            for t in range(1, 4)
        ]
        for sub in product(*ns):
            if len(set(j for j, g in sub)) < 3:
                continue
            p = sorted(((i, 0),) + sub)
            p = tuple((j, mul(inv(p[0][1]), g)) for j, g in p)
            score = [
                M[mul(inv(g), h), j, k]
                for a, (j, g) in enumerate(p)
                for k, h in p[a + 1 :]
            ]
            if min(score) > -0.055 and sum(score) > 0.27:
                L[p] = score
    return sorted(L.items(), key=lambda t: -sum(t[1]))


def pick(L):
    d = {}
    for a, (p, ss) in enumerate(L):
        for b, (j, g) in enumerate(p):
            d.setdefault(j, np.zeros(len(L)))[a] = 1
            for k, h in p[b + 1 :]:
                d.setdefault((j, k, mul(inv(g), h)), np.zeros(len(L)))[a] = 1
    cons = np.stack([d.get(i, np.zeros(len(L))) for i in range(32)])
    pairs = np.stack([v for k, v in d.items() if isinstance(k, tuple)])
    sol = milp(
        -np.array([sum(np.minimum(ss, 0.18)) + 2 * min(ss) for p, ss in L]),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=[LinearConstraint(cons, 3, 3), LinearConstraint(pairs, 0, 2)],
    )
    if sol.x is None:
        return []
    return [t for t, y in zip(L, sol.x) if y > 0.5]


def pack(a, indices):
    return a.reshape(len(a), 1248)[:, indices].reshape(-1, 78)


def unpack(a, indices):
    return a.reshape(-1, 1248)[:, indices.ravel().argsort()].reshape(-1, 26, 48)


def restore(q):
    """Order columns by spectral phase, then align adjacent rows within each group."""
    qn = (q - q.mean((1, 2), keepdims=True)) / q.std((1, 2), keepdims=True)
    w, u = np.linalg.eigh(
        np.corrcoef((qn - qn.mean(-1, keepdims=True)).reshape(-1, 48).T)
    )
    A = (
        np.angle((u[:, -1] + 1j * u[:, -2]) / (u[0, -1] + 1j * u[0, -2]))
        * 48
        / (2 * np.pi)
    )
    A *= np.sign(A[1])
    order = np.argsort((A + 0.5) % 48)
    qr = norm(qn[:, :, order])
    V = np.array(
        [(qr[:, :-1] * np.roll(qr[:, 1:], i * 4, axis=2)).sum(-1) for i in range(12)]
    ).transpose(1, 2, 0)
    k = (V.argmax(-1)[:, None] == V.argmax(-1)).sum(-1)
    G = np.unique(np.sort(np.argsort(-k, axis=1)[:, :4], axis=1), axis=0)
    Q = np.empty_like(qn)
    for g in G:
        sh = np.r_[0, V[g].mean(0).argmax(-1)].cumsum() * 4
        Q[g] = np.array(
            [
                np.roll(t, s, axis=-1)
                for t, s in zip(qn[g][:, :, order].transpose(1, 0, 2), sh)
            ]
        ).transpose(1, 0, 2)
    return Q


def separate(Q):
    """Select four-query groups and fit gains on the 16 transformed copies jointly."""
    F = hp(Q)
    M = np.array([F @ hp(tr(g, Q)).T for g in range(16)])
    H = pick(cliques(M))
    if len(H) != 24:
        raise RuntimeError("Expected 24 source groups")
    indices = np.array(
        [tr(g, np.arange(1248).reshape(26, 48))[:13, :6].ravel() for g in range(16)]
    )
    query_ids = np.array([i for p, s in H for i, g in p])
    J = np.repeat(np.arange(len(H)), 4)
    R = np.array([g for p, s in H for i, g in p])
    aa = 16 * query_ids[:, None] + np.arange(16)
    bb = 16 * J[:, None] + mul(np.arange(16)[None, :], inv(R[:, None]))
    yy, xx = np.mgrid[-1:1:26j, -1:1:48j]
    basis = np.array([xx, yy, xx**2, yy**2, xx * yy]).reshape(5, -1)

    def func(params, extract=False):
        a = np.exp(params[:96])
        A = np.zeros((512, 384))
        A[aa, bb] = a[:, None]
        gain = 1 + params[96:].reshape(32, 5) @ basis
        f = Q.reshape(32, -1)
        off = (f / gain).sum(1, keepdims=True) / (1 / gain).sum(1, keepdims=True)
        b = (f - off) / gain
        B = pack(b, indices)
        X = solve(A.T @ A + np.eye(384) * 1e-10, A.T @ B, assume_a="pos")
        D = B - A @ X
        if extract:
            return unpack(X, indices), unpack(D, indices)
        d = unpack(D, indices).reshape(32, -1)
        da = -np.einsum("ijk,ijk->i", D[aa], X[bb]) * a
        dg = (
            -(d - (d / gain).sum(1, keepdims=True) / (1 / gain).sum(1, keepdims=True))
            * b
            / gain
        )
        return 0.5 * np.square(D).sum(), np.r_[da, (dg @ basis.T).ravel()]

    def demix():
        B = np.array(
            [
                [1 if i in (j, k) else 0 for i in range(4)]
                for j in range(4)
                for k in range(j + 1, 4)
            ]
        )
        initial = np.array(
            [np.linalg.pinv(B) @ np.log(np.maximum(0.055, s)) for p, s in H]
        )
        initial += np.log(
            Q.reshape(32, 26, 4, 12)
            .__sub__(gf(Q.reshape(32, 26, 4, 12), 1.25))
            .reshape(32, -1)
            .std(1)[query_ids]
        ).reshape(24, 4)
        initial -= initial.mean(1, keepdims=True)
        res = minimize(
            func,
            np.r_[initial.ravel(), np.zeros(160)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1, 1)] * 96 + [(-0.16, 0.16)] * 160,
            options=dict(maxiter=160, ftol=1e-10, maxcor=18),
        )
        X, D = func(res.x, True)
        return res, X, D

    _, X, D = demix()
    return H, X, float(np.sqrt(np.mean(D**2)))


def geometry(z, c):
    """Project the slices and infer a row permutation and slice orientations."""
    y, x = np.mgrid[:128, :128] - 63.5
    a = np.deg2rad(np.arange(0, 360, 2))

    def project():
        P = []

        for t in a[:90]:
            d = (x * np.cos(t) + y * np.sin(t)).ravel() + 96
            i = d.astype(int)
            M = csr_matrix(
                (
                    np.r_[1 - d + i, d - i],
                    (np.r_[i, i + 1], np.tile(np.arange(d.size), 2)),
                ),
                shape=(193, d.size),
            )
            P.append((M @ z.reshape(48, -1).T).T)
        P = np.array(P)
        return np.concatenate((P, P[:, :, ::-1]))[:, :, 10:170]

    P = project()
    ori = np.array(
        [(np.arange(91) * s + j) % 180 for s in [1, -1] for j in range(0, 180, 6)]
    )
    sim = P[ori[:, [5, 45, 81]]].transpose(2, 0, 1, 3)
    ss = score(gf(sim[..., 33:139], 1.2), gf(c[..., 33:139], 1.2))
    rr, tt = grade(ss)
    views = np.array([i for i in range(1, 91, 2) if i not in (5, 45, 81)])
    Pred = P[ori[tt][:, views].T, rr]
    return P, ori, tt, rr, views, Pred


def search(Pred, T):
    ans = []
    for a in Pred:
        crops = win(a[:, 45:125], (26, 48)).reshape(-1, 1248).astype("f")
        ans.append((norm(crops) @ T.T).reshape(23, 33, 24, 16))
    return np.stack(ans).transpose(3, 0, 1, 2, 4)


def record(A, views):
    allidx = A.reshape(24, len(views), -1).argmax(2)
    best = A.reshape(24, len(views), -1).max(2)
    i, v = linear_sum_assignment(best, maximize=True)
    y, x, g = np.unravel_index(allidx[i, v], (23, 33, 16))
    return np.array([views[v], x + 45, y, g]).T


def refine(rec, geometry_data, X, A0, fixed=None):
    """Refit the shared projection model. A fixed grid is used only in the audit."""
    P, ori, tt, rr, views, Pred = geometry_data
    # Fit a common projection model using the other views
    t = gf(Pred, 1.15)
    raw = (t - 350) / 200
    raw = raw - 0.030 * raw**2 + 0.3 * np.maximum(raw - 2, 0) ** 2
    fn = [
        (Pred - t) / 200,
        (gf(Pred, 2.4) - t) / 200,
        (gf(Pred, 5) - t) / 200,
        (gf(Pred, 0.65) - t) / 200,
        (gf(t, 0.8, axis=1) - t) / 200,
        (gf(t, 1.6, axis=1) - t) / 200,
    ]
    for j in [1, 2, 4]:
        neighbor = (
            P[(ori[tt][:, views].T + j) % 180, rr]
            + P[(ori[tt][:, views].T - j) % 180, rr]
        ) / 2
        fn.append((gf(neighbor, 0.92) - t) / 200)
    col = (np.arange(160) - 86) / 38
    row = (np.arange(48)[:, None] - 20) / 20
    fn.extend(
        [
            col,
            col**2,
            col**3,
            row,
            row**2,
            col * row,
            ((t - 350) / 200) ** 2,
            raw * row,
            raw * col,
        ]
    )
    features = np.stack([raw] + [np.broadcast_to(m, t.shape) for m in fn], axis=-1)

    def getpatch(v, x, y):
        return features[np.searchsorted(views, v), y : y + 26, x : x + 48].reshape(
            1248, -1
        )

    def center(a):
        return a - a.mean(0)

    a = np.stack([center(getpatch(v, x, y)) for v, x, y, g in rec])
    b = -np.stack([tr(g, X[i]).ravel() for i, (_, _, _, g) in enumerate(rec)])
    b = norm(b)
    out = A0.copy()
    out.fill(-1)
    for i, (vi, xi, yi, gi) in enumerate(rec):
        w = np.delete(np.arange(24), i)
        # Some reconstructed pixels near metal were clipped
        w = w[~np.isin(w, [10, 23])]
        h = np.eye(a.shape[-1])[0]
        for it in range(4):
            fit = a[w] @ h
            scales = np.sum(fit * b[w], axis=1)
            diff = scales[:, None] * b[w] - fit
            weight = np.minimum(1, 0.48 / (np.abs(diff) + 1e-6))
            At = (a[w] * weight[:, :, None]).reshape(-1, len(h)).T
            reg = np.r_[1000, np.full(9, 18), np.full(6, 28), 80, 70, 70]
            h = np.linalg.solve(
                At @ a[w].reshape(-1, len(h)) + np.diag(reg),
                At @ (scales[:, None] * b[w]).ravel() + reg * np.eye(len(h))[0],
            )
        # Candidate fitting including a weak residual correction for detector bias
        residual = np.zeros((48, 160))
        count = np.zeros_like(residual)
        for j, e in zip(w, diff):
            v, x, y, g = rec[j]
            residual[y : y + 26, x : x + 48] += np.clip(e.reshape(26, 48), -0.52, 0.52)
            count[y : y + 26, x : x + 48] += 1
        residual /= count + 9
        mask = A0[i, :, :, :, gi]
        top = np.argpartition(-mask.ravel(), 50)[:50]
        grid = zip(*np.unravel_index(top, mask.shape))
        if fixed is not None:
            v, _, row, g = fixed[i]
            if g != gi:
                raise RuntimeError("Orientation changed")
            grid = ((np.searchsorted(views, v), row, j) for j in range(33))
        for iv, y, x0 in grid:
            x = x0 + 45
            f = getpatch(views[iv], x, y) @ h
            bias = residual[y : y + 26, x : x + 48].ravel()
            corr = float(norm(f + 0.55 * bias) @ b[i])
            out[i, iv, y, x0, gi] = 0.85 * corr + 0.15 * mask[iv, y, x0]
    return out


def replay():
    """Build the complete submission using only the images."""
    z = read(["z%02d" % i for i in range(48)]) - 128
    q = read(["q%02d" % i for i in range(1, 33)])
    c = read(["cal%02d" % i for i in (5, 45, 81)])
    H, X, rms = separate(restore(q))
    data = geometry(z, c)
    views, Pred = data[-2:]
    T = norm(np.stack([tr(g, X) for g in range(16)], 1).reshape(384, -1)).astype("f")
    A0 = search(np.exp(-gf(Pred, 1.12) * 0.00032), T)
    initial = record(A0, views)
    A1 = refine(initial, data, X, A0)
    second = record(A1, views)
    passes = [initial]
    if not np.array_equal(second, initial):
        passes.append(second)
        A1 = (A1 + refine(second, data, X, A0)) / 2
    rec = record(A1, views)
    ans = {"q%02d" % i: [] for i in range(1, 33)}
    for (v, x, y, g), (p, _) in zip(rec, H):
        for i, r in p:
            h = ((r ^ g) >> 2) & 1
            t = ((r ^ g) >> 3) & 1
            ans["q%02d" % (i + 1)].append(list(map(int, [v, x, y, h, t])))
    assert all(len(a) == 3 for a in ans.values())
    return json.dumps(ans).encode(), (data, X, rms, passes, A0, A1, rec)


def summarize(scores, true_x, pred_x):
    a = float(scores[true_x - 45])
    b = float(scores[pred_x - 45])
    return dict(
        best_x=int(np.argmax(scores)) + 45,
        true_score=round(a, 8),
        submitted_score=round(b, 8),
        true_minus_submitted=round(a - b, 8),
    )


def diagnose(frozen, state):
    """Read labels only after serializing the complete independent prediction."""
    archived = (HERE / "answer.json").read_bytes()
    if frozen + b"\n" != archived:
        raise ValueError("Replay differs from archived submission")
    prediction = json.loads(frozen)
    truth = json.loads((ROOT / "tests" / "gt.json").read_bytes())
    if prediction.keys() != truth.keys():
        raise ValueError("Query keys differ")
    errors = {}
    correct = exact = 0
    for key, records in prediction.items():
        exact += int(sorted(records) == sorted(truth[key]))
        for actual, expected in zip(sorted(records), sorted(truth[key]), strict=True):
            if actual == expected:
                correct += 1
                continue
            if actual[0] != expected[0] or actual[2:] != expected[2:]:
                raise ValueError("Unexpected non-horizontal error")
            errors.setdefault((expected[0], expected[1], actual[1]), []).append(key)
    data, X, rms, passes, A0, A1, rec = state
    views, Pred = data[-2:]
    full = np.mean([refine(stage, data, X, A0, fixed=rec) for stage in passes], axis=0)
    results = []
    for (v, true_x, pred_x), keys in sorted(errors.items()):
        i = int(np.flatnonzero(rec[:, 0] == v).item())
        _, x, y, g = rec[i]
        j = np.searchsorted(views, v)
        pair = [true_x - 45, pred_x - 45]
        refined = full[i, j, y, :, g]
        if (
            x != pred_x
            or np.any(A1[i, j, y, pair, g] == -1)
            or not np.allclose(A1[i, j, y, pair, g], refined[pair], rtol=0, atol=1e-7)
        ):
            raise ValueError("Submitted pair does not reproduce")
        a = np.exp(-gf(Pred[j], 1.12) * 0.00032)
        crops = win(a[y : y + 26, 45:125], (26, 48)).reshape(33, 26, 48)
        b = tr(g, X[i])

        def centered(t):
            return norm((t - t.mean(-2, keepdims=True)).reshape(-1, 1248))

        baseline = norm(crops.reshape(33, -1)) @ norm(b.ravel())
        np.testing.assert_allclose(baseline, A0[i, j, y, :, g], rtol=0, atol=2e-6)
        alt = (centered(crops) @ centered(b).T).ravel()
        results.append(
            dict(
                view=v,
                y=int(y),
                true_x=true_x,
                submitted_x=pred_x,
                queries=keys,
                both_in_original_shortlist=True,
                initial=summarize(baseline, true_x, pred_x),
                refined=summarize(refined, true_x, pred_x),
                initial_column_centered=summarize(alt, true_x, pred_x),
            )
        )
    return dict(
        analysis="post hoc",
        archive_byte_match=True,
        exact_queries=exact,
        queries=len(prediction),
        correct_records=correct,
        records=sum(map(len, prediction.values())),
        normalized_demixing_rms=round(rms, 10),
        candidate_x_inclusive=[45, 77],
        comparisons=results,
    )


if __name__ == "__main__":
    frozen, state = replay()
    report = diagnose(frozen, state)
    (HERE / "diagnosis.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
