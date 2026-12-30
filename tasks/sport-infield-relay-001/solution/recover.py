"""Recover the replay from the optical sheets, without access to the scorer."""

from collections import Counter
from itertools import product, combinations
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.linalg import solve as lin, solve_triangular


def shift(x, d):
    return np.roll(x, -d, axis=0)


def unwrap(a, b):
    # recover local signs from elementary cycles
    c = shift(b, 9)
    d = shift(a, 14)
    labels = [np.zeros(a.shape, np.int8) for _ in range(4)]
    valid = np.zeros(a.shape, np.int8)
    for i in [-1, 1]:
        for j in [-1, 1]:
            for k in [-1, 1]:
                q = abs(a + i * c - j * d - k * b) <= 2
                valid += q
                for label, s in zip(labels, (1, i, j, k)):
                    label[q] = s
    assert valid.min() >= 1
    for label, w in zip(labels, (a, c, d, b)):
        label[(valid != 1) | (w == 0)] = 0
    u, v = np.zeros_like(a), np.zeros_like(b)
    u[a.argmax(0), np.arange(a.shape[1])] = 1
    for h in range(50):
        z = labels[0] * u + labels[1] * shift(v, 9) + labels[2] * shift(u, 14) + labels[3] * v
        z = np.sign(z)
        old = u
        u = np.sign(u + z * labels[0] + shift(z * labels[2], -14))
        v = np.sign(v + z * labels[3] + shift(z * labels[1], -9))
        if np.array_equal(old, u):
            break
    print("edges after", h, "missing", np.sum((u == 0) & (a > 0)), np.sum((v == 0) & (b > 0)))
    # close open edges when remaining magnitude is fixed
    for h in range(25):
        z = a * u + shift(b * v, 9) - shift(a * u, 14) - b * v
        aa = a * (u == 0)
        bb = b * (v == 0)
        r = aa + shift(bb, 9) + shift(aa, 14) + bb
        q = np.sign(z) * ((abs(abs(z) - r) <= 2) & (r > 2))
        uu = np.where(u, u, np.sign(-q + shift(q, -14)))
        vv = np.where(v, v, np.sign(q - shift(q, -9)))
        if np.array_equal(uu * a, u * a) and np.array_equal(vv * b, v * b):
            break
        u, v = uu, vv
    print("edges after", h, "missing", np.sum((u == 0) & (a > 0)), np.sum((v == 0) & (b > 0)))
    H = np.eye(35)
    R = np.vstack([shift(H, d) - H for d in (9, 14)])
    for j in np.where((((u == 0) & (a > 0)) | ((v == 0) & (b > 0))).any(0))[0]:
        unknown = np.r_[u[:, j], v[:, j]] == 0
        rhs = np.r_[u[:, j] * a[:, j], v[:, j] * b[:, j]]
        raw = np.r_[a[:, j], b[:, j]]
        known = (~unknown) | (raw == 0)
        H0 = np.linalg.lstsq(R[known], rhs[known], rcond=None)[0]
        est = np.sign(R @ H0).astype(int)
        u[:, j] = np.where(u[:, j], u[:, j], est[:35])
        v[:, j] = np.where(v[:, j], v[:, j], est[35:])
    val = np.linalg.pinv(R) @ np.vstack((u * a, v * b))
    return val - val[0]


def early_sites(t):
    # A conservative reachable set. Overlaps contribute a single column.
    S = set()
    for x, y in P + D + [B[0]]:
        S.update((x + i, y + j) for i, j in product(range(-2 * t, 2 * t + 1), repeat=2))
    S.update((i, -60 + j) for i, j in product(range(-9 * t, 9 * t + 1), range(0, 9 * t + 1)))
    return sorted(S)


D = [(0, -3), (0, -69), (64, 6), (32, 46), (-64, 6), (-32, 46)]
B = [(0, -60), (60, 0), (0, 60), (-60, 0)]
P = [(52, 8), (-8, 52), (-52, -8)]


def line(a, b, n):
    for k in range(1, n):
        yield tuple(round((x * (n - k) + y * k) / n) for x, y in zip(a, b))


def sample(t, i, q, r):
    if t <= 2:
        return q
    return tuple(round(((8 - i) * x + i * y) / 8) for x, y in zip(q, r))


def solve(g, shots, players):
    slots = [j for j, x in enumerate(g) if x]

    def fits(t, q, r):
        return all(sample(t, i, q, r) in shots[t][i] for i in slots)

    reach = [[{p} for p in D + [B[0]] + P]]
    links = []
    for t in range(34):
        moves = {}
        for x, y in set.union(*reach[-1]):
            a = 2 if t < 2 else 3
            moves[x, y] = {
                p
                for p in product(range(x - a, x + a + 1), range(y - a, y + a + 1))
                if fits(t, (x, y), p)
            }
        reach.append([set().union(*(moves[q] for q in state)) for state in reach[-1]])
        links.append(moves)
    for j, r in enumerate(reach[-1]):
        reach[-1][j] = {p for p in r if fits(34, p, p)}
    for t in range(33, -1, -1):
        for j, r in enumerate(reach[t]):
            reach[t][j] = {q for q in r if links[t][q] & reach[t + 1][j]}

    def holders(t, p, n=3):
        if any(shots[tick][k][p] < 2 for tick in range(t, t + n - 1) for k in slots):
            return []
        return [str(j + 1) for j in range(6) if all(p in reach[i][j] for i in range(t, t + n))]

    def ok(t, p, w, q):
        a = p
        for k in range(t + 1, w + 1):
            b = tuple(round((x * (w - k) + y * (k - t)) / (w - t)) for x, y in zip(p, q))
            if not fits(k - 1, a, b):
                return False
            a = b
        return True

    paths = []
    for t in range(1, 30):
        for a in set.union(*reach[t][:6]):
            first = holders(t, a)
            if not first or not ok(0, B[0], t, a):
                continue
            for target, b in enumerate(B[1:], 1):
                for v in range(t + 3, 33):
                    if not ok(t + 2, a, v, b):
                        continue
                    for c, d in product(first, holders(v, b)):
                        if d in holders(v, b, 35 - v):
                            paths.append((t, a, v, target, c + d))
                        if target == 1:
                            continue
                        for j in range(v + 3, 33):
                            if ok(v + 2, b, j, B[1]):
                                for e in holders(j, B[1], 35 - j):
                                    paths.append((t, a, v, target, c + d + e, j))

    # Overapproximate all samples that a legal non-ball trajectory
    # could have produced. An uncovered observation must be a ball.
    for t in range(34):
        for role, state in enumerate(reach[t]):
            for q in state:
                for p in links[t][q] & reach[t + 1][role]:
                    for j in slots:
                        players.add((t, j, sample(t, j, q, p)))
    records = []
    for path in paths:
        target, chain = path[3:5]
        # Uniqueness at the sampled instant does not require uniqueness
        # of the two underlying integer positions.
        tick = path[0]
        alignment = []
        for role in range(6):
            possible = {
                sample(tick, slots[1], q, p)
                for q in reach[tick][role]
                for p in links[tick][q] & reach[tick + 1][role]
            }
            (position,) = possible
            alignment.append(list(position))
        emitted = {
            (t, j, sample(t, j, ball(path, t), ball(path, t + 1))) for t in range(34) for j in slots
        }
        for pair in combinations(range(3), 2):
            if all(reach[0][7 + j] for j in pair) and set(range(target - 1)) <= set(pair):
                m = tuple(int(x in pair) for x in range(3))
                records.append((m, target, chain, emitted, tick, alignment))
    return records


def ball(r, i):
    t, a, v, k, chain, *later = r
    events = [(0, B[0]), (t, a), (t + 2, a), (v, B[k])]
    if later:
        events.extend([(v + 2, B[k]), (later[0], B[1])])
    for (u, p), (w, q) in zip(events, events[1:]):
        if i <= w:
            return ([p] + list(line(p, q, w - u)) + [q])[i - u]
    return events[-1][1]


def decode(data):
    gates = sorted({z for t in data[:3] for z in t.values() if sum(z) == 3})
    print("identified", len(gates))
    if len(gates) == 15:
        gates = sorted(gates + [tuple(map(int, 6 - np.sum(gates, axis=0)))])
    assert len(gates) == 16 and np.all(np.sum(gates, axis=0) == 6)
    shots = [[Counter({q: z[i] for q, z in t.items() if z[i]}) for i in range(8)] for t in data]
    players = set()
    options = [solve(g, shots, players) for g in gates]
    required = {
        (t, j, p) for t, s in enumerate(shots[:34]) for j, counts in enumerate(s) for p in counts
    } - players
    counts = np.array([data[0][q] for q in P])
    fits = []
    total = 0
    for choice in product(*options):
        total += 1
        if not np.array_equal(np.array([r[0] for r in choice]).T @ gates, counts):
            continue
        if not required.issubset(set.union(*(r[3] for r in choice))):
            continue
        fits.append(choice)
    print(
        total,
        "possible combinations;",
        len(fits),
        "consistent;",
        len(required),
        "mandatory ball samples",
    )
    (records,) = fits
    return {
        "plays": [
            ["".join(map(str, g)), "".join(map(str, m)), k, c, tick, alignment]
            for g, (m, k, c, _, tick, alignment) in zip(gates, records)
        ]
    }


def solve_replay(root):
    p = np.array(Image.open(root / "point.png"), float)
    halves = np.stack([np.asarray(Image.open(root / f"{i:02d}.png"), np.int32) for i in range(35)])
    a, b = halves.reshape(35, 2, 2, 16, 4, 16).transpose(1, 0, 2, 4, 3, 5).reshape(2, 35, -1)
    z = unwrap(a, b).reshape(35, 8, -1)

    def atom(q):
        x, y = q
        return p[96 + y : 192 + y : 6, 96 - x : 192 - x : 6].ravel()

    sites = early_sites(1)
    X = np.stack([atom(q) for q in sites]).T

    lead = [sites.index(q) for q in P]

    anchors = D + [B[0]] + P

    # Model early differences as nonnegative transfers out of the
    # ten starting clusters. Use one plausible origin for shared sites.
    def mat(points):
        values = []
        table = []
        for x, y in points:
            if (x, y) in anchors:
                continue
            for j, (a, b) in enumerate(anchors):
                if max(abs(a - x), abs(b - y)) <= (2 if points == sites else 4) or (
                    j == 6 and -60 <= y <= -42 and abs(x) <= 18
                ):
                    values.append(atom((x, y)) - atom((a, b)))
                    table.append((j, x, y))
                    break
        return np.stack(values, axis=1) / 5000, np.array(table)

    A, ia = mat(sites)
    H, ih = mat(early_sites(2))

    def nonneg(Z, y, pen):
        M = Z @ Z.T
        M.flat[:: len(M) + 1] += 0.001
        rhs = Z @ y - pen
        active = np.ones(len(Z), bool)
        for i in range(30):
            x = np.zeros(len(Z))
            x[active] = lin(M[active][:, active], rhs[active], assume_a="pos")
            new = np.where(active, x > 1e-6, rhs - M @ x > 0.00001)
            if np.array_equal(new, active):
                break
            active = new
        return x.clip(min=0)

    # Hypothesize nearly steady starts with the runners advancing along
    # the paths and a fair ball. Enumerate the two rounded displacements
    # together. The projection at the end checks these calibration priors.
    first_table = {tuple(r): i for i, r in enumerate(ia)}

    def catalog():
        for k, (j, x, y) in enumerate(ih):
            a, b = anchors[j]
            for u in set([(x - a) // 2, (x - a + 1) // 2]):
                for v in set([(y - b) // 2, (y - b + 1) // 2]):
                    if j >= 7 and min(u * [-1, -1, 1][j - 7], v * [1, -1, -1][j - 7]) < 1:
                        continue
                    if j == 6 and abs(x) > y + 62:
                        continue
                    index = first_table.get((j, u + a, v + b), -1)
                    if index >= 0 or (u == 0 and v == 0 and j < 6):
                        yield (index, k, j)

    aa, hh, jj = np.array(list(catalog())).T
    S = np.column_stack([A, np.zeros(len(A))])[:, aa]
    T = H[:, hh]

    def unpack(r):
        x = np.bincount(aa + 1, weights=r, minlength=len(ia) + 1)[1:]
        b = np.bincount(hh, weights=r, minlength=len(ih))
        return np.r_[x, b]

    # The two log ratios at a site share one signed scale. Cancel it
    # and update the tangent fit with a common support penalty across
    # all eight slots. Assume both home and all lead markers clear.
    def cal(y, r, strength, group):
        a, b = y[1:3]
        d = np.hypot(a, b)
        C = np.stack([jj == 6, jj >= 7])
        r = r.copy()
        first = 6 * sum(atom(q) for q in D) + 12 * atom(B[0]) + 4 * sum(atom(q) for q in P)
        f = first / 5000

        def weight(x):
            u = x / f
            return np.divide(np.log1p(u), u, out=np.ones_like(u), where=abs(u) > 1e-7)

        loc = np.flatnonzero(r > 0.002)
        for t in range(12):
            dx = S @ r
            dv = T @ r
            Z = S * (b * weight(dx) / d)[:, None] - T * (a * weight(dv) / d)[:, None]
            Z = np.vstack([Z, C * 4])
            goal = np.r_[np.zeros(len(a)), 48.0, 48.0]
            norm = np.linalg.norm(Z, axis=0)
            res = goal - Z @ r
            pen = strength / (0.08 + group + 0.5 * np.minimum(r, 1))
            g = (Z.T @ res - pen) / norm
            loc = np.unique(np.r_[loc, np.argsort(-g)[:24]])
            q = nonneg(Z[:, loc].T, goal, pen[loc])
            r.fill(0)
            r[loc] = q
            loc = loc[q > 0.003]
            n = np.bincount(jj, weights=r, minlength=10)[7:]
            first = 6 * sum(atom(q) for q in D) + 12 * atom(B[0]) + n @ X[:, lead].T
            f = first / 5000
        return r

    R = np.zeros((8, len(jj)))
    for t in range(4):
        group = np.minimum(1, np.linalg.norm(R, axis=0) / 1.5) ** 2
        strength = [0, 0, 0.025, 0.04][t]
        R = np.stack([cal(y, r, strength, group) for y, r in zip(z.transpose(1, 0, 2), R)])
        rr = np.stack([unpack(r) for r in R])
    print("Early peak integer residual", abs(rr - rr.round()).max())
    assert abs(rr - rr.round()).max() < 0.1
    R = rr.round()

    def raw(y, r):
        n = np.bincount(ia[:, 0], weights=r[: len(ia)], minlength=10)[7:]
        first = 6 * sum(atom(q) for q in D) + 12 * atom(B[0]) + n @ X[:, lead].T
        h1, h2 = np.log1p(np.array([A @ r[: len(ia)], H @ r[len(ia) :]]) * 5000 / first)
        a, b = y[1:3]
        gain = (a * h1 + b * h2) / (a * a + b * b)
        return first * np.exp(gain * y)

    Y = np.stack([raw(y, r) for y, r in zip(z.transpose(1, 0, 2), R)])

    Q = np.indices((181, 181)).reshape(2, -1).T - 90
    F = np.stack([atom(q) for q in Q]) / 5000
    avg = F.mean(0)
    U = F - avg
    L = np.linalg.cholesky(U.T @ U / len(F) + np.eye(len(avg)) * 0.002)
    D0 = solve_triangular(L, U.T, lower=True).T.copy()
    D0 = np.column_stack([D0, np.full(len(D0), 7.0)])
    N = np.linalg.norm(D0, axis=1)
    D1 = (D0 / N[:, None]).astype("f")

    def prior(u, v):
        ix = cKDTree(Q[u]).query(Q[v])[1]
        estimate = 2 * Q[v] - Q[u[ix]]
        dist = cKDTree(np.vstack([estimate, Q[v]])).query(Q)[0]
        return np.minimum(dist, 6)

    D2 = D0.astype("f")

    def refine(obs, idx, x):
        counts = np.zeros(len(D0))
        counts[idx] = np.maximum(0, x.round())
        z = obs - counts[idx] @ D0[idx]
        for _ in range(12):
            if counts.sum() == 60 and np.linalg.norm(z) < 2:
                sel = np.flatnonzero(counts)
                return sel, counts[sel]
            c = D2 @ z.astype("f")
            add = 2 * c - N**2
            remove = np.where(counts > 0, -2 * c - N**2, -np.inf)
            if max(add.max(), remove.max()) < 1e-3:
                if counts.sum() != 60:
                    break
                active = np.flatnonzero(counts)
                swap = add[None, :] + remove[active, None] + 2 * (D2[active] @ D2.T)
                if swap.max() < 0.01:
                    break
                j, i = divmod(swap.argmax(), len(D0))
                counts[active[j]] -= 1
                counts[i] += 1
                z += D0[active[j]] - D0[i]
                continue
            i, d = (add.argmax(), 1) if add.max() > remove.max() else (remove.argmax(), -1)
            counts[i] += d
            z -= d * D0[i]
        return None

    # Refit fractional sites jointly with their neighbours. Relax
    # the cost of moves away from a constant-velocity prediction.
    def find(y, u, v, scale, offset, reweight):
        obs = solve_triangular(L, y / 5000 - 60 * avg, lower=True)
        obs = np.r_[obs, 420.0]
        rem = obs.copy()
        idx = np.array([], int)
        dist = prior(u, v)
        part = np.empty(0)
        for k in range(63):
            pen = (dist + offset) * min(4, scale / (k + 1)) * (1 if len(u) > 1 else 0)
            if reweight and k >= 33:
                pen += 0.7
                pen[idx] *= np.maximum(0.01, 1 - 2 * part)
            score = D1 @ rem.astype("f") - pen / N
            m = max(20, 70 - 8 * k)
            add = np.argpartition(score, -m)[-m:]
            if k >= 4 and k % 3 == 1:
                nk = idx[np.argsort(-np.abs(part - part.round()))[:22]]
                nb = (nk[:, None] + np.array([-182, -181, -180, -1, 1, 180, 181, 182])).ravel()
                add = np.union1d(add, nb[(nb >= 0) & (nb < len(D0))])
            idx = np.union1d(idx, add)
            design = D0[idx]
            gram = design @ design.T
            gram.flat[:: len(gram) + 1] += 0.1
            rhs = design @ obs - pen[idx]
            active = np.ones(len(idx), bool)
            x = np.empty(len(idx))
            for _ in range(20):
                x.fill(0)
                x[active] = lin(gram[active][:, active], rhs[active], assume_a="pos")
                cand = np.where(active, x > 1.0e-6, rhs - gram @ x > 0.0005)
                if np.array_equal(active, cand):
                    break
                active = cand
            rem = obs - x @ design
            if x.round().sum() == 60 and np.linalg.norm(obs - x.round() @ design) < 3:
                return k, idx[x > 0.5], x[x > 0.5].round()
            if k >= 16 and k % 9 == 7 and (x > 0.5).sum() > 30:
                fix = refine(obs, idx, x)
                if fix:
                    return k, *fix
            idx = idx[x > 0.025]
            part = x[x > 0.025]

        return k, idx, None

    shots = []
    frames = []
    for j, h in enumerate(Y):
        slot = []
        u = v = np.array([0])
        for t, frame in enumerate(h):
            for params in [
                (14, 0.15, True),
                (14, 0.15, False),
                (10, 0, False),
                (28, 0.1, False),
                (5, 0.1, True),
                (18, 0.4, False),
            ]:
                k, idx, counts = find(frame, u, v, *params)
                if counts is not None:
                    break
            else:
                raise ValueError(f"unresolved exposure {j} {t}")
            assert np.linalg.matrix_rank(D0[idx]) == len(idx)
            u, v = v, idx
            slot.append(Counter({tuple(q): int(c) for q, c in zip(Q[idx], counts)}))
            frames.append(sum(atom(q) * c for q, c in slot[-1].items()))
        shots.append(slot)
        print("slot", j, "all frames decoded")
    raw = np.log(np.stack(frames).reshape(8, 35, -1).transpose(1, 0, 2).reshape(35, -1))
    delta = np.stack([abs(shift(raw, lag) - raw) for lag in (9, 14)])
    encoded = np.rint(4095 * delta / delta.max(axis=(0, 1)))
    assert np.array_equal(encoded, np.stack([a, b]))
    print("All", encoded.size, "readings reproduced exactly")
    return decode([{q: tuple(c[q] for c in row) for q in set().union(*row)} for row in zip(*shots)])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "answer.json").write_text(json.dumps(solve_replay(root)) + "\n")
