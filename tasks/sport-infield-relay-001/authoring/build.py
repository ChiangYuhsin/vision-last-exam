"""Regenerate the deterministic optical replay from two external archives."""

import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
B = np.array([[0, -60], [60, 0], [0, 60], [-60, 0], [0, -60]])
D = np.array([[0, -3], [0, -69], [64, 6], [32, 46], [-64, 6], [-32, 46]])
T = np.arange(35)


def events(src):
    for file, game, inning, side, expected in json.loads((HERE / "plays.json").read_text()):
        data = (src / file).read_text("latin1").split("id," + game + "\n")[1].split("\nid,")[0]
        first = [
            line.split(",")[6]
            for line in data.splitlines()
            if line.startswith(f"play,{inning},{side},") and line.split(",")[6] != "NP"
        ][:3]
        assert first == expected and inning < 10
        a, b, c = first
        assert re.fullmatch(r"W|HP|S[1-9]/[^.]+", a)
        assert re.fullmatch(r"(W|HP|[SD][1-9]/[^.]+)\.1-[23]", b)
        occ = [int(b.startswith("D")) + 1, int(b[-1])]
        assert occ[0] < occ[1]
        m = re.fullmatch(r"([1-6])([3456])(?:\(([12])\)(3)?/(FO|GDP))?/B?G[^.]*?(?:\.(.*))?", c)
        target = int(m[3] or 0) + 1
        assert set(range(1, target)) <= set(occ)
        assert m[2] in ["3", "46", "5"][target - 1] and bool(m[4]) == (m[5] == "GDP")
        yield (
            "".join(str(int(x in occ)) for x in range(1, 4)),
            target,
            m[1] + m[2] + (m[4] or ""),
            c,
        )


def walk(points):
    k, p = zip(*points)
    return np.column_stack([np.interp(T, k, x) for x in zip(*p)])


def play(r, mask, target, chain, event):
    start = D.copy()

    a, b = int(chain[0]) - 1, int(chain[1]) - 1
    # An idealized overhead tactics board. Each defender covers or backs up.
    end = start + r.integers(-13, 14, D.shape)
    field = np.array([[5, -27], [2, -51], [46, 0], [26, 32], [-46, 0], [-27, 32]])[a] + r.integers(
        -5, 6, 2
    )
    if a == 0 and target == 3:
        field = np.array([3, -24]) + r.integers(-3, 4, 2)
    end[a] = field
    end[b] = B[target]
    if len(chain) == 3:
        end[2] = B[1]
    pickup = int(r.integers(10, 14))
    release = pickup + 2
    catch = release + int(np.ceil(np.linalg.norm(field - B[target]) / 12))
    assert catch <= 26
    route = [(0, B[0]), (pickup, field), (release, field), (catch, B[target])]
    if len(chain) == 3:
        last = catch + 2 + int(np.ceil(np.linalg.norm(B[target] - B[1]) / 14))
        assert last <= 32
        route.extend([(catch + 2, B[target]), (last, B[1])])
    tracks = []
    for j, (s, e) in enumerate(zip(start, end)):
        dt = pickup if j == a else catch if j == b else int(r.integers(14, 26))
        tracks.append(walk([(0, s), (dt // 2, (s + e) / 2 + r.uniform(-2, 2, 2)), (dt, e)]))
    for j, on in enumerate("1" + mask):
        if on == "0":
            continue
        v = B[j + 1] - B[j]
        lead = 0 if j == 0 else 8 / 60
        dev = r.uniform(-0.04, 0.04) * v[::-1] * [1, -1]
        finish = 1 if j == 0 or j == target - 1 or f"{j}-" in event else lead
        # The replay ends before the would-be arrival of any retired runner.
        retire = j == target - 1 or (j == 0 and len(chain) == 3)
        if retire:
            finish = 0.91
        tracks.append(
            walk(
                [
                    (0, B[j] + lead * v),
                    (10, B[j] + (0.25 if j == 0 else lead + 0.22) * v + dev),
                    (31, B[j] + finish * v),
                ]
            )
        )
    ball = walk(route)
    for (u, start), (v, end) in zip(route, route[1:]):
        for t in range(u, v + 1):
            ball[t] = np.rint(((v - t) * start + (t - u) * end) / (v - u))
    tracks.append(ball)
    return np.rint(np.stack(tracks, 1)).astype(int), pickup


def optics(src):
    p = src / "psf.tif"
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "10556e057e4a68876de68d166745adf2965e58dd19730c666192802e15703f0a"
    )
    u = np.asarray(Image.open(p), float)[24:-24, 224:-224]
    return np.rint(u.reshape(288, 4, 288, 4).mean((1, 3))).astype(np.uint16)


def generate(src, out, seed=932670):
    r = np.random.default_rng(seed)
    psf = optics(src).astype(np.int32)
    rows = list(events(src))
    r.shuffle(rows)
    while True:
        gates = np.zeros((8, 16), int)
        for i in range(16):
            priority = gates.sum(1) + r.random(8) * 2
            gates[np.argsort(priority)[:3], i] = 1
        if len(set(map(tuple, gates.T))) == 16 and np.all(gates.sum(1) == 6):
            break
    poses, pickups = zip(*(play(r, *z) for z in rows))
    tracks = np.stack(poses)
    assert np.abs(np.diff(tracks[:, :, :9], axis=1)).max() <= 3
    assert np.abs(tracks).max() <= 90
    out.mkdir(exist_ok=True, parents=True)
    Image.fromarray(psf.astype(np.uint16)).save(out / "point.png")
    start = np.diff(tracks[:, :3], axis=1)
    assert np.abs(start[:, :, :9]).max() <= 2
    assert np.abs(start[:, :, 9]).max() <= 9 and start[:, :, 9, 1].min() >= 0
    frames = []
    for t in T:
        for j, g in enumerate(gates):
            # Freeze the trigger and two registration cycles, then scan serially.
            f = j if 2 < t < 34 else 0
            pose = np.rint(((8 - f) * tracks[:, t] + f * tracks[:, min(34, t + 1)]) / 8).astype(int)
            frames.append(
                sum(psf[96 + y : 192 + y, 96 - x : 192 - x] for x, y in pose[g == 1].reshape(-1, 2))
            )
    frames = np.stack(frames).astype(np.int32)
    assert np.abs(np.diff(tracks[:, :, -1], axis=1)).max() <= 14
    y = frames[:, ::6, ::6].reshape(35, 8, 16, 16)
    y = np.log(y.astype(float))
    delta = np.stack([abs(np.roll(y, -lag, axis=0) - y) for lag in (9, 14)])
    peak = delta.max(axis=(0, 1))
    assert peak.min() > 0
    values = np.rint(4095.0 * delta / peak).astype(np.uint16)
    for t in T:
        img = values[:, t].reshape(2, 2, 4, 16, 16).transpose(0, 1, 3, 2, 4).reshape(64, 64)
        Image.fromarray(img).save(out / f"{t:02d}.png")
    records = []
    for g, (m, t, c, _), u, tr in zip(gates.T, rows, pickups, tracks):
        slot = np.flatnonzero(g)[1]
        defense = np.rint(tr[u, :6] + slot / 8 * (tr[u + 1, :6] - tr[u, :6])).astype(int)
        records.append(["".join(map(str, g)), m, t, c, u, defense.tolist()])
    truth = {"plays": sorted(records)}
    return tracks, gates, truth


if __name__ == "__main__":
    src, out, gt = map(Path, sys.argv[1:])
    trajectories, gates, answer = generate(src, out)
    gt.write_text(json.dumps(answer, indent=2) + "\n")
