"""Recompute the column audit from shipped pixels. Labels only enter compare()."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "environment/assets"
sys.path.insert(0, str(ROOT / "solution"))
import decode  # noqa: E402

VIEWS = tuple(i for i in range(1, 90, 2) if i not in (5, 45, 81))


def ray_table(volume, order, phase, sense):
    u = np.arange(45, 125)[:, None] - 86
    t = np.arange(-63.75, 64, 0.5)

    def ray(angle, layer):
        a = np.deg2rad(angle)
        x = 63.5 + u * np.cos(a) - t * np.sin(a)
        y = 63.5 + u * np.sin(a) + t * np.cos(a)
        return map_coordinates(layer, [y, x], order=1).mean(1)

    return np.array(
        [
            [ray(p + s * 2 * i, volume[j]) for j, p, s in zip(order, phase, sense)]
            for i in range(1, 90, 2)
        ]
    )


def normalized(a):
    centered = a - a.mean(-2, keepdims=True)
    return centered / np.linalg.norm(centered, axis=(-2, -1), keepdims=True)


def poses(signals, blur):
    # Axes are source, horizontal reflection, vertical reflection, shift, row, column.
    a = np.stack([-np.roll(signals, 12 * i, axis=2) for i in range(4)], axis=1)
    a = gaussian_filter(a, (0, 0, 0, blur))
    a = np.stack([a, a[:, :, ::-1]], axis=1)
    return np.stack([a, a[..., ::-1]], axis=1)


def scan(views, signals, blur=0.8, rows=slice(None), cols=slice(None)):
    """Direct pixel products, independent of the FFT matching implementation."""
    a = normalized(poses(signals, blur)[..., rows, cols])
    q = a.reshape(-1, np.prod(a.shape[-2:], dtype=int)).T.copy()
    shape = (len(VIEWS), 23, 33, len(signals), 2, 2, 4)
    out = np.empty(shape)
    for i, view in enumerate(VIEWS):
        windows = np.lib.stride_tricks.sliding_window_view(views[view // 2], (26, 48))
        ref = normalized(windows[..., rows, cols]).reshape(23 * 33, -1)
        out[i] = (ref @ q).reshape(shape[1:])
    return out.transpose(3, 0, 1, 2, 4, 5, 6), a


def record(index):
    i, y, x, h, v = map(int, index)
    return [VIEWS[i], x + 45, y, h, v]


def describe(table, anchor, full=False):
    # Each discrete record is represented by its best of four circular shifts.
    best = table.max(-1)
    i, y, x, h, v = anchor
    ref = float(best[anchor])
    ii, yy, xx, hh, vv = np.ogrid[0:42, 0:23, 0:33, 0:2, 0:2]

    def pick(mask):
        values = np.where(mask, best, -np.inf)
        at = np.unravel_index(values.argmax(), values.shape)
        return {
            "record": record(at),
            "shift_px": int(12 * table[at].argmax()),
            "r": float(best[at]),
            "gap": ref - float(best[at]),
        }

    same = (ii == i) & (yy == y)
    rival = best.copy()
    rival[anchor] = -np.inf
    data = {
        "reference_r": ref,
        "strongest_alternative": pick(rival != -np.inf),
        "other_x": pick(xx != x),
        "plus_one": pick(same & (xx == x + 1)) if x < 32 else None,
        "minus_one": pick(same & (xx == x - 1)) if x > 0 else None,
    }
    if full:
        data.update(
            other_view=pick(ii != i),
            other_y=pick(yy != y),
            other_reflection=pick((hh != h) | (vv != v)),
            other_pose_same_origin=pick(same & (xx == x) & ((hh != h) | (vv != v))),
            nonadjacent_x=pick(same & (abs(xx - x) > 1)),
            x_limits=[pick(same & (xx == edge)) for edge in (0, 32)],
            x_profile=table[i, y].max((1, 2, 3)).tolist(),
            pose_grid={
                str(45 + u): table[i, y, u].tolist()
                for u in range(max(0, x - 1), min(33, x + 2))
            },
        )
    return data


def pixel_evidence(views, q, scores, anchor):
    i, y, x, _, _ = anchor

    def products(col):
        a = scores[i, y, col]
        at = np.unravel_index(a.argmax(), a.shape)
        p = normalized(views[VIEWS[i] // 2, y : y + 26, col : col + 48]) * q[at]
        assert abs(float(p.sum()) - float(a.max())) < 1e-11
        return p

    out = {}
    for col in (x - 1, x + 1):
        if not 0 <= col <= 32:
            continue
        d = products(x) - products(col)
        out[str(45 + col)] = {
            "gap": float(d.sum()),
            "outermost_two_columns_total": float(d[:, [0, -1]].sum()),
            "remaining_46_columns_total": float(d[:, 1:-1].sum()),
            "positive_pixels": int((d > 0).sum()),
            "negative_pixels": int((d < 0).sum()),
            "by_row": d.sum(1).tolist(),
            "by_column": d.sum(0).tolist(),
            "pixel_gaps": d.tolist(),
        }
    return out


def support_keys(routes):
    return [
        tuple(
            f"q{k:02}"
            for k, group in enumerate(routes, 1)
            if j in {t[0] for t in group}
        )
        for j in range(24)
    ]


def fit():
    """All sources and all perturbations are fitted before opening either answer."""
    volume = np.stack([decode.load(ASSETS / f"z{i:02}.png") - 128 for i in range(48)])
    flat = volume.reshape(48, -1)
    order, phase, sense = decode.calibrate(flat, ASSETS)
    views = decode.project(flat, order, phase, sense)
    images = np.stack([decode.load(ASSETS / f"q{i:02}.png") for i in range(1, 33)])
    signals, routes = decode.separate(images)
    keys = support_keys(routes)
    assert len(set(keys)) == 24 and all(len(k) == 4 for k in keys)
    baseline, q = scan(views, signals)
    anchors = {}
    reports = {}
    peaks = []
    for k, key in enumerate(keys):
        scores = baseline[k]
        anchor = np.unravel_index(scores.max(-1).argmax(), scores.shape[:-1])
        anchors[key] = anchor
        peaks.append((record(anchor),))
        reports[key] = {
            "first_occurrence": record(anchor),
            "reference_shift_px": int(scores[anchor].argmax() * 12),
            "base": describe(scores, anchor, full=True),
            "neighbor_pixel_evidence": pixel_evidence(views, q[k], scores, anchor),
            "stress": {},
        }
    answer = decode.assemble(routes, peaks)
    del baseline, scores

    def stress(name, library=views, packets=None, **kwargs):
        if packets is None:
            parts, groups = signals, routes
        else:
            parts, groups = decode.separate(packets)
        labels = support_keys(groups)
        assert sorted(labels) == sorted(keys)
        assert [sorted((labels[j], h, v) for j, h, v in group) for group in groups] == [
            sorted((keys[j], h, v) for j, h, v in group) for group in routes
        ]
        # Components are sorted by numerical residual, so index by support, not rank.
        scores, _ = scan(library, parts, **kwargs)
        for j, key in enumerate(labels):
            reports[key]["stress"][name] = describe(scores[j], anchors[key])
        print(name, flush=True)

    stress("no_smoothing", blur=0)
    for delta in (-0.2, 0.2):
        stress(f"phase_{delta:+.1f}", decode.project(flat, order, phase + delta, sense))
    stress("ray", ray_table(volume, order, phase, sense))
    stress("14bit", packets=np.rint(images / 4) * 4)
    for seed in range(3):
        noise = np.random.default_rng(seed).uniform(-0.5, 0.5, images.shape)
        stress(f"half_lsb_{seed}", packets=images + noise)
    stress("drop_outer_1", cols=slice(1, -1))
    stress("drop_outer_4", cols=slice(4, -4))
    for fold in np.array_split(np.arange(26), 6):
        first, end = fold[0], fold[-1] + 1
        mask = np.ones(26, dtype=bool)
        mask[first:end] = False
        stress(f"omit_rows_{first}_{end - 1}", rows=mask)
    stress("top_half_only", rows=slice(0, 13))
    stress("bottom_half_only", rows=slice(13, 26))
    return answer, reports


def compare(answer, reports):
    gt = json.loads((ROOT / "tests/gt.json").read_text())
    blind = json.loads((HERE / "blind/independent/answer.json").read_text())
    assert answer == {k: sorted(g) for k, g in gt.items()}
    assert answer.keys() == blind.keys()
    mismatches = {}
    for k, records in answer.items():
        proposed = {r[0]: r for r in blind[k]}
        assert len(proposed) == len(records) == 3
        for r in records:
            pred = proposed[r[0]]
            if pred == r:
                continue
            assert pred[2:] == r[2:]
            mismatches.setdefault(r[0], {})[k] = pred
    result = {}
    for view, errors in sorted(mismatches.items()):
        assert len(errors) == 4 and len({r[1] for r in errors.values()}) == 1
        entry = reports[tuple(sorted(errors))]
        assert entry["first_occurrence"][0] == view
        assert all(r[1] == entry["first_occurrence"][1] + 1 for r in errors.values())
        entry["blind_records"] = errors
        result[str(view)] = entry
    return result


if __name__ == "__main__":
    result = compare(*fit())
    text = json.dumps(result, allow_nan=False, indent=2)
    (HERE / "column_audit.json").write_text(text + "\n")
