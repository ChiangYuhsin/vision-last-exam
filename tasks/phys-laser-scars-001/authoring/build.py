from pathlib import Path
import json
import numpy as np
from fits import img
from sound import read_audio, split


def crop(x, uv, gen):
    u, v = uv
    z = x[v - 40 : v + 40, u - 40 : u + 40]
    assert z.shape == (80, 80) and z.min() > 0
    q = (z.ravel() + gen.uniform(-0.49, 0.49, z.size)).argsort().argsort()
    return (q * 256 // z.size).reshape(z.shape).astype("u1")


def bank(src, panels):
    x, y = [img(src / f, band) for f, band in zip(panels, ("BLUE", "RED"))]
    return x, y


def tile(row, xy):
    u, v, i, j, seed = row
    gen = np.random.default_rng(seed)
    im = [crop(xy[0], (u, v), gen), crop(xy[1], (i, j), gen)]
    return np.stack([np.rot90(a, k) for a, k in zip(im, gen.integers(4, size=2))])


def build(src, out):
    import av
    import hashlib
    from scipy.io import wavfile

    recipe = json.loads(Path(__file__).with_name("source.json").read_text())
    for name, digest in recipe["sha256"].items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    out.mkdir(exist_ok=True, parents=True)
    panels = {s: bank(src, j["images"]) for s, j in recipe["products"].items()}
    images = []
    recordings = []
    targets = []
    for i, case in enumerate(recipe["cases"]):
        p = panels[str(case["s"])]
        annotated = np.stack([tile(v, p) for v in case["slots"]])
        images.extend(annotated[case["first"], 0])
        images.extend(annotated[case["last"], 1])
        raw = read_audio(src / case["audio"])
        recordings.append(raw)
        targets.append(
            (
                split(raw)["peak"],
                [
                    24 * i + 1 + case["first"].index(0),
                    24 * i + 13 + case["last"].index(0),
                ],
            )
        )
    assert len(set(p for p, k in targets)) == 10
    (out / "gt.json").write_text(
        json.dumps(dict(pairs=[v for _, v in sorted(targets, reverse=True)]), indent=2)
        + "\n"
    )
    x = np.stack(recordings).ravel()
    pcm = np.rint(x * 1073741824)
    assert np.max(abs(pcm)) < 1073741824 and np.array_equal(x, pcm / 1073741824)
    wavfile.write(out / "pressure.wav", 100000, pcm.astype("<i4"))
    movie = out / "fields.avi"
    with av.open(str(movie), "w", format="avi") as f:
        stream = f.add_stream("rawvideo", rate=24)
        stream.width, stream.height, stream.pix_fmt = 80, 80, "bgr24"
        for frame in images:
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(
                    np.repeat(frame[:, :, None], 3, axis=2), format="bgr24"
                )
            ):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)
    raw = bytearray(movie.read_bytes())
    i = raw.index(b"INFOISFT") - 8
    n = int.from_bytes(raw[i + 4 : i + 8], "little")
    assert raw[i : i + 4] == b"LIST" and n < 128
    raw[i : i + 4] = b"JUNK"
    raw[i + 8 : i + 8 + n] = bytes(n)
    movie.write_bytes(raw)


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
