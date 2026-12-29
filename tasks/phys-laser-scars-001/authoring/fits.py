from pathlib import Path
import numpy as np


def parts(p):
    b = Path(p).read_bytes()
    for i in range(0, len(b), 2880):
        if b[i : i + 8] not in (b"XTENSION", b"SIMPLE  "):
            continue
        h = {}
        for j in range(i, len(b), 80):
            k = b[j : j + 8].decode().strip()
            if k == "END":
                break
            if b[j + 8 : j + 9] == b"=":
                h[k] = b[j + 10 : j + 80].split(b"/")[0].strip(b" '").decode()
        off = (j // 2880 + 1) * 2880
        yield h, off


def show(p):
    h = list(parts(p))
    for d, i in h:
        print(
            i,
            [
                d.get(k)
                for k in [
                    "EXTNAME",
                    "BITPIX",
                    "NAXIS1",
                    "NAXIS2",
                    "NAXIS3",
                    "BSCALE",
                    "BZERO",
                ]
            ],
        )


def img(p, channel):
    for d, i in parts(p):
        if d.get("EXTNAME") == channel:
            return (
                np.fromfile(p, ">i2", 2048**2, offset=i)
                .reshape(2048, 2048)
                .astype(float)
                + 32768
            )
