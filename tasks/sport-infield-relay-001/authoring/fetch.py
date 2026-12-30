"""Fetch only the eight pinned authoring inputs. No network is needed for evaluation."""

from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen
from base64 import b64decode
import json

manifest = Path(__file__).with_name("sources.sha256")
out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
blobs = {
    "2024ANA.EVA": "e3238253031c4a719538faa4a8813733a7cfef3d",
    "2024ARI.EVN": "e017f8b88116683470bd1d419cae60d6bb38910d",
    "2024ATL.EVN": "290e17062ffc9fc06ef1a1c06f343554fe5edf8e",
    "2024BAL.EVA": "3221bfbb84c87cc1f829496fbf7dbffaab9eb541",
    "2024LAN.EVN": "98f0e745e2d7aeb795b951fb93e07dd1c7e7b5f7",
    "2024NYA.EVA": "befb8de0c519dd37cc061acc10a12f8dca6a3fc6",
    "2024SFN.EVN": "642faddeaccfd461e219716682048253e239e284",
    "psf.tif": "24b92a8cbdaa500fc9755bd39f1f1af04fe4ebfb",
}
for entry in manifest.read_text().splitlines():
    expected, name = entry.split()
    repo = (
        "matthewachan/DiffuserCam/60b40234c2ef26b669b33dc1faa518aeb33848fe/img"
        if name == "psf.tif"
        else "chadwickbureau/retrosheet/2879a55fc63df2700979ea7d62eb5938bfe180d0/seasons/2024"
    )
    path = out / name
    if path.exists():
        data = path.read_bytes()
    else:
        # The public Git blob API is an independent transport for the
        # same revision when the raw content host is unavailable.
        slug = "/".join(repo.split("/")[:2])
        try:
            with urlopen(
                f"https://raw.githubusercontent.com/{repo}/{name}", timeout=20
            ) as response:
                data = response.read()
        except OSError:
            with urlopen(
                f"https://api.github.com/repos/{slug}/git/blobs/{blobs[name]}", timeout=90
            ) as response:
                data = b64decode(json.load(response)["content"])
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"source digest mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    print(name, "OK")
