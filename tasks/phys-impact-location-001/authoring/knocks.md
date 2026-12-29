# Greatest Hits source verification

Andrew Owens, Phillip Isola, Josh McDermott, Antonio Torralba, Edward H. Adelson and William T. Freeman, *Visually Indicated Sounds*, CVPR 2016, Greatest Hits dataset, recording `2015-03-20-01-25-43`. The [authors' project page](https://andrewowens.com/vis/) links the [full-resolution archive](https://web.eecs.umich.edu/~ahowens/vis/vis-data.zip) and identifies the dataset license as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode). Preserve the credit, source and license in NOTICE, and identify all changes in the derivative. The archive's denoised track is a processed field recording, not raw microphone output. The downstream excitation and propagation experiment is an adaptation by the task authors and is not part of the source dataset.

## Measurement and annotation

The denoised PCM waveform has one channel, 96,000 samples per second, 16 bits per sample and 3,555,552 samples. Its paired source file records event times in seconds, material, interaction and response. Selecting **every** row with third field `hit` yields the 13 events below in original order. Ten are ceramic (four rigid-motion and six static) and three are plastic (all static). The other rows are scratches or lack an explicit hit label. These are source event annotations, not measured positions, array delays, simulated instrument outputs or independent labels of any adapted physical scene. Derive downstream scene truth separately and identify its origin.

```text
2.212969 ceramic hit rigid-motion
3.940542 ceramic hit rigid-motion
4.718896 ceramic hit rigid-motion
10.853917 ceramic hit static
12.450896 ceramic hit static
13.233219 ceramic hit static
14.819094 ceramic hit static
16.206646 ceramic hit static
17.060781 ceramic hit static
17.819178 ceramic hit rigid-motion
27.061657 plastic hit static
27.806562 plastic hit static
29.438011 plastic hit static
```

## Exact range extraction

The archive snapshot returned HTTP 206 with 53,835,731,271 bytes total, ETag `"c88dc1147-59d2e7276d480"` and Last-Modified `Tue, 28 Jan 2020 07:48:18 GMT`. The final 2 MiB contain the ZIP64 central directory. All offsets below are absolute, zero-based and inclusive, including the local member header. Each member belongs to `vis-data/` under the recording ID above.

| Member suffix | Start | End | Local header bytes | Compressed bytes | Extracted bytes | CRC32 |
|---|---:|---:|---:|---:|---:|---|
| `_times.txt` | 37725898313 | 37725898738 | 96 | 330 | 1117 | 4dace7a9 |
| `_denoised.wav` | 40896697103 | 40899779813 | 99 | 3082612 | 7111148 | b09a7aba |

Read with the following commands in an empty source directory. A changed archive may require recomputing ranges from the central directory. Verify extracted hashes before use.

```bash
set -eu
url=https://web.eecs.umich.edu/~ahowens/vis/vis-data.zip
curl -fsSL --max-filesize 2097152 --range 53833634119-53835731270 "$url" -o tail
curl -fsSL --max-filesize 426 --range 37725898313-37725898738 "$url" -o labels.part
curl -fsSL --max-filesize 3082711 --range 40896697103-40899779813 "$url" -o sound.part
python3 - <<'PY'
import hashlib
import struct
import zlib
import pathlib
import zipfile

rows = [
    ("labels.part", "times.txt", 37725898313, 426, "624f2954dd44ad3c47a63b5929fb16a4afefffd8c93c35e7c8ba2d3a8462853b"),
    ("sound.part", "denoised.wav", 40896697103, 3082711, "58d1575b6523adce7c3f2aa3e13e526b6b3560945ac73be15a0f57373bf20f6f"),
]
for part, suffix, offset, size, digest in rows:
    name = "2015-03-20-01-25-43_" + suffix
    data = pathlib.Path(part).read_bytes()
    assert len(data) == size
    with zipfile.ZipFile("tail") as archive:
        info = archive.getinfo("vis-data/" + name)
        assert 53833634119 + info.header_offset == offset
        assert data[:4] == b"PK\x03\x04" and info.compress_type == zipfile.ZIP_DEFLATED
        n, m = struct.unpack_from("<HH", data, 26)
        assert data[30:30+n].decode() == info.filename
        payload = data[30+n+m:]
        assert len(payload) == info.compress_size
        content = zlib.decompress(payload, -15)
        assert len(content) == info.file_size and zlib.crc32(content) == info.CRC
    assert hashlib.sha256(content).hexdigest() == digest
    pathlib.Path(name).write_bytes(content)
PY
```
