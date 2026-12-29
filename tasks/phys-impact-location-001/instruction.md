Recover the scan schedule and the impact settings from `/workspace/scan.mkv`. This controlled linear replay uses a measured suspended steel plate. Each array port includes its own fixed reciprocal time delay. The video calibrates the system independently of the stereo tests.

**Scan.** The 624 tones run from 53.125 to 2000 Hz in 3.125 Hz steps, numbered 0 through 623 in ascending order. The four bands each contain 156 consecutive tones. In each of 13 scans a fixed reference port drives one tone per band simultaneously at unit peak amplitude. No tone is used twice in the scan sequence. The tone selections and their order are unknown. For each tone the response to a unit drive is normalized to unit spatial RMS of peak amplitude across the 53 × 55 array.

Each scan occupies 24 consecutive frames, one map per frame. Each map measures the RMS over one full 0.32 s period of the difference between two port signals, at each site and its offset neighbor. Offsets (dx,dy) in frame order have dy from 0 through 3 and, within each dy, dx from −3 through 3, omitting dx ≤ 0 when dy = 0. Array coordinates start at (0,0) at top left, x right and y down. Off-grid pairs are blank.

Each frame has its own unknown positive gain, constant across that map. The native 16-bit grayscale reading is the nearest integer to 8192 times the natural logarithm of one plus 40 times the gain-adjusted RMS.

**Stereo.** Each of 60 consecutive 0.65 s slots contains a centered 0.32 s periodic record. The left channel carries the replayed knock, limited to the same 624 tones. The right carries the steady response at the reference port. Each channel has a constant positive gain per record. The calibrated transfer between the reference and each array port is identical in both directions.

All pairs act simultaneously. A pair drives its first port with the knock scaled by its setting and the second with equal and opposite force. First ports occupy every combination of x = 2, 16, 30, 44 and y = 6, 20, 34, 48. Each second port is seven sites to the right.

Every record uses each setting 0 (off), 1, 2 and 3 four times. The test design is balanced. Each pair uses each setting 15 times, and for any two distinct pairs the sum of the products of their settings over the 60 records is 130.

**Answer.** Write `/workspace/answer.json` as a regular UTF-8 file without BOM, at most 65536 bytes. Return a JSON array of exactly two arrays, in this order.

1. Settings in record order, 60 rows of 16 integers in first-port reading order, x changing fastest. Each row must contain four copies of each setting.
2. Tone numbers in scan order, 13 rows of four integers in increasing band order. Each column must contain distinct tone numbers from its band.

Use only nonnegative integer literals. All 960 settings and 52 tone numbers must match exactly for reward 1, otherwise 0.
