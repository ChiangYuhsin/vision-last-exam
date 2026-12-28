Recover the acquisition records behind the 32 images `/workspace/q01.png`
through `/workspace/q32.png`.

A parallel-beam X-ray scan used views 0 through 90 nominally 2 degrees
apart. The 128 by 128 axial slices `/workspace/z00.png` through
`/workspace/z47.png` were reconstructed from even views 0 through 88 on
a common attenuation scale with zero at grey level 128.

Coordinates start at zero and increase rightward and downward. Each slice
pixel spans one detector pitch. The rotation axis at (63.5, 63.5) maps
to detector column 86. The slices correspond one-to-one to detector
rows 0 through 47 in an unknown order. Each slice has its own unknown
orientation and handedness. At view zero, the in-plane direction of
increasing detector column is an integer multiple of 12 degrees from
image right. With increasing view index this direction rotates uniformly
clockwise or counterclockwise in that slice.

`/workspace/cal05.png`, `/workspace/cal45.png` and `/workspace/cal81.png`
show views 5, 45 and 81 respectively, columns 0 through 159 and rows
0 through 47, without reflections. Each is individually scaled with
higher values indicating greater log attenuation.

From each of 24 other distinct odd views, one fixed 48-column by 26-row
window of measured transmission was retained. Each query is a digital
sum of three different retained windows. Each contribution has its own
unknown positive gain and possible left-right and top-bottom reflections
after cropping. Each window contributes to four queries, once in each
of the four orientations. After these reflections and before summation,
each contribution is read from a circular buffer with its own unknown
cyclic column shift of 0, 12, 24 or 36 pixels, identical across rows.
These shifts are independent of the reflection flags and are not scored.

Each sum has its spatial mean subtracted, then is multiplied by its
own positive quadratic gain field. Both image axes have coordinates
evenly spaced from -1 at the first pixel to +1 at the last. The gain
has constant term 1. Its two linear, two squared and one cross-term
coefficients each lie between -0.16 and 0.16. Each image then undergoes
its own positive affine rescaling and is rounded to 16-bit integers
without clipping.

The query readout then cyclically shifts each row by a multiple of
four columns. The first row stays fixed. Eight different patterns of
row shifts are each used by four queries, with unknown assignments.
Finally the same unknown column permutation applies to all query
images, leaving columns 0 and 1 in place. These readout operations
do not apply to the calibration views or slices.

Write a UTF-8 JSON object to `/workspace/answer.json` as a regular file
without links, at most 65536 bytes. Use exactly the keys `q01` through
`q32` once each. Each value is an unordered array of three records.
Each record is an array of five JSON integers `[view, x, y, h, v]`.

- `view` is odd from 1 through 89 excluding 5, 45 and 81.
- `x` and `y` are the original leftmost column (45 through 77) and top
  row (0 through 22) before reflections.
- `h` and `v` are 1 for left-right and top-bottom reflection respectively,
  and 0 for no reflection on that axis.

All bounds are inclusive. All 96 records must match exactly for reward 1.
Otherwise the reward is 0.
