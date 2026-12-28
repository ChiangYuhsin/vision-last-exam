# Two one-column discrepancies

The [independent answer](blind/independent/answer.json) matched 88 of 96 records.
Two source crops each recur four times, so two origin decisions explain
all eight errors. The four uses share the same pixels and give no independent
replication. The scored origin is the exact integer address used to crop
a measured transmission array. No subpixel scanner accuracy is claimed.

| View | True (x, y) | Submitted x | Queries in order of (h,v) = 00, 11, 01, 10 |
| --- | --- | --- | --- |
| 83 | (58, 11) | 59 | q03, q10, q18, q24 |
| 87 | (70, 10) | 71 | q07, q15, q25, q31 |

![Local crop scores and signed pixel contributions](column_audit.svg)

The plot compares each true origin with the independent submission one
column to the right. Teal favors the true coordinate and orange favors
the submitted one. Colors saturate at ±0.0005 per pixel. The sums use
unclipped values. Rebuild with `python3 authoring/plot_columns.py`.
For a controlled change to the independent agent’s correlation score,
see the [post hoc comparison](blind/independent/README.md).

## Search and pixel evidence

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 authoring/column_audit.py`
from the task root with the image dependencies. The script fits all 24
sources from the 83 PNGs before opening either answer. It uses the reference
calibration and separation, then directly sums pixel products instead of
using the FFT matcher. For each candidate, subtract column means and
normalize each window to unit Euclidean norm. The dot product is r.
Each search covers 42 views × 23 rows × 33 columns × 4 reflections × 4
circular shifts. The tables show the first occurrence of each source.
A gap is the reference r minus the competing r, after optimizing the shift.

| View | x−1, r (gap) | x, r | x+1 as submitted, r (gap) |
| --- | --- | --- | --- |
| 83 | 57, 0.925343 (0.006617) | 58, 0.931959 | 59, 0.922746 (0.009214) |
| 87 | 69, 0.909750 (0.008243) | 70, 0.917993 | 71, 0.907451 (0.010542) |

Both neighbors keep the same view and row. All three positions independently
select 00 and right shifts of 12 pixels for 83 and 24 for 87 when aligning
the recovered patch. In both cases x−1 is also the strongest different x
across **all** views, rows and poses. The closest overall rival for 87
changes the view while keeping x fixed.

| Competitor | View 83 rival (view, x, y), gap | View 87 rival (view, x, y), gap |
| --- | --- | --- |
| Different view | (85, 59, 11), 0.008922 | (89, 70, 10), 0.008199 |
| Different row | (83, 59, 10), 0.014700 | (89, 71, 9), 0.024382 |
| Different reflection | (1, 63, 9) 10, 0.024853 | (1, 54, 10) 10, 0.026389 |
| Nonadjacent x, same view and row | (83, 56, 11), 0.027055 | (87, 68, 10), 0.033088 |
| x bounds 45 and 77, same view and row | 0.295235 and 0.433846 | 0.435718 and 0.259128 |

Against x+1 the two outermost columns together contribute −0.001258
and +0.001315 to the respective gaps. The inner 46 contribute +0.010471
and +0.009227. Only 651 and 634 of 1,248 pixel differences are positive.
[Full results](column_audit.json) include both neighbors' 26 × 48 signed
product differences, row and column sums, the x profile from 45 to 77,
and the local pose grid indexed by h, v and right shift in 12-pixel steps.

## Sensitivity

Minimum gaps to **any** other discrete record after repeating the search
are shown below. Requantization and noise trigger fresh readout recovery
and separation. Masks apply only during matching, after horizontal smoothing
and before normalization. Row blocks are contiguous in candidate coordinates.

| Change | View 83 | View 87 |
| --- | ---: | ---: |
| Queries rounded to 14 bits or perturbed by uniform ±0.5 LSB, seeds 0–2 | 0.006612 | 0.008194 |
| Bilinear ray integration with half-pixel spacing | 0.006797 | 0.007985 |
| Starting angles perturbed by ±0.2° | 0.006357 | 0.005711 |
| No smoothing | 0.006568 | 0.007282 |
| Drop one or four columns at each edge | 0.005963 | 0.007349 |
| Omit each of six disjoint blocks of four or five rows | 0.005484 | 0.001991 |
| Use only the upper or only the lower 13 rows | 0.004864 | 0.000382 |

Both records survived all 18 checks. With only the upper half, view 87
barely beat (41, 50, 10) by 0.000382. The runner-up changes across masks.
Those reduced observations provide weak evidence for a unique view.
These margins describe one scan and one matching criterion. They carry
no probabilistic confidence guarantee.
