# Detector records from multiplexed synchrotron measurements

D01 Physical Sciences · III. Super-Decoding · multi_image

The agent must identify which measured rays could have traversed the
specimen in the reconstructed slices. Each query contains overlapping
structures from three directions with unknown sensitivity and readout.
The task combines source separation with inverse tomography geometry.
The nearest planar registration task in v0.1, geo-petrography-xpl-001,
relates microscope views. [VLE PR #20](https://github.com/vision-last-exam/vision-last-exam/pull/20) supplies scan geometry for internal
metrology. Here acquisition geometry itself must be recovered.

## What was measured

[TomographicImaging/CIL-Data](https://github.com/TomographicImaging/CIL-Data/tree/5affe9b1c3bd20b28aee7756aa968d7c2a9eeff4)
provides 24737_fd_normalised.nxs under Apache-2.0. See NOTICE for the
license and Diamond Light Source I13-2 acknowledgement. The file SHA-256
is bcae2566da13c72e332d7654219d54f7c374a32f73973121dfe02ccdd88b4356.

The NeXus array /entry1/tomo_entry/data/data has shape (91, 135, 160).
The sibling rotation_angle records angles starting at -88.2 degrees,
within 0.001 degrees of a 2-degree grid. Row 24 becomes detector row
zero. Each scored view comes from an actual acquisition index. The
other fields come from the exact extraction and readout operations.
The scorer never uses a fitted angle, a perceived class or a model label.

## Digital processing and selection

- Reconstruct 48 axial sections from the 45 even views 0 through 88 by
  windowed ramp filtering and backprojection. Omit the opposing endpoint
  90. Each exported slice has its own orientation on a
  12-degree grid, a scan sense and a position in a random permutation.
  All slices share detector center column 86 and store signed contrast
  at 8 bits. Three disjoint odd views supply individually scaled measured
  log attenuation at all 48 detector rows.
- Screen up to 20 candidate crops per other odd view in an aligned
  reconstruction. Proposals avoid the dense mount by sampling top rows
  0 through 12. Freeze 24 high-margin crops under changes in projection
  angle and smoothing. The final audit repeats the test after the new
  reconstruction and processing. Decoding searches rows 0 through 22.
- The three-way exposures, circular readout and spatial sensitivity
  variations are digital transformations of actual transmission data.
  The scanner acquired the individual projections. No simulated
  projection supplies a query. In four shuffled passes, group the 24
  selected windows into triples and distribute the four reflections
  of each window across its four uses. Apply independent circular
  shifts in steps of 12 columns. Divide a uniform draw in [0.62, 1.38]
  by the source SD to set each contribution's gain. Subtract the mean
  of each sum and multiply by a separate bivariate quadratic field.
  Its minimum possible value is 0.2 by the coefficient bounds.
  Affine rescaling targets mean 32768 and SD 3200 before 16-bit rounding.
  No query clips. All PNGs use compression level zero.
- After quantization apply one of eight row timing patterns per query.
  Each pattern fixes the first row, shifts the others cyclically in
  four-column steps and occurs four times. Permute all columns except
  the first two in the same way for all 32 queries. These operations
  model a scrambled readout digitally. They preserve every pixel value.

## Constructive solution

1. A line integral of attenuation predicts negative log transmission.
   For each slice evaluate 30 starting directions and both rotation
   senses against each row of all three calibration images. Maximize
   the joint row correlation under one-to-one assignment. Then deposit
   each pixel linearly onto its two neighboring detector bins to predict
   every odd view. Negating transmission is a local approximation to
   log attenuation. The match margins below test its adequacy.
2. Treat each column as a vector across all rows and queries. Minimize
   the sum of L1 distances around a cycle starting with columns 0 and 1
   using nearest neighbors and two-edge exchanges. For every adjacent
   row pair, compute squared errors at all 12 relative delays and divide
   by their mean. Ward clustering on these error profiles yields eight
   groups of four. Pool errors within groups and accumulate the best
   relative delays from the fixed first row to undo the timing offsets.
3. For a proposed gain field, the known zero mean before multiplication
   fixes the affine pedestal. It equals the mean of the observed pixels
   weighted by inverse gain. Subtract it, divide by the field and normalize.
   Fold the four 12-column blocks by addition and by alternating signs.
   Split each result into even and odd parts under both reflections.
   In these eight channels all permitted readouts act by signs. Each
   32 by 78 matrix has rank at most 24 before quantization. Fit all
   160 gain coefficients by minimizing total squared singular values
   beyond rank 24, starting at uniform sensitivity.
4. Each source has exactly four nonzero mixing coefficients. For each
   of 35,960 supports restrict each rank-24 column-space projector to
   those four rows and columns. A unit vector supported there in the
   column space has eigenvalue one. Rank by summed deficits from one,
   take 24 supports, and check the incidence counts. Leading eigenvectors
   provide relative gains and the two relative reflection bits.
5. A horizontal reflection reverses the direction of a circular shift.
   Stack the first complex block harmonic with that of the reflected
   image and use vertical sums. The resulting 64-row matrix has rank
   at most 48. Fix each source's first occurrence as its reference
   and score the 64 relative shift triples against the left nullspace.
   Expand all 16 readout permutations per query and solve the resulting
   512 by 384 mixing system for the original patches up to a common
   readout per source.
6. Compare each source under 4 shifts and 4 reflections with predictions
   at 42 views × 33 columns × 23 rows. Use correlation after subtracting
   per-column means. Maximize over the unscored shifts, then choose the
   best of 127,512 discrete records. Compose the relative and absolute
   reflection flags. The scorer compares the 32 unordered triples exactly.

## Evidence on the exported pixels

The solver recovers all 48 row assignments, starting directions and
scan senses. The readout inversion restores all 32 pre-remapping
arrays pixel for pixel. The minimum ratio of runner-up to winning pooled
delay cost across 200 transitions is 1.3522. The smallest ratio of singular values 24 and 25 exceeds
432. The largest selected support deficit is 1.11e-7 or less and the
next exceeds 0.065. The largest winning shift residual is below 5.6e-8
and the smallest runner-up exceeds 0.062. The mixing condition number
is 11.43 with relative reconstruction residual 0.0000544. All 24 sources
have a unique winning discrete record. The lowest correlation is 0.82067.

| Reconstruction check | Exact records | Minimum winning margin |
| --- | ---: | ---: |
| Linear pixel deposition | 96/96 | 0.003580 |
| No smoothing | 96/96 | 0.003449 |
| Phase decreased by 0.2 degrees | 96/96 | 0.003307 |
| Phase increased by 0.2 degrees | 96/96 | 0.003878 |
| Bilinear ray integration at half-pixel steps | 96/96 | 0.003795 |
| Queries requantized to 14 bits | 96/96 | 0.003586 |
| Uniform half-LSB perturbations, three seeds | 288/288 | >0.00357 |

These checks establish recoverability for this particular scan. They
do not prove global uniqueness of continuous nuisance parameters or
generalization to other specimens.

## Two adjacent-column decisions

One independent submission recovered every view, detector row and
reflection flag. Two one-column origin errors affected eight records.
The [column audit](column_audit.md) recomputes scores by direct pixel
products, inspects both adjacent candidates, maps the signed contributions
and tests 18 perturbations. The [independent replay](blind/independent/README.md)
isolates the effect of a different correlation metric on those two choices.

## Reproduction

Use the Dockerfile versions and h5py 3.14.0 for rebuilding. From the task
directory, supply the path to the pinned NeXus file as SOURCE.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
python3 authoring/build.py "$SOURCE" "$out"
diff -qr environment/assets "$out/environment/assets"
cmp tests/gt.json "$out/tests/gt.json"
python3 authoring/audit.py
python3 authoring/column_audit.py
python3 authoring/plot_columns.py
python3 authoring/blind/independent/diagnose.py
python3 authoring/replay.py
python3 authoring/attack.py .
python3 authoring/greedy.py
python3 authoring/regression.py
export VLE_WORKSPACE_DIR="$out/environment/assets" VLE_LOG_DIR="$out/log"
bash solution/solve.sh
bash tests/test.sh
cat "$out/log/reward.txt"
```

See [evaluation.md](evaluation.md) for blind evaluations and controls.
