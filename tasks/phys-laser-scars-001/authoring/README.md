# What the cameras and microphone measured

See [results.md](results.md) for the revised blind trials, controls and container checks.

The question localizes ten laser-induced breakdown spectroscopy (LIBS)
exposures on real rocks. The imagery is a contact sequence of paired remote
microscopy surveys bracketing each raster. Different blocks from one raster
use different parts of those same two surveys. The audio consists of triggered
measurements for each selected exposure. Playback time in the AVI has no
physical relation to the WAV clock. Each block's identity links them.

## Independent labels

The [Mars 2020 SuperCam archive](https://pds-geosciences.wustl.edu/missions/mars2020/supercam.htm)
supplies all images, aiming marks and waveforms. See the
[PDS Geosciences FAQ](https://pds-geosciences.wustl.edu/faq.html) for public
domain status and NOTICE for credit. All fields show rock. No human
subjects, voices, instrument annotations or original identifiers appear
in the inputs.

| Sol | Sequence | LIBS points used |
| --- | --- | --- |
| 87 | SCAM01087 | 1 |
| 162 | SCAM02162 | 1, 2, 5, 9 |
| 168 | SCAM02168 | 1, 9 |
| 188 | SCAM01188 | 3, 7, 9 |

The [observation log](https://pds-geosciences.wustl.edu/m2020/urn-nasa-pds-mars2020_supercam/data_observation_log/)
is updated over time. observations.csv preserves nine columns of the RMI,
LIBS and MIC rows from the first through last image clock of each scan.
The SHA-256 of m2020_scam_masterlist.csv at extraction was
`c112abe20a04a81938b7f9d075afe955bf46ac4f5521c04063f4b5849d5084b2`.
Use the exact calibrated file revisions in source.json. The rolling index
can refer to different processing revisions with the same acquisition clocks.

The first and last image pointings agree with the corresponding LIBS
pointings. The annotated after mosaics (AFT) provide the numbered red
aiming crosses. pointing.py records manual readings of these crosses
and geometry.py places the last one at the FITS special sample and line, zero-based
(1059, 1054). Sol 87 requires a (0, -22) translation. The other mosaics
need no translation. Masking the colored overlays and correlating the
remaining 117 by 117 green templates against the final images recovered
that translation at 37/37 marks with minimum correlation 0.978 rounded.

All ten after fields have centers within one pixel per axis of the
projected marks. The marks identify targeted neighborhoods. An actual
scar can be asymmetric or offset from a mark. The controls have at least
56 pixels of clearance from this scan's projected shots, measured from
the crop boundary in each survey. Independent masked correlation on the original surveys found
at most five pixels per axis of target displacement. No two fields share
source pixels in a given image. These checks concern the selected scan,
without assuming that no earlier rover activity ever occurred there.

Each microphone product matches one LIBS point by sol, sequence, point
number, clock and both mast angles. The FITS tables have 29 recorded
waveforms of 6000 samples, despite 30 active shots in telemetry. Keep
all 29 in column order. sound.py checks recording gain, sampling,
table shapes, error flags and the full saturation mask. The common
scale factor of 2^30 represents every calibrated pressure value exactly
in signed 32-bit PCM. geometry.py independently checks all 1,740,000
samples against the SOUND tables. Ordering uses recorded absolute
peaks in the specified interval. The narrowest gap is 0.001220703125 Pa.
Full-record maxima yield the same peaks and quantizing to 16 bits
preserves the order. This ranks published measurements without claiming
an ordering of intrinsic material properties.

## Construction and controls

source.json lists every product and hash. Each slot stores before x/y,
after x/y and a random seed. Slot zero is the instrument target. The
first and last arrays are independent permutations of slot indices.
The builder labels the target by its position in those arrays and sorts
on the source pressure values. No detector output enters that calculation.

We kept the calibrated BLUE plane before exposure and the RED
plane afterward. We broke equal-code ties with
seeded sub-quantum jitter and mapped ranks to 256 levels. Every frame
has exactly 25 pixels of each level. Quarter turns are independent.
The uncompressed AVI uses three identical channels, fixed-size frames
and a neutral padding chunk in place of encoder metadata. The WAV has
only format and data chunks. All records have equal lengths. Pressure
differences are the measured signal, so per-burst normalization would
destroy the requested physical quantity.

### Sampling revision

The original submission excluded controls with competing detector
responses. The ten previously curated positive sites are retained,
including their original crop locations and physical observations.
Those sites were chosen during exploratory work on visible darkening.
This is a conditional study of those ten exposures, not a random
sample of all Martian targets. `survey.json` contains only the pinned
products and positive cohort. It contains no control locations.

We rebuilt all 110 controls and redrew both permutations before
developing the revised solver. `controls.py` checks product hashes,
then only uses geometry and the separate green band for selection.
It never evaluates the blue/red change or reads a detector score.

1. For each sol, shuffle a 15 by 15 grid of pitch 96 about (1024,1024)
   once with NumPy seed [455, sol]. Keep centers within radius 760 in
   both nominal surveys. Translate by the endpoint pointing difference.
2. Require 50 pixels between each control square and the nearest
   projected shot. Match the green rim (radii 25 through 38 pixels)
   over translations of up to 20 pixels per axis. Require positive
   samples and an interior normalized correlation peak of at least 0.75
   to establish correspondence. Add independent integer jitter up to
   five pixels per axis to the registered before center.
3. Enforce clearance in both images and disallow overlap with any
   retained field. Take the first eleven admissible controls per exposure
   in sequence. Shuffle each half independently with the same generator.
   No audio samples enter this process.

The four streams stop at 11, 44, 22 and 33 controls. Of the positions
visited, 117 failed the field bound, 25 failed scan clearance, 50 failed
registration and one overlapped. See `controls.json`. Green rim quality
can correlate with ease of matching. It does not test which site wins.
The old solver recovered 118/120 matches and 8/10 sites on this draw.
We kept both misses (blocks 3 and 4) and changed the readout.

## Constructive solution

The optical model treats the observed change as a local loss of light
superimposed on camera motion, focus and illumination changes. Independent
contrast transforms discard absolute radiometry. A normal-score transform
puts ranks on a common scale. The solver searches rotations and translations
by band-pass correlation outside the central disk. Full-resolution
Fourier correlation and maximum-weight assignment make correspondence
one-to-one. A separate coarse grid supplies orientation and shift for
the photometric fit.

On each candidate's outer annulus the solver fits an offset, gain,
a blur difference, spatial derivatives for subpixel motion, and a
linear illumination gradient. Iterating the registration predicts the
after image in the absence of a localized change. At the center, a
compact loss should be positive both at a small scale relative to its
surround and in a broader smoothed residual. The weaker response limits
the score. A soft position weight localizes the loss. The
score accounts for annular residual power and penalizes variation of
the local change around a weighted center. This discounts strong
residuals at heterogeneous mineral edges. The script selects one peak
per block and sorts the pairs by the WAV.

We explored filter scales, normalization and local scatter penalties
on these frozen data. These empirical choices demonstrate instance
recoverability. They do not determine any label or grading tolerance.
`audit.json` records 120/120 texture matches and 10/10 correct sites.
The weakest winning response was 1.079 times the runner-up (block 4).
Scaling the residual filters by 0.9 or 1.1 and separately adding seeded
integer jitter of up to one or three levels retained all matches and
sites. At 0.8 and 1.2 the site counts fall to 9/10 and 8/10, respectively.
All 120 correspondences survive each test. Ten independent quarter-turn
reshuffles yielded 100/100 sites and 1200/1200 correspondences. These
are repeated views of the same inputs, not independent exposures.

## Same-band sanity check

A dark mineral may have a different spectral response even without a
laser exposure. For a separate check, same_band.py first fixes each
prediction and its location from the two public files. It then maps
the peaks back to the original images, opens the withheld green planes
and registers them by minimum median absolute log intensity residual
on the rim. It removes the median log ratio on that rim and measures
the local log ratio at the previously fixed location with a three-pixel
Gaussian. Relative green-channel losses in block order, in percent,
were 29.16, 23.77, 24.89, 19.19, 4.65, 44.66, 5.43, 27.00, 25.30
and 39.64. Blocks 5 and 7 are weak. The fitted peak in block 3 is
offset by (3, -13) from the aim center in original image coordinates.

These losses are supporting observations, sensitive to local shadows
and registration. The green planes were used in development. They are
absent from the public input. The reference labels follow the official
pointings even when the largest loss falls away from the center.

## Reproduce from the task directory

Use Python 3.11 with the versions in environment/Dockerfile. For a
source rebuild place all 22 original files in one directory. Under
the [bundle](https://pds-geosciences.wustl.edu/m2020/urn-nasa-pds-mars2020_supercam/)
use data_radcal_rmi for the two FITS images per sol, data_special_rmi
for the annotated PNGs and data_calibrated_audio for CA0 FITS. Each
collection uses sol_NNNNN with a five-digit sol number. Only the first
nine commands below need the archive files or the rebuild directory.

```sh
python authoring/controls.py /data/flat rebuilt-source.json > counts.json
cmp rebuilt-source.json authoring/source.json
cmp counts.json authoring/controls.json
python authoring/geometry.py /data/flat
python authoring/same_band.py /data/flat
python authoring/build.py /data/flat rebuilt
cmp rebuilt/fields.avi environment/assets/fields.avi
cmp rebuilt/pressure.wav environment/assets/pressure.wav
cmp rebuilt/gt.json tests/gt.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python authoring/audit.py
python authoring/shortcuts.py
python authoring/audio_only.py
python authoring/rotations.py
python authoring/regression.py
python authoring/replay.py
```

For an isolated solve copy only the two assets to an empty writable
directory and run `python solution/decode.py DIR`. The Docker build
context contains only the Dockerfile and those two assets.
