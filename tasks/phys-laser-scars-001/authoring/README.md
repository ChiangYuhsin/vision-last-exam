# What the cameras and microphone measured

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
aiming crosses. geometry.py records manual readings of these crosses
and places the last one at the FITS special sample and line, zero-based
(1059, 1054). Sol 87 requires a (0, -22) translation. The other mosaics
need no translation. Masking the colored overlays and correlating the
remaining 117 by 117 green templates against the final images recovered
that translation at 37/37 marks with minimum correlation 0.978 rounded.

All ten after fields have centers within one pixel per axis of the
projected marks. The marks identify targeted neighborhoods. An actual
scar can be asymmetric or offset from a mark. The controls have at least
65 pixels of clearance from this scan's projected shots, measured from
the crop boundary in the after survey. The nominal before clearance is
70 pixels. Independent masked correlation on the original surveys found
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

Around each projected after center we matched high-pass texture to the
earlier survey and jittered the earlier crop by up to five pixels per
axis. We kept the calibrated BLUE plane before exposure and the RED
plane afterward. We broke equal-code ties with
seeded sub-quantum jitter and mapped ranks to 256 levels. Every frame
has exactly 25 pixels of each level. Quarter turns are independent.
The uncompressed AVI uses three identical channels, fixed-size frames
and a neutral padding chunk in place of encoder metadata. The WAV has
only format and data chunks. All records have equal lengths. Pressure
differences are the measured signal, so per-burst normalization would
destroy the requested physical quantity.

We selected sites with visible compact darkening and mined challenging
controls from the same survey pair. Candidate centers came from a
jittered 52-pixel grid away from all current shot locations. We favored
natural changes that beat the target on simple difference, contrast or
correlation tests, while checking that the modeled response still
separates them. The initial pilot used 15 sites with 24 candidates.
The disjoint version retained ten sites with twelve candidates. In a
subsequent revision we replaced ten controls and reshuffled both halves
after a registration-only attack and a displacement audit. In the final
version the before and after images come from different spectral channels
of the same real products. We chose controls again under that condition.
We searched for competing texture matches, dark mineral cores, contrast
changes and strong residuals across scales. We also excluded controls
too close to the modeled target response under scale perturbations.
The frozen
coordinates make the selection reproducible. Selection used the
reference detector, so its success here provides a constructive
solution for this instance and cannot establish generalization.

## Constructive solution

The optical model treats the observed change as a local loss of light
superimposed on camera motion, focus and illumination changes. Independent
contrast transforms discard absolute radiometry. A normal-score transform
puts ranks on a common scale. The solver searches rotations and translations
by band-pass correlation outside the central disk. A maximum-weight
assignment makes the correspondence one-to-one.

On each candidate's outer annulus the solver fits an offset, gain,
a blur difference, spatial derivatives for subpixel motion, and a
linear illumination gradient. Iterating the registration predicts the
after image in the absence of a localized change. At the center, a
compact loss should be positive both at a small scale relative to its
surround and in a broader smoothed residual. The weaker response limits
the score. A soft position weight favors near-center changes and
annular residual power with a noise floor normalizes the response.
The script selects one peak per block and sorts the pairs by the WAV.
These are empirical imaging assumptions. No grading tolerance depends
on the filter settings.

audit.json records 120/120 texture matches and 10/10 correct sites.
The weakest winning response was 1.303 times the runner-up. Scaling
the residual filters by 0.8, 0.9, 1.1 and 1.2 and separately adding
seeded integer jitter of up to one or three levels preserved all
matches and sites. The weakest ratio across those trials was 1.156.
This demonstrates recoverability under tested perturbations. It gives
no guarantee for arbitrary cameras or rock surfaces.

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
six commands below need the archive files or the rebuild directory.

```sh
python authoring/geometry.py /data/flat
python authoring/same_band.py /data/flat
python authoring/build.py /data/flat rebuilt
cmp rebuilt/fields.avi environment/assets/fields.avi
cmp rebuilt/pressure.wav environment/assets/pressure.wav
cmp rebuilt/gt.json tests/gt.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python authoring/audit.py
python authoring/shortcuts.py
python authoring/rotations.py
python authoring/regression.py
python authoring/replay.py
```

For an isolated solve copy only the two assets to an empty writable
directory and run `python solution/decode.py DIR`. The Docker build
context contains only the Dockerfile and those two assets.
