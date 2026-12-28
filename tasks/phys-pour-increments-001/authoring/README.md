# Measuring twelve volume changes

This is a measurement of **nominal** volume change. The reference is an
optical level difference in a specified geometry. It does not establish
the weight of a pour, true internal capacity or a hydrodynamic law.
The two observations for each answer come from the same physical pour.
Only the earlier image window and later sound are released for that pair.

## What is new

The two silent pour-volume tasks in v0.1 estimate total mass or volume
from a visible pour. The closest acoustic task, phys-hidden-prop-av-001,
uses the same dataset but asks for the order of seven final fractions
in three opaque vessels. Here all bottles have the same geometry and
all later sounds overlap. The model must recover twelve *differences*
in mL across unknown intervals. The twelve later waterlines, elapsed
times and original source files are withheld. Ranking pitch alone cannot
establish a change from twelve different starting levels.

## Provenance and processing

See [NOTICE](../NOTICE) for attribution and the MIT grant identified by
the **pinned** Sound of Water 50 dataset card. Consult that revision,
since the license field is absent on the newer card. The 17 video hashes
in [captures.json](captures.json) match the Git LFS SHA-256 identifiers
at the pinned revision. Source annotations
[here](https://huggingface.co/datasets/bpiyush/sound-of-water/blob/f42b6f7dd87f3c12cee7806adc0216129194a63d/annotations/localisation.csv)
identify clean, normal-temperature water recordings in two settings.
[Container 41](https://huggingface.co/datasets/bpiyush/sound-of-water/blob/f42b6f7dd87f3c12cee7806adc0216129194a63d/annotations/containers.yaml)
is a transparent PET bottle with net height 16 cm and bottom diameter
6.5 cm. The cylindrical approximation uses these numbers by definition.

- The camera map gives source-pixel registration. Reference rows give
  capture ID and center frame. Question rows give capture ID, earlier
  and later frame numbers, and two original-image vertical coordinates
  for the independent visual check. All indices start at zero.
- Use the green channel over the bottle only, with lip-to-base distance
  scaled to 160 rows. Resample before cropping the 43-frame windows.
  The silent AVI stores these images losslessly. The builder compares
  every pixel after decoding. There are no face views or source overlays.
- Use original presentation times to synchronize audio before cutting.
  Four paired observations per calibration pour can overlap. The five
  calibration recordings and twelve question recordings are disjoint.
  Question windows do not overlap even with the propagation guards.
- The 28-channel receiver is a **digital simulation**. Sources are real
  water recordings. Balance each source in two bands, delay extended
  signals, sum without circular shifts, apply independent clock drift,
  normalize receiver RMS, reverse selected polarities and
  quantize once to PCM16. The reference WAV uses constant RMS per clip.
  No duration, file order, or gain code specifies the volume. Natural
  differences in lighting and recording spectra remain. All three
  containers are rebuilt without original filenames, timecodes or tags.

## Optical reference and tolerance

[build.py](build.py) computes the targets without audio predictions.
[optical.py](optical.py) measures the rising band of moving water from
the full video, including the later frames unavailable to the solver.
For each of five overlapping strips it smooths absolute frame changes,
tracks a coherent rising boundary by dynamic programming and computes
the centroid of excess activity around it. Take the median row across
strips at each endpoint separately. The earlier minus later row times
pi * 3.25^2 / 10 gives mL. Round once to 0.01 mL for scoring.
[readouts.json](readouts.json) contains both endpoint readings by strip.

A separate coding assistant, without audio, answer files or solver
predictions, read gridded temporal medians and slit views. These readings
are a cross-check only. They never enter the computed answer. The
absolute difference from the optical consensus has median 4.45 mL and
maximum 11.49 mL. Of 60 single-strip changes, 58 agree within 18 mL.
The exceptions on q04 and q10 reach about 19 and 20 mL. The five strips
share pixels and are not independent replicates.

One row represents 1 mm or 3.318 mL. A tolerance of 18 mL corresponds
to 5.42 rows, approximately the largest second-reading discrepancy
plus a row of localization uncertainty at each end, rounded to whole
mL. This empirical budget applies to these selected clips. It is not a
confidence interval. The grader compares exact decimal endpoints.

Selection was purposive. We screened 19 recordings on a grid from 18%
to 74% in steps of 4% of recording length. We required separated windows
in the body, consistent optical readings and a distinct acoustic ridge.
Among feasible windows we considered pilot acoustic fit errors (rounded
absolute residual at most 12 mL before array mixing), strip dispersion
and agreement with the second reading. A constrained selection spread
the target increments to limit constant guessing. This is a curated
solvability test. Pilot errors do not estimate out-of-sample accuracy.

## Reconstructing from the three released files

1. In [vision.py](../solution/vision.py), integrate the log activity
   contrast on moving paths through the bottle. This estimates the
   visible edge in the small local window. Its offset from the bulk
   centroid can largely cancel through the common calibration.
2. [unmix.py](../solution/unmix.py) tests ordered channel pairs, rate
   corrections and polarities. Recover the two endpoints by the shared
   residue of their arrival lags. Fit the interior clock settings and
   assign unique marks. Refit directions across frequencies using all
   channels, then alternate between waveform reconstruction and gain
   refinement. See [array.md](array.md) for the clock conventions,
   derivation and numerical method. The generator sets the last mark
   to the maximum positive rate error to stress synchronization. The
   solver searches all seven possibilities.
3. For a fixed neck, air compliance scales with remaining volume while
   neck inertance is roughly fixed. Thus inverse squared resonant
   frequency is approximately affine in waterline row. With locally
   steady flow it is also roughly affine in time. [ridge.py](../solution/ridge.py)
   integrates spectral evidence over candidate curves through the
   center, reducing the influence of splashes. Fit the row relation on
   the 20 calibration pairs and subtract predicted later rows from the
   twelve observed starting rows. The calibration absorbs neck effects
   and the unknown intercept. The oracle has no target or controller data.

[Audit results](audit.json) confirm all 28 marks, 28 offsets and 12
directions, including all rate and polarity settings. The leading
endpoint hypothesis wins by only 1.16% and initially includes 11/12
directions. The all-channel fit resolves the last one. The geometry
remains correct after adding noise or requantizing. After registration and gain compensation, the steering
matrix has entries exp(-2 pi i f (m-21) d / 48000). Evaluate singular
values on a 1 Hz grid over 300 to 840 Hz. Between grid points the
spectral change is bounded by the Frobenius norm of the delay matrix
times pi / 48000. This gives a minimum singular value above 1.93 and
condition number below 3.86. This certifies separation in that band
**given the geometry**. Absolute gain is immaterial. It does not prove
a unique waveform outside the recorded interval or a unique physical
model. Interior recovered waveform correlations exceed 0.976, with
cross-source magnitudes below 0.045. Peak shifts from the unmixed
originals stay below 0.217 Hz.

All 12 are within tolerance with maximum error 11.899 mL and mean
5.824 mL. Each of five whole-recording calibration holdouts passes
(worst 16.86 mL). Shorter and longer analysis windows, removing two
frames at either end, adding 1% RMS noise and reducing PCM precision
also pass separately. See [ablate_views.json](ablate_views.json).
Ignoring rate errors hits 3/12. Treating the first and last channels
as synchronized endpoints hits 5/12. Once the full registration has
been solved, delay-and-sum also passes with the other stages intact
(maximum 12.888 mL). Replacing ridge tracking by one Welch peak or
tracking by an untracked onset hits 7/12. A single center-frame nearest
neighbor hits 1/12. None of 24 frame, row or source shuffles passes.

Even with the **full fitted acoustic decoder** and the twenty calibration
levels, eight models using packet sizes, luminance or unordered image
histograms (nearest neighbor and ridge regression) reach at most 1/12.

[Thirteen controls](baselines.json) achieve at most 3/12, including
audio-only, optical-only, compression sizes, brightness, contrast and
first-frame features combined with beamforming. The best constant can
hit two. Uniform independent guesses over the stated range pass with
probability at most 4.74e-18. Even given the exact unordered multiset,
64 of 12! uniform permutations pass (1.34e-7). These are specific null
models, not an upper bound for informed physical solvers.

## Reproduction

From this task directory use Linux, Python 3.11 and the exact packages
in the Dockerfile. Only the optional source rebuild requires a download.
Use an empty output directory outside the task. The other checks run
offline. Pass the same source cache to audit.py for waveform comparisons.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python authoring/build.py /tmp/water-source /tmp/water-rebuilt
diff -qr environment/assets /tmp/water-rebuilt/assets
cmp tests/gt.json /tmp/water-rebuilt/gt.json
cmp authoring/controller.json /tmp/water-rebuilt/controller.json
cmp authoring/readouts.json /tmp/water-rebuilt/readouts.json
python authoring/audit.py /tmp/water-source
python authoring/regression.py
python authoring/chance.py
python authoring/baselines.py --predict
python authoring/baselines.py
python authoring/ablate_views.py
python authoring/replay.py
python authoring/sensitivity.py
~~~

## Evaluation protocol

The [Harbor record](harbor.json) contains per-job results and file
hashes. Both repeated reports are byte-identical within each agent.
On the rootless host there was no delegated CPU controller, so the
command used --cpus ignore. The task definition still requests two CPUs
and 4096 MB RAM. Harbor logged an image OS preflight skip and the
expected missing optional answer artifact for nop. Separate Docker
inspection verified linux/amd64. A network-disabled container reproduced
the three asset hashes and passed the strict NaN and duplicate-key
probes. Docker build uses pinned wheels. The declared scheduler network
mode is public. The solution uses no network calls.

The [blind record](blind/runs.json) contains the system prompt, requested
efforts, returned model ID, per-run counts, hashes and scores. Each
OpenLux chat-completions run started fresh with the exact instruction
and only the three assets in an isolated Linux Python workspace. The
external API received text and solver-selected PNGs, with no web tools.
Python processes were network-isolated with 4 GiB RAM, one CPU and
persistent files. The harness executes the first complete Python block
per turn and returns stdout, stderr and up to two images. It allows 32
executions, 600 seconds each, within 7200 seconds total, and one final
text reply. API transport retries are not additional independent trials.
The solver can leave an answer file or submit JSON directly. It receives
no score feedback. The provider's internal reasoning settings cannot be
verified independently. Replay checks the submitted files against the
same grader without calling the model.
