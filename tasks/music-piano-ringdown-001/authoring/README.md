# Reconstructing piano commands from power measurements

[The starting question](https://github.com/evolvent-ai/multimodal_inference_bench/blob/ce6644699bda7cbe33fa75ddfe307e1d60825b72/tasks/xbw-score-c02/instruction.md)
concerns simultaneous piano notes. Here, twelve drivers excite a loaded
membrane. A separate calibration film shows how the instrument moves.
Only an integrated image per trial records the effects of the commands.
The acoustic recordings define the possible inputs. Neither a performance
nor a visible keyboard is available. This differs from VLE's
music-piano-silent series, music-polyphonic-av-001 and phys-chladni-video-001
in requiring identification of a transient input through a changing
mechanical system with unobserved switching and a moving aperture.
No MIB files, code or labels are used.

## Sources and experimental design

The measurements are a controlled physical simulation. Only the piano
samples are real recordings. The experiment isolates information loss
from phase averaging, optical multiplexing and quantization. It assumes
instantaneous exposure, linear mechanics, exact detector gain and a finite set of modes. It does
not measure the performance of an actual vibrometer.

[FreePats Upright Piano KW](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html#UprightKW)
provides CC0 recordings of a Kawai upright made in January 2017 by
Gonzalo and Roberto using a Zoom H1. See [NOTICE](../NOTICE) for license,
archive hash and attribution. [sources.json](sources.json) identifies
the 16 keys and two strike levels in bank order. [bank.py](bank.py)
reads the first 250 ms, mixes the two channels, resamples to 8 kHz,
takes 200 ms, removes DC, balances RMS and applies a common gain before
PCM16 quantization. The ordering is fixed independently of the trials.
The simulated observations are CC BY 4.0, credited to Youxin
Jiang. No people appear.

In the earlier control a separate image was available for each
of 16 repeats. Two frontier efforts solved the control in full.
Here the same commands, mechanics and switches drive a
single integrating detector. The 16 repeats contribute differently
across pixels. One additional flat field counts open gates but omits
their locations and times. The aperture, unknown translations and
polarity schedule are shared across all twelve installations.
A second control used this integrated measurement with an at-rest
reference and a dominant shutter tap. Two coding agents solved that
control. In this release there is no rest frame, every tap is equally
likely and the reference beam changes independently for each tap.
No installation or repeat was discarded. An independent transfer test
uses another controller log, aperture and switch array.

[streams.py](streams.py) keys the release to upstream revision
f562e0b00e572a00b4fc67d43f6fb105f665f6bc. Stream 1 chooses 24 different
records, 24 independent ticks and the speed per trial. Stream 2 assigns
the two inventories. Streams 3 through 6 supply timing errors, switches,
pixel properties, reference beams and calibration states. Stream 7 generates the moving
aperture. [plan.py](plan.py) and
[loading.py](loading.py) write the logs before [experiment.py](experiment.py)
renders anything. The ground truth is a direct projection of the drive
log. Every draw is retained. No sample is selected by solver residual or
model performance. The generator and seeds are outside the image.

## Reproduce from the source archive

Use Python 3.11 with the pinned packages in the Dockerfile. From this
task directory set SAMPLES to the unpacked samples directory. The
following commands compare original member hashes, all media and GT.
Bitwise codec reproduction was tested on Linux x86-64. Changes to
numerical libraries, BLAS or codecs may affect exact bytes.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python3 authoring/bank.py "$SAMPLES" "$work/clean"
cmp "$work/clean/sources.json" authoring/sources.json
python3 authoring/experiment.py "$work/clean/bank.wav" "$work"
for f in bank.wav decay.avi power.png; do
    cmp "environment/assets/$f" "$work/$f"
done
cmp tests/gt.json "$work/gt.json"
mkdir "$work/ws"
cp environment/assets/* "$work/ws/"
VLE_WORKSPACE_DIR="$work/ws" bash solution/solve.sh
VLE_WORKSPACE_DIR="$work/ws" VLE_LOG_DIR="$work/log" bash tests/test.sh
cat "$work/log/reward.txt"
for test in audit carriers correlation controls single no_media stress ablate transfer regression; do
    python3 "authoring/$test.py"
done
```

The solver reads only the three files in the clean workspace. None of
the other commands are needed by the agent. [results.md](results.md)
summarizes the tests and their scope.

## From the film to the installation

A randomly oriented reference wave and four interleaved shutter taps
model moving fringes with a missing exposure and beam log. The finite
integer angle range describes a tip/tilt reference mirror with quantized
settings. Its path length supplies a common phase per firing. The
observation law ignores noise other than readout rounding.

A uniform static phase makes every single-pixel marginal independent of
motion. In products across frames, a cosine of the phase difference
survives spatial averaging. Each tap contributes its own pair of
difference-frequency peaks. The solver synchronizes the signs and
identities of candidate tilts with triangle consistency and votes from
six additional anchors. After removing these ramps it uses the leading
eigenvector of a complex frame correlation matrix to initialize relative
path phases. No shutter assignment or logged reference enters this step.

A robust fit projects out two static sine/cosine coefficients per pixel.
It jointly estimates the wave motion and the residual common path phase,
using a constant spatial field orthogonalized against the 144 sine
products. A fixed time-independent displacement is absorbed into the
unknown speckle phases. The subsequent modal fit therefore includes an
unknown constant per mode. It also absorbs inversion of phase and the
selected tap's unknown time shift into the two free oscillator
coefficients per mode. This is why a consistent subset comprising about
one quarter of the detector can determine the installation.

Each unit-peak bare mode has generalized mass one quarter of the bare
mass. Let G be the matrix of sine modes evaluated at load points, divided
by 6.5, and let B contain the squared bare angular frequencies on its
diagonal. The mass and stiffness matrices in these units are

```text
M = I + 0.012 G^T diag(m) G
K = B + (2 pi 60)^2 G^T diag(k) G
K W = M W diag(L)     W^T M W = I
s = -12 + i sqrt(L - 144)
```

The damping matrix is 24 M. The solver estimates the shared frame
times and speed, fits a free sine and cosine coefficient for each
loaded mode and uses eigenvector and frequency derivatives to refine
the loads. Sorting into known grade counts enforces the inventory.
The timing anchor removes an arbitrary time origin. Calibration does
not require observing the piano excitation.

## Calibrating an unknown moving aperture

Think of a binary screen translated over a camera recording repeated
images. The idealized sensor sums the transmitted irradiance. The
screen repeats across boundaries. Its projection is exactly registered
to detector cells. A 32-bit linear integrator stores the result as two
lossless 16-bit pages. Illumination, gain and cell response are uniform.
These assumptions isolate multiplexing from other sources of error.

The flat field is a circular convolution of a binary pattern with a
16-point support. Its expected autocorrelation is elevated at
each relative shift of two repeats because those terms correlate the
same random pattern with itself. Peak thresholding alone misses real
shifts. The solver assembles mutually consistent translations by summing
scores against a growing point set. It divides out a candidate support
in Fourier space, accepts only binary solutions with exact integer
reprojection and sorts the translated screens by their packed bits.
The common origin and repeat order are nuisance freedoms. Reordering
all switch rows together with their gates preserves the answer.

## Recovering switching and commands

For one mode write z for the complex displacement amplitude at 208 ms.
A velocity impulse contributes its projection on the mass-normalized
mode times exp(s times elapsed time) divided by the damped angular
frequency. The renderer steps forward at 8 kHz. The inverse evaluates
the finite exponential sum, including the final negative sample, for
all 6,144 possible driver, record and tick triples. The last possible
impulse occurs at 207.5 ms.

Uniform independent modal phases remove cross-mode interference.
The expected squared velocity per mode is L times squared amplitude
divided by two, including the decay derivative. Within each mode the
driver inputs still interfere coherently. For a pixel p, repeat r, and
mode j let A[p,r] be the gate, B[p,j] the squared mode shape and
u[r,j] the scaled modal power L[j] |z[r,j]|² / 100000000. The image
before rounding is

```text
2^24 sum_(r,j) A[p,r] B[p,j] u[r,j].
```

Thus 6,889 pixels jointly constrain 2,304 unknown powers. Using only
the mean aperture would collapse each bundle of 16 columns into one.
The calibrated matrix has full column rank for every installation.
Least squares recovers the individual phase-averaged powers.

The same unknown switch array is used for all twelve installations.
For two repeats, split the complex contributions into U and V according
to whether the driver signs agree or differ. Their power contrast is
4 Re(U conj(V)). A partition with weak modal coupling on either side
tends to have low contrast. The solver scores all 2,048 partitions up
to reversal using the normalized squared driver couplings across 1,728
modes. It combines predictions along paths of length two and refines
the consensus. This is a statistical initializer. A whole row reversal
has no observable effect. The residual choice of one sign per driver
is resolved using the recorded waveforms.

Twelve complex responses in one mode have 23 real degrees of freedom
after removing a common phase. Even with known switches, 16 real powers
cannot identify a general response. The missing constraints come from
using the same two recorded waveforms at each driver in every mode of
the trial, with the same ticks. The scorer asks only for those discrete
commands.

A regularized projection onto the measured radii uses squared driver
couplings to set the prior scale. Its output provides noisy initial
complex amplitudes. For each driver, the solver ranks 496 record pairs
at 31 relative delays over all modes and expands the best candidates to
valid absolute times. A channel pair's real inner product is invariant
to a common rotation and conjugation. A block search fits these inner
products, estimates the remaining column signs by agreement across
installations and refines proposals against all measured powers.

Absolute time is observable because a common one-tick delay multiplies
power by exp(0.012) with fixed gain. The solver tests cyclic offsets as
initializations only. It evaluates every candidate with the actual
nonperiodic response. If one-at-a-time changes stall, it re-estimates
the common offset and exhaustively refits both attacks at a site
conditional on all other sites. The final residual uses the integrated
detector image with the estimated gates. Ground truth never enters the search.
