# Recovering vessel identities from a shared digital recording system

See [results.md](results.md) for the revised blind trials, controls and container checks.

## Measurements and sample selection

The target is the receiving vessel in each recording. The source is
[Sound of Water](https://huggingface.co/datasets/bpiyush/sound-of-water/tree/f42b6f7dd87f3c12cee7806adc0216129194a63d).
The source authors identify each receiver in
[localisation.csv](https://huggingface.co/datasets/bpiyush/sound-of-water/blob/f42b6f7dd87f3c12cee7806adc0216129194a63d/annotations/localisation.csv).
A join of the recorded container ID to its catalog position gives the
answer. The ten catalog portraits, thirty reference pours and thirty
queries all have distinct video IDs.

The original submission used acoustic similarity to select recordings.
This revision keeps its ten-vessel roster, catalog order and instrument
settings. It replaces the entire shot allocation and excerpt selection
procedure. The roster itself is a previously curated set. The following
design measures identification on these vessels under matched conditions.
Same-day recording can share nuisance cues such as room or microphone
conditions, limiting generalization to other recording sessions.

1. Run `sampling.py` using just the pinned annotation table. Require
   vgg-mrcr, normal water, constant flow, clean annotation and no marked
   background noise. Require at least 3.1 seconds between annotated
   endpoints to allow 100 ms of rounding slack for a 3 s excerpt.
2. For each vessel use its earliest eligible video ID for the catalog.
   From the remaining IDs take the earliest date with at least six
   eligible shots, to match reference and query capture conditions.
   Keep the first six in timestamp order. The first three are references
   and the next three are queries. Every audio excerpt is the central
   3 s after resampling. No selection step reads media, model outputs
   or acoustic features.
3. The first reference block follows catalog order. Order the second
   and third sets separately by the SHA-256 of the lowercase annotation
   digest concatenated with the source path. Apply the same rule once
   to all thirty queries together, then split them into three blocks.
   Each vessel appears three times in total. Every hidden block includes
   both repetitions and omissions.
4. Compare the generated assignments and excerpt fractions with
   `captures.json`. Both the builder and the audit enforce this check.
   The capture manifest SHA-256 was fixed at
   `0a0590f52bd4c898afc63ed2feed51d0aa0f2fc2e6977e679dea25f82ca495ef`
   before developing the new readout. No failed cases were replaced.
   The two allocations share 52 of 60 audio source IDs and seven
   identical source/start pairs. Of the 30 queries, 14 also served as
   queries in the original allocation and three share their old start.

## What was simulated

The instrument is a digital multichannel playback system. The
simultaneity, signal routing and delays are constructed. No claim is
made that a room implements this system. The same orthogonal projection
circuit processes both images and sound. The video stores calibration
planes, one per frame. Each plane captures one output of one reference color channel.
The masked receiving vessel in a reference comes from the first frame of
that recording. The three seconds of audio are a separate excerpt of
the same trial. The task requires correspondence by trial, without
assuming sample synchrony with the portraits. Block delay settings can
repeat. There is no speech-based identification step.

For a projector P and a unit delay z, a stage has response
`(I-P) + z P`. Its conjugate transpose is its inverse for unit-modulus z
because P and I-P act on orthogonal subspaces. The image case retains
the entire convolution support. The audio case takes the delay modulo
the block length. Thus the instrument preserves joint signal energy
before rounding. It presents a concrete inverse problem while retaining
the fine resonances in the physical recordings. Broad-band equalization
removes absolute intensity as a useful identifier.

## Solving the released files

The executable in `../solution/decode.py` reads only the three media
files. It gets no seed, crop mask, projector, annotation or clean audio.

1. Center the 90 lossless frames. For each possible last axis collect
   opposite border vectors U and V across all nine color planes per
   output. The final stage puts U in the undelayed subspace and V in
   the delayed one. The positive eigenspace of `V V^T - U U^T` minimizes
   the squared misfit. Choose the lower residual axis, advance that
   component and peel one border. Repeat sixteen times. On the release
   the chosen relative residuals stay below 4.74e-7. When both axes are
   available the alternatives exceed 0.004. Equivalent decompositions
   of adjacent stages need not identify every individual projector.
2. Jointly diagonalize spatial derivative covariances over small image
   patches. Resolve signs and station order against the separate
   catalog by matching color, local variation and edge strength.
   Match each reference set under its one-of-each constraint. This
   gives a common inverse basis and three labeled reference orders.
3. On each sound block, squared inner products between normalized
   Fourier vectors are invariant to the last orthogonal rotation.
   Their variation with frequency offset reveals the cyclic delay.
   Rank the six allowed values, then fit the output rotation by
   maximizing concentration of local power after inverse filtering.
   The implementation uses multiple starts and projects each update
   onto the orthogonal group via SVD. Contrast cutoffs govern search
   restarts only. Neither the verifier nor the identity decision uses
   those cutoffs.
4. After separation, estimate log power in 16 ms Hann windows with
   75% overlap over 200 to 6200 Hz. Average in six successive time
   intervals and subtract a local Gaussian frequency envelope with
   standard deviation 200 Hz. Group reference repeats using the recovered
   portrait labels. For each feature, subtract the overall reference
   mean and divide by pooled within-vessel RMS deviation. Compare
   queries to the ten reference centroids by cosine similarity.
5. Maximize summed similarities over all thirty assignments with three
   slots per vessel across the runs. The gap is the loss in total score
   for the best different labeling. Forbid each winning vessel in turn
   across all three of its slots at that station and take the smallest
   loss over the thirty reoptimizations. This excludes equivalent slot
   permutations. The verifier uses exact identity only.

## Evidence and limits

The solver was developed with access to diagnostics on this frozen
instance. We report sensitivity to feature choice below. The input to
the executable itself consists only of the three released files.
`audit.py` solves first and then opens the source records to compare
recovered signals with the independent measurements. Results are in
`audit.json`, `rankcheck.json` and `counterfactual.json`.

| Check | Result |
| --- | --- |
| Independent CSV joins, distinct video IDs | 70/70 |
| Recovered reverse axis order, block delays, reference IDs | 16/16, 6/6, 30/30 |
| Portrait RMSE on the 0 to 255 scale | 0.749 |
| Minimum centered portrait cosine | 0.99966 |
| Minimum absolute cosine with corresponding equalized waveform | 0.99961 |
| Largest absolute cosine with any other waveform in its block | 0.03103 |
| Classification on the original equalized signals | 30/30 |
| Independent similarity maxima after separation | 29/30 |
| Joint assignments after separation | 30/30, gap 0.12691 |
| Discard first and last 100 ms after separation | 30/30, gap 0.09005 |
| Add independent -1, 0 or +1 count to monitor and recorder, restart with another seed | 30/30, gap 0.12753 |

The rank check holds the logged shared network and delays fixed and
differentiates the 150 normalized station-band powers with respect to
the 45 infinitesimal output rotations per block. All six Jacobians
have rank 45, minimum singular value above 0.099 and condition number
below 3.90. The largest relative power residual from quantization is
below 1.11e-5. This supports local observability of the rotation.
Global uniqueness for arbitrary pours remains unproven. Waveform sign
has no effect on the identity decision.

### Why both modalities matter

Reordering the catalog can be absorbed by the columns of the unknown
input mixer, relabeling stations and vessel numbers together. Both
monitor and recorder remain byte-identical. For a new-to-old permutation
k, the answer function in each run changes from f to
`inverse(k) o f o k`. In `counterfactual.py`, changing only the catalog
changes 28 of the 30 target entries. The solver recovers all 30 new
entries. Conversely no hidden trial contributes to either image file.
Permuting the hidden pours leaves those files unchanged.

Starting with the three indegrees per station and refining by the
ordered colors of the three destination stations gives ten distinct
signatures on the answer graph. Only the identity relabeling preserves
all three answers. Under uniform joint relabeling, a catalog-blind
rule sees 10! equivalent possibilities, giving exact chance 1/10!.
A uniform balanced guess under the stated counts has probability
`(3!)^10 / 30!` or about 2.28e-25. These calculations describe specific
null models. The released assignment is deterministic.

### Shortcut controls

The standalone `baselines.py --without-media` checks two programmed
guesses before scoring. Repeating the station order using only the
prompt gave 6/30. After checking that the assets contained no JSON,
CSV or text sidecars, a balanced shuffle with fixed seed 454 gave 1/30.
Both submissions passed the format check and scored zero.

The thirteen controls in `baselines.json` include two constant rules,
PCM byte counts, RMS, sign changes, 20 ms envelopes, 400 Hz band powers,
10 Hz log powers, a single output, PCA spectra, blind diagonalization
of lagged covariances and two raw image correlation rules. The best
control matched 6/30. No control completed a run. Both PCA and lagged
covariance separation matched 3/30.

Permuting the output wires independently in each hidden run is allowed
by the recorder and preserves station answers. For seven row-wise rules
the same permutation applies to prediction rows. Their best score was
4/30 on the release. Across 65,536 independent permutations the median
best score was 5, with 63,141 draws at least as high as 4 and no perfect
score. This measures sensitivity to wire order. The channel-summed power
range across 90 block-band combinations is under 6.53e-6 of the mean.
Individual channel powers can differ.

### Readout sensitivity

The previous solver's readout matched 23/30 on these recordings.
Adding only the global counts raised it to 26/30. The new estimator
preserves the changing acoustic structure during each pour. In
`sensitivity.txt`, all nine combinations of 128, 256 or 512 samples per
window and 3, 6 or 12 time intervals gave 30/30 with global assignment.
At 256 samples and six intervals all six envelope widths from 100 to
400 Hz gave 30/30. Long windows of 1024 to 4096 samples gave 28/30.
Pooling over the entire pour always gave at most 28/30. This sweep
uses the same recovered waveforms and visual reference assignments.

## Reproduction

Run from the task directory on Linux with Python 3.11 and the four
versions in `environment/Dockerfile`. The packaging and scoring steps
need no access to the original recordings. The following commands
also test the solver without the acquisition log.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
cp environment/assets/* "$work/"
VLE_WORKSPACE_DIR="$work" bash solution/solve.sh
VLE_WORKSPACE_DIR="$work" VLE_LOG_DIR="$work/log" bash tests/test.sh
cat "$work/log/reward.txt"
python authoring/regression.py
python authoring/baselines.py --without-media
python authoring/baselines.py
python authoring/counterfactual.py
python authoring/sensitivity.py
python authoring/replay.py
```

For the optional acquisition audit, mirror the exact files listed in
`authoring/captures.json` and `annotations/localisation.csv` under a
single source root. For example, with the Hugging Face client installed
in the authoring environment, run the following from the task root.
The downloader is only used for this optional reconstruction.

```bash
python - "$work/raw" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
with open("authoring/captures.json") as f:
    cfg = json.load(f)
records = cfg["catalog"] + sum(cfg["banks"], [])
snapshot_download(
    "bpiyush/sound-of-water",
    repo_type="dataset",
    revision=cfg["revision"],
    allow_patterns=["annotations/localisation.csv"] + [r["source"] for r in records],
    local_dir=sys.argv[1],
)
PY
python authoring/sampling.py "$work/raw"
python authoring/build.py "$work/raw" "$work/rebuilt"
cmp "$work/rebuilt/gt.json" tests/gt.json
diff -qr "$work/rebuilt/assets" environment/assets
python authoring/audit.py "$work/raw"
python authoring/rankcheck.py
```

Each input video is checked by SHA-256 before decoding. The fraction
is the selected start relative to available start positions after
resampling. The crop parameters describe a trapezoid on frame zero.
An independent rebuild with the pinned Python packages on Linux x86-64
matched all three media files and the key byte for byte. The dataset
card at the pinned revision declares MIT. See `../NOTICE` for attribution
and the authors' license text. We checked the 40 selected portraits
for faces and watermarks. No original filenames, tags, source timestamps
or other identifying fields are passed through. The monitor is lossless
16-bit FFV1, with 90 planes at 30 fps. The recorder is 18 s of 10-channel
16-bit PCM. The catalog is an RGB PNG with only IHDR, IDAT and IEND.

## Packaging checks

The task regression suite passed all 71 cases, covering four file
conditions, four exact answers, thirty single-entry misses and 33
malformed submissions. All 30 identities must match. See `harbor.json`
for container runs and `blind/runs.json` for model trials. The
`replay.py` script compares runtime hashes and re-scores the saved
submissions. Individual trials do not establish a population pass rate.
