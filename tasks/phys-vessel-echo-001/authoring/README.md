# Recovering vessel identities from a shared digital recording system

## What was measured

The question asks which physical object received water in each recording.
It does not ask which transfer matrix generated the observations.
The data are 70 distinct real pours from [Sound of Water](https://huggingface.co/datasets/bpiyush/sound-of-water/tree/f42b6f7dd87f3c12cee7806adc0216129194a63d).
The ten gallery portraits, thirty reference trials and thirty query
trials use disjoint video IDs. The source authors identify each
receiver in [localisation.csv](https://huggingface.co/datasets/bpiyush/sound-of-water/blob/f42b6f7dd87f3c12cee7806adc0216129194a63d/annotations/localisation.csv).
The acquisition log in `captures.json` maps these IDs to stations. The
answer is a join on container ID and catalog position. No acoustic
estimate enters this join. All sources have setting vgg-mrcr, normal
water, constant flow, clean annotation and no marked background noise.
Among the ten alternatives are three transparent cylindrical glasses
and three opaque cylindrical ceramic vessels. A recording ID never
appears in the challenge files.

We deliberately selected reference groups with consistent sound across
different trials and queries with separable spectral signatures. This
is a curated finite identification problem. The labels are independent
of the solver, but example selection used those labels and acoustic
similarities. The results do not estimate accuracy on new recordings.
Station assignments, gallery order and the network were randomized
before solver evaluation on the released media. The query counts vary
from two to four per vessel across all runs. Individual runs admit both
repetitions and omissions.

## What was simulated

The instrument is a digital multichannel playback system. The
simultaneity, signal routing and delays are constructed. No claim is
made that a room implements this system. The same orthogonal projection
circuit processes both images and sound. The video stores calibration
planes, one per frame. It is not a film of ten people pouring at once.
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
   the chosen relative residuals stay below 7e-7. When both axes are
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
4. After separation, compare the log power spectra of the queries with
   the three independent references for each vessel. Subtract the smooth
   component to emphasize narrower resonances and retain a weaker
   broadband term. Each station takes its own best match. No permutation
   constraint is imposed on a hidden run.

## Evidence and limits

The following checks distinguish recovery of measured signals from a
coincidental match to the answer. Full numbers are in `audit.json`,
`rankcheck.json` and `counterfactual.json`.

| Check | Result |
| --- | --- |
| Independent CSV joins, distinct recordings | 70/70 |
| Recovered reverse axis order, block delays, reference IDs | 16/16, 6/6, 30/30 |
| Portrait RMSE on the 0 to 255 scale | 1.034 or less |
| Minimum centered portrait cosine | 0.99980 or higher |
| Minimum absolute cosine with corresponding equalized waveform | 0.99953 or higher |
| Largest absolute cosine with any other waveform in its block | below 0.031 |
| Identities and smallest winner gap in the reference score | 30/30, 0.07650 |
| Discard first and last 100 ms after separation | 30/30, gap above 0.071 |
| Add independent -1, 0 or +1 count to both streams, restart with another seed | 30/30, gap above 0.072 |

The supplied rank check holds the logged shared network and delays
fixed. It differentiates the 150 normalized station-band powers with
respect to the 45 infinitesimal output rotations per block. At the
recorded settings, all six Jacobians have rank 45, minimum singular
value above 0.083 and condition number below 4.38. The largest relative
power residual from integer quantization is below 1.12e-5. This supports
local observability of the rotation under those conditions. It is
neither a global uniqueness theorem nor a guarantee about arbitrary
pours. Global waveform sign is irrelevant. The objective criterion is
exact receiver identity. There is no fitted tolerance in grading.

### Why both modalities matter

A reordering of the ten catalog entries can be absorbed by the columns
of the unknown input mixer, with stations and vessel numbers relabeled
together. Under this change both the monitor and the recorder can be
byte-identical. For a new-to-old permutation k the answer function in
each run changes from f to `inverse(k) o f o k`. In the replay
`counterfactual.py`, changing only the visible catalog changes all
30 target entries. The media-only solver recovers all 30 new entries.
Conversely no hidden recording contributes to the monitor or catalog.
Permuting hidden trials leaves those two files unchanged.

Starting with the three indegrees per station and refining by the
ordered colors of the three destination stations gives ten distinct
signatures on the answer graph. Thus only the identity relabeling
preserves all three answers. Under uniform joint relabeling a catalog-blind
rule sees 10! equivalent possibilities, giving exact chance 1/10!.
Even knowing the query counts, a uniform shuffle among distinct value
orders has exact-match probability product(count!)/30! = 4.05e-25.
These statements concern the specified randomizations, not an upper
bound on arbitrary inference from the joint signals.

### Shortcut controls

The twelve controls in `authoring/baselines.py` use no capture log or
reference decoder. All predictions precede the first read of the key.
Two controls ignore the files. The acoustic controls compare the
recorded channels to block 1 by PCM byte counts, RMS, sign changes,
20 ms envelope, 400 Hz band powers, 10 Hz log powers or principal
component spectra. The single-output control broadcasts the estimate
for the first hidden output across each run. Two further controls use
raw image correlation to match the first reference outputs to catalog
tiles, either directly or to relabel the spectrum estimates.

The best control on this release matched 7/30, with no complete run.
An arbitrary permutation of the output wires in any hidden run is
itself an allowed final orthogonal mixing and preserves the station
answers. For seven row-wise rules the corresponding prediction is
obtained by permuting its rows. Over 65,536 sets of such independent
per-run permutations, the best of those seven rules scored at least
7 on 6,956 draws, with median 5 and no perfect score. This diagnostic
tests sensitivity to wire order. It does not estimate a general pass
probability. The channel-summed power range across all 90 block-band
combinations is under 4.7e-6 of their mean. Individual channel powers
are deliberately not used as evidence of exact energy balance.

### Alternative spectral estimator

`sensitivity.py` keeps the recovered waveforms and reference orders
but replaces the final feature with a median Welch spectrum. Across
four FFT sizes (512 to 4096) and three smoothing widths (100 to 400 Hz)
the results range from 26 to 30 correct. Three settings reach 30.
With no subtraction of the smooth spectral envelope the range is 18
to 21. `sensitivity.txt` includes all 16 settings and all 48
leave-one-reference-block-out variants. This is a sensitivity study,
not an independent separation algorithm.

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

The four real Harbor 0.31.0 jobs in `harbor.json` used rootless Docker
on Linux. Both oracle runs scored 1 (30/30), both nop runs scored 0,
with matching verifier report digests within each pair. All four jobs
completed with zero retries and zero trial errors. The host does not
delegate a CPU controller, so the runs used `--cpus ignore` and retained
the 4096 MiB memory setting. Harbor logged a skipped image OS precheck
and best-effort artifact copy failures for the missing nop answer. A
separate image inspection confirmed linux/amd64 and a network-disabled
container verified the three input hashes and absence of test, solution
and acquisition files. The nop verifier itself returned zero normally.

The repository robustness probes passed, including NaN, both infinities
and duplicate keys. The task regression suite additionally exercises
every individual one-entry miss, malformed input, size limits and
non-regular files. The score requires all 30 integer entries exactly.

## Frontier self-evaluation

OpenLux gpt-6.3-astra, one independent conversation per requested
effort. The model ID is the one returned by the endpoint. Provider
routing and internal effort cannot be independently verified.
These are observed trials. They are insufficient to infer whether
the pass probability at either effort is below 20%.

| Effort | Model replies | Python executions | PNG views | Seconds | Stop | Points | Exact runs | Reward |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| High | 32 | 31 | 5 | 1853.2 | final | 3/30 | 0/3 | 0 |
| XHigh | 33 | 32 | 2 | 3245.91 | direct | 3/30 | 0/3 | 0 |

The online API had no web tools. Each task execution used an isolated
network namespace, one CPU, a 4 GiB memory limit, Python 3.11, NumPy,
SciPy, PyAV and Pillow. The only starting files were the three release
assets. The model could inspect all samples, return images and retain
files across Python calls. There was no shell, separate audio player,
oracle, metadata log or grader feedback. The limit was 7200 s total,
32 Python calls at up to 600 s each and one final answer. This API
harness differs from Harbor. The Harbor results above are for the
reference and no-op agents. The prompt digest, requested settings,
aggregate call statistics, submissions if present, and reports are
under `blind/`. Run `python authoring/replay.py` to check hashes and
rescore locally without a model account.

High submitted three permutations even though receivers can repeat.
It returned identical assignments for the last two runs. The result
is a valid submission scored by the task verifier.

The API client retried interrupted requests within the same wall
budget. These transport events did not count as submissions. Python
execution had a 128 MiB per-file limit in addition to the memory
limit. One XHigh attempt to save a large intermediate array hit this
limit on execution 20. The session continued to run code. To check
feasibility we separately ran the reference decoder under the same
sandbox limits using only the three media files. It returned 30/30.
These constraints can affect strategy and are a limitation of the
model comparison.

XHigh also had a Python execution terminate with exit code 137.
Its last Python attempt combined an estimated visual operator with
source separation and spectral matching. An array shape error prevented
that attempt from writing an answer. Its matching rule assigned distinct
vessels within each run and so could not recover the actual repeated
receivers even with that error fixed. The final model message supplied
a separate valid JSON prediction allowing repeats. The score above
uses that prediction. Neither score comes from treating a timeout,
invalid format or missing answer as a failed solve.
