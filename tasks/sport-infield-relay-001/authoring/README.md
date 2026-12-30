# Infield relay audit

## What was recorded

[Retrosheet](https://www.retrosheet.org/notice.txt) supplies the pre-pitch state and credited sequence. The information used here was obtained free of charge from and is copyrighted by Retrosheet.  Interested parties may contact Retrosheet at "www.retrosheet.org".

The [2024 event files](https://github.com/chadwickbureau/retrosheet/tree/2879a55fc63df2700979ea7d62eb5938bfe180d0/seasons/2024) are pinned to a single revision. Each row of `plays.json` specifies a file, game ID, inning, batting side and three event strings. The parser independently reads the first three non-NP plays of that half-inning. Two safe arrivals with explicit advances establish occupancy. The next record gives the grounder, putout and any relay. A parenthesized runner number denotes the runner forced at the next base. The trailing 3 on a GDP is the last defender. For example, in BAL202409070, top of the seventh, a walk and a double advancing the first runner to third precede a pitcher-to-first out. No interpretation of a player's apparent intent is graded.

Selection required simple advances in innings 1–9, two occupied bases, an unambiguous groundout, force or double play and distinct sports tuples. There are six first outs at first, six at second and four at third. Four plays include a second out. These 16 plays stay together throughout the readout experiments. No play was dropped for a reconstruction error.

## What was simulated

This is a projected tactics board. The XY tracks, speeds, beacon timing, readout and camera are simulated. Retrosheet supplies no tracking coordinates. The pickup tick and sampled positions come from the simulator state before the optical projection. They describe this replay only. Exact equality is meaningful for discrete event codes and shutter settings. No tolerance is applied to an inferred physical speed.

The optical response is derived from [DiffuserCam's PSF](https://github.com/matthewachan/DiffuserCam/blob/60b40234c2ef26b669b33dc1faa518aeb33848fe/img/psf.tif), used in its [real-data configuration](https://github.com/matthewachan/DiffuserCam/blob/60b40234c2ef26b669b33dc1faa518aeb33848fe/config/real_data.json). We remove 24 rows at each end and 224 columns from each side, then average nonoverlapping four-by-four blocks. The archived MIT notice and replay license are in `../NOTICE`. No game footage, voices, faces or player identifiers are distributed. [MIB wy-en-013](https://github.com/evolvent-ai/multimodal_inference_bench/tree/ce6644699bda7cbe33fa75ddfe307e1d60825b72/tasks/wy-en-013) inspired the two-runner question. It contributes no media or code.

The generator shuffles the records and balances a seeded incidence matrix. Each exposure adds 60 translated responses. Pixel pitch, clock phase, clipping assumptions, rounding and automatic gain are specified in the prompt. The same site and slot keep their gain across both delays. The 12-bit values are stored in lossless 16-bit PNGs. Sixteen plays contribute to only eight overlapping views at each tick. Identical positions contribute with multiplicity. The runtime has 36 PNGs and no generator, source table, seed, answer, network dependency or attached PNG text chunks.

## Constructive recovery

1. At every site, the two delayed differences form four-edge cycles. Signed sums on a cycle vanish up to two ADC counts. Propagate consistent signs and integrate the two difference operators by least squares. This leaves an arbitrary signed scale and offset at each site.
2. At the opening ticks, test near-steady motion, leads moving toward the next base and a fair ball. Hypothesize that the batter, ball and all runners vacate their initial markers. Two early log ratios share a scale. Eliminate it, reweight the nonlinear response, and fit nonnegative paired displacements with shared support across slots. These are solver hypotheses. The closing forward check tests their implications against all 35 sheets. Peak distance to an integer at calibration was 0.0154 counts.
3. Whiten the translation dictionary and recover integer multiplicities with a total count constraint. Extrapolate from the previous two frames, expand neighborhoods of fractional coefficients and try individual beacon moves. Check full column rank on every recovered support. Sum the fitted responses, take logs, difference, rescale, quantize and compare all 143,360 values exactly.
4. At the first three ticks each isolated beacon occupies exactly three slots. Fifteen distinct signatures are visible. Balance fixes the last. Propagate player reachability forward and backward through the staggered exposures. Enumerate possible ball legs, stationary holds, handlers and force-eligible occupancy masks. Of the observed site/slot/tick triples, 837 cannot come from any eligible player path. The launch counts and coverage of those triples leave one of four joint hypotheses. For the tick at which the ball stops, collect the middle open slot position of each defender over every surviving transition. All 96 sets are singletons. This is a conditional discrete check given the reconstructed optical supports.

The middle exposure is intentional. Before asking for the alignment, we compared all three open slots. A reachability check at pickup left more than one possible site in one case for the first slot and four for the last. At the middle slot there were none. Requiring an entire defensive alignment tests whether a solution has resolved the fielders away from the ball. In the previous version it was possible to recover the throw sequence with only partial optical reconstruction. We kept the same images and changed the requested event log.

## Independent checks and limits

`certificate.py` renders a second way using a full table of translated columns. Every one of the 120 whole-play shutter transpositions changes at least 35,430 readings. The 350 valid two-slot exchanges preserving both margins and distinct columns change at least 35,412 each.

Consider one beacon moved at one sampled exposure or along a segment of at most nine consecutive ticks. For a changed tick t, both endpoints of every difference wholly outside t ± 8 retain their raw values. The largest of these unaffected differences bounds the new site gain using the half-count quantization interval. All four neighbors of t at delays ±9 and ±14 stay fixed. Intersecting both signs of those four constraints bounds the norm of an invisible raw perturbation at t by 2,006. Moving one sampled beacon from any of the 2,497 used positions to a different board site has norm at least 19,948. This excludes 550,368,000 single-beacon replacements. Multiple coordinated changes before quantization remain outside this argument. No claim of global uniqueness under arbitrary nonlinear changes is made.

`attack.py` checks PNG chunks, a balanced prompt-only schedule, file sizes, opening, ending and aggregate statistics, plus direct lead-template correlations. All eight guesses scored zero complete records. They are controls with a fixed sports prior. Even given the two correct unordered inventories, a uniformly random assignment succeeds with probability 1/16! (4.78e-14). This is a random-pairing calculation only.

`greedy.py` gives an ablation the true linear exposures before log, unsigned differences and quantization. It greedily subtracts the best whitened response 60 times. It matched 5,284 of 16,800 sampled beacons including multiplicities and exactly recovered 0/280 exposures. A second baseline gets the unprocessed exposures, the correct shutters and the pickup ticks. It searches each reachable square by summing matched-filter responses across the three slots with allowance for motion. It recovers 1/96 exact positions and 0/16 alignments. These are intermediate diagnostics. Only the submitted JSON determines reward. See `blind.json` and `harbor.json` for agent and container evidence.

## Rebuild

From the task directory with Python 3.11 and the image's pinned packages, use a fresh temporary directory. Only the source fetch needs network access. Archive hashes are in `sources.sha256`.

```bash
set -eu
scratch=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 authoring/fetch.py "$scratch/data"
python3 authoring/build.py "$scratch/data" "$scratch/media" "$scratch/key"
diff -qr environment/assets "$scratch/media"
cmp tests/gt.json "$scratch/key"
python3 authoring/certificate.py "$scratch/data"
python3 authoring/greedy.py "$scratch/data"
python3 authoring/attack.py
python3 authoring/check.py
export VLE_WORKSPACE_DIR="$scratch/media" VLE_LOG_DIR="$scratch"
bash solution/solve.sh
bash tests/test.sh
cat "$scratch/reward.txt"
```
