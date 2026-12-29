# Reuniting a vibration trace and its engine recording

This task asks for actual upshifts on a motorcycle, including repeated changes and intervals with downshifts only. The visible parts are the ignition area and the rim of the instrument housing. Neither a shaft nor the gear digits are visible. A frame alone gives no direction or rate. Sound alone cannot order the results by video. A solver must relate two different manifestations of the same running engine.

The [review report](review.md) covers motion and audio controls, LCD readings, the two blind failures, sandbox isolation and a reconstruction of the earlier distractor placement.

## Source and independent measurements

The [Commons master](https://commons.wikimedia.org/wiki/File:Slovenia_Tour_-_Showing_off_(POV-RAW).webm) by dertypmitdermt is 549201874 bytes. The license, attribution and edits are in [NOTICE](../NOTICE). Use the [original WebM](https://upload.wikimedia.org/wikipedia/commons/8/80/Slovenia_Tour_-_Showing_off_%28POV-RAW%29.webm), SHA-256 `e8329d1ed244e550739196dafb70541d5df7a9808881aa835a0202239d103365`. Smaller transcodes change the visual signal.

The recording supplies the frame and sample clocks and the independent LCD labels. The interchannel delays are known digital routing parameters.

1. Identify each clip by its first zero-based source frame k. [segments.json](segments.json) records independently shuffled orders and the leading sample counts. Nominal video PTS is 0.007 + k * 1001 / 60000 seconds. Decoded audio starts at zero. Round that PTS to the nearest audio sample, subtract the recorded lead L and take 272272 samples. The video spans 176176 samples. Its start is L / 48000 seconds in the audio block, to sample precision. The target recording is uninterrupted. The lead is expressed at the 48 kHz source rate before mixing. No two audio blocks overlap. The leads were randomly drawn in integer sample units within the available padding, without locking them to the frame grid.

2. The full instrument LCD gives actual gear readings. [display.csv](display.csv) records the sequence, both directions of change and visibility notes for every interval. Direct inspection of the original display gives nine increases and nine decreases. Six clips have no increase. All increases have a two-frame bracket from an old digit to a new digit with a mixed or ambiguous LCD refresh between them. Use the midpoint in frame time relative to the first video frame and add L / 48000 to obtain the time in the audio block. This measures the indication on the LCD. The instant of clutch engagement is unknown. The annotations are frame readings made during AI-assisted review. The rebuild generates a sheet of all nine transitions for independent human checking, including glare at frame 2077 and a partial old digit at 13924.

Selection was deliberate. We screened for a trackable housing, visible changes in the full view, intact engine sound and strong cross-modal evidence. Audio helped locate candidate regions. No acoustic prediction sets a label. We swapped two distractor placements during development to resolve a competing assignment, keeping the same recordings. The source offsets, digit readings and crop coordinates are outside the image. A candidate window with competing offset peaks was dropped. The choice of intervals and solver settings used this ride, so the evidence demonstrates solvability on this fixed item. It cannot establish accuracy on unseen rides.

## Transformations

Each row of crops.txt describes one frame, in release order. The first two numbers place a 448 by 320 luma tile around the instrument landmark at tile coordinate (224,192). The other two give the subpixel center of the circular badge within that tile. We followed a template using normalized correlation, interpolated unreliable detections and smoothed the centers with a Gaussian of standard deviation 1.45 frames. The stored coordinates freeze the crop independently of template matching implementations.

The moving 128 by 120 crop retains relative motion between the badge and the metal components above it. A fixed mask removes the lower corners. There is a single affine luma adjustment per video. There is no video speed change or added vibration.

The audio is a controlled digital mixture of actual ride recordings. [routing.json](routing.json) gives three [center-channel start in 48 kHz source samples, delay in 24 kHz output samples] entries per mix. All 39 intervals including their 96-sample guards are disjoint. One is the synchronized target. The other two are from the same motorcycle and include similar acoustic patterns. Each source is downmixed, low-pass resampled to 24 kHz, DC centered and scaled to unit RMS. For a delay d, channels 1, 2 and 3 take the source at n+d, n and n-d, respectively. Guards supply the boundary samples without wrapping or zero padding. The channels share one final gain per block. Each block contains three distinct signed delays, one each drawn from [-17,-10], [-4,4] and [10,17]. The target occupies the lower, middle and upper slots five, three and five times respectively. There is no claim that three riders were recorded together or that the delays describe physical microphone positions.

The final streams are intra-frame grayscale FFV1 and 16-bit three-channel PCM with no identifying source tags. The files total 23,243,176 bytes. Only these two files enter the agent workspace.

## Constructive solution

[decode.py](../solution/decode.py) reads the final media without importing any authoring material. It measures local displacement between successive frames at the badge and three points on the ignition area. Differences suppress common camera movement. A running median, high-pass filter and local scale normalization limit the contribution of road motion.

Identify each set of delays from phase-normalized cross-correlations across all three pairs of channels. Use twice the lag on the outer pair. Avoid the weak transition band of the resampler. In each frequency bin a source contributes a column of complex phase factors with exponents proportional to +d, 0 and -d. Solve a regularized three-channel least-squares problem, then return the estimates to the original sample rate. Individual bins can be singular. The recovered waveforms need only preserve the engine trajectories. The decoder recovers all 39 delays. It compares each video with all three components of each candidate block and retains the best component when solving the assignment.

For a four-stroke, a cycle spans two crank revolutions. In short overlapping audio frames we test trial cycle rates by accumulating spectral evidence at integer harmonic orders. A smooth path with a restart penalty handles abrupt changes of rate. A sustained drop between two local running levels during an upshift gives an acoustic landmark at the crossing of the midpoint of those levels. Rebounds, gradual ramps and poorly supported changes are downweighted. The landmark can precede or follow the display refresh.

The crank component has twice the cycle frequency. Even above the camera Nyquist limit its varying phase leaves observable aliases. Integrate the estimated cycle frequency, double that phase and evaluate it at the midpoints of frame pairs. For a sinusoidal displacement, differencing samples introduces a factor proportional to sin(pi * crank_frequency / frame_rate). Retain its sign across folds. Intervals near a zero alias carry little information and get low weight. Correlate the signed complex reference against each displacement trace over overlapping tapered spans. Squared magnitude removes unknown local phase. Aggregate log power for each candidate lag. The relative channel weights favor horizontal motion and are shared across all pairs.

Search all 121 frame-spaced offsets from zero to 2.002 seconds, allowing a common 20 ms phase-tracking alignment correction. Average evidence across 32, 48 and 64 frame spans. The score for a pair is its smoothed peak above the mean of its lag profile. Maximize total score over bijections and read each selected peak location. Estimate events only in the selected interval, then add its offset so both fields use the audio clock. Extra audio can contain other gear changes. For example, the 2 to 3 transition at source frames 13828 to 13830 occurs approximately 0.60 s before video 4 starts. It is audible in the lead but falls outside the requested interval.

For each selected edge in turn, forbid it and re-optimize. The best alternative loses 0.10245 score units. Holding the pair fixed, the smallest gap to a different source is 0.11534. Across the correct pairs, the smallest difference between the peak and the best lag outside the allowed start interval is 0.07209. These are empirical gaps under this objective. Each of the three integration spans independently gives 13/13 pairings and a worst start deviation below 57 ms. Changing the lag smoothing radius from one frame to 0.5 or 1.5 preserves 13/13 and all starts within tolerance. A fresh permutation of both inputs gives identical results after reindexing. Reversing each video or scrambling frame order leaves zero correct matches in either case.

## Error budget

To calibrate localization, [offsets.py](offsets.py) draws six fresh leading sample counts per clip. The 26 interfering excerpts remain in place. Each test reconstructs the mix and re-estimates the delays and components. This isolates timing by holding the pairing and target delay identity fixed but searching every lag. A preliminary full-band correlation missed two delay sets. Restricting phase normalization to the well-supported audio band recovered every delay set. Across 78 recuts the median absolute error is 18.44 ms, the 95th percentile is 46.00 ms and the maximum is 54.50 ms. Adding a camera frame and half a grid step gives 79.53 ms. We allow 80 ms. The released inputs give a worst error of 56.25 ms when solving both pairing and localization. These recuts reuse the same visuals and do not constitute independent rides.

For a timing check within the same ride, use the other annotated upshifts whose brackets span at most two frame periods and whose surrounding 0.75 seconds on either side fit outside every target audio interval. The 18 intervals in [calibration.csv](calibration.csv) calibrate timing only. Eight of these windows overlap distractors. The other ten are disjoint from all 39 sources including their guards and give a maximum deviation of 55.97 ms. Across all 18 centered windows the nearest acoustic upshift landmark differs from the LCD midpoint by at most 124.09 ms. Add one frame for ambiguity in the LCD (16.69 ms), half the 10 ms acoustic sampling step and up to 1 ms for PTS rounding. The sum is below 147 ms. Rounding up to 150 ms leaves the shortest pair of successive increases, 900.9 ms apart, unambiguous. This is an empirical envelope on this recording.

On the task itself the nine absolute deviations have mean 49.73 ms, median 49.93 ms and maximum 90.43 ms. Moving every reference by one frame in the adverse direction still gives at most 107.11 ms. No perfect synchronization assumption is needed.

## Reproduction

Run from the task root using Python 3.11 and the pinned Dockerfile packages. Use an empty directory outside the repository for reconstruction. Only the first three commands need the original media. The rebuild also verifies the three file digests and creates display.png, with one row per upshift in answer order and source frame indices below the digits.

```sh
python authoring/build.py /path/to/master.webm /tmp/shift-rebuild
python authoring/calibrate.py /path/to/master.webm
python authoring/offsets.py /path/to/master.webm
python authoring/stability.py
python authoring/shortcut_audit.py .
python authoring/folded.py .
python authoring/regression.py
python authoring/replay.py
```

[Results](results.md) contains container checks and blind solver trials. The registry and the baseline catalog remain unchanged.
