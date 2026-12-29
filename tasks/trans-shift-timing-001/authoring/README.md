# A vibration trace in a three-source recording

The badge on the instrument housing and the metal around the ignition move slightly differently as the engine runs. No shaft or gear digit is visible. The engine recordings have three simultaneous sources with overlapping delay measurements. Recovering which one drove a particular vibration requires both modalities. [Results](results.md) gives the controls, container checks and blind solver trials.

## What changed and what was selected

We restored the **entire 14-clip video from the equal-length pilot**, including the formerly excluded interval starting at frame 16806. The video bytes, [display ledger](display.csv) and [crop coordinates](crops.txt) match that pilot. All 14 require both delay components. No old answer file is valid for this revision.

The pilot footage was curated on this ride. We looked for readable full-view transitions, trackable structure and strong vibration evidence, including a phase-coherence measure. A glare-affected candidate moved from 14856 to 14879 and was replaced with 2420 during LCD review. Later, competing alignment peaks led to excluding 16806 in a mono trial. The first three-source version also exchanged two distractor placements in response to a competing match. Neither the exclusion nor that placement is retained.

[plan.py](plan.py) generates the new audio order, all lead lengths, interfering excerpts, source slots and delays from the fixed inventory, sample count and seed 453. It has no access to predictions or alignment scores. The new mixes and key were fixed before fitting the new decoder. We changed the decoder when it failed, keeping the inputs, labels and tolerances fixed. This removes the two known solver-dependent edits. Earlier curation and tuning on the same ride limit generalization claims.

### Historical screening metric

The early survey used the **known synchronization of the uncut original**. For each candidate transition it examined overlapping 216-frame neighborhoods. It projected normalized housing motion onto a crank reference from the concurrent original audio over 36 and 60 frames. It averaged the weighted log power at 0, 30 and 60 ms phase corrections. The rank also penalized missing landmark tracks and large jumps. Thus the survey favored measurable vibration. It used neither a competition between possible pairings nor the error of a predicted start, delay or event time as its numerical score. Subsequent pilot decisions did use competing matches as described above.

For scale, the stored survey covered 25,200 flow steps. Recomputing ranks on all 24,985 overlapping 216-frame neighborhoods puts the 14 retained starts between the 73rd and 100th percentiles. The restored window at 16806 is at the 76th percentile. The replacement at 2420 ranks lower than both glare candidates. This historical diagnostic is descriptive. The release rebuild starts from the published inventory and coordinates, without ranking or dropping any input.

## Source and independent measurements

The [Commons master](https://commons.wikimedia.org/wiki/File:Slovenia_Tour_-_Showing_off_(POV-RAW).webm) by dertypmitdermt is 549201874 bytes. The license, attribution and edits are in [NOTICE](../NOTICE). Use the [original WebM](https://upload.wikimedia.org/wikipedia/commons/8/80/Slovenia_Tour_-_Showing_off_%28POV-RAW%29.webm), SHA-256 `e8329d1ed244e550739196dafb70541d5df7a9808881aa835a0202239d103365`. Smaller transcodes change the visual signal.

1. Identify each clip by its first zero-based source frame k. [segments.json](segments.json) records independently shuffled orders and the leading sample counts. Nominal video PTS is 0.007 + k * 1001 / 60000 seconds. Decoded audio starts at zero. Round that PTS to the nearest audio sample, subtract the recorded lead L and take 272272 samples. The video spans 176176 samples. Its start is L / 48000 seconds in the audio block, to sample precision. The target recording is uninterrupted. The lead is expressed at the 48 kHz source rate before mixing. No two audio blocks overlap. The leads were randomly drawn in integer sample units within the available padding, without locking them to the frame grid.

2. The full instrument LCD gives actual gear readings. [display.csv](display.csv) records the sequence, both directions of change and visibility notes for every interval. Direct inspection of the original display gives nine increases and ten decreases. Seven clips have no increase. All increases have a two-frame bracket from an old digit to a new digit with a mixed or ambiguous LCD refresh between them. Use the midpoint in frame time relative to the first video frame and add L / 48000 to obtain the time in the audio block. This measures the indication on the LCD. The instant of clutch engagement is unknown. The annotations are frame readings made during AI-assisted review. The rebuild generates a sheet of all nine transitions for independent human checking, including glare at frame 2077 and a partial old digit at 13924.

[lcd_audit.py](lcd_audit.py) independently finds the unique routed sample interval containing each complete video and checks all times using rational arithmetic. [read_lcd.py](read_lcd.py) checks all 3,080 frames against geometric seven-segment templates using only the source video and crop locations. It recovers all 14 gear paths and all 19 changes with a maximum discrepancy of 25.025 ms across four regularization settings. See [the LCD report](lcd_report.md) for failures at the extremes.

## Constructing the observations

Each row of crops.txt describes one frame, in release order. The first two numbers place a 448 by 320 luma tile around the instrument landmark at tile coordinate (224,192). The other two give the subpixel center of the circular badge within that tile. We followed a template using normalized correlation, interpolated unreliable detections and smoothed the centers with a Gaussian of standard deviation 1.45 frames. The stored coordinates freeze the crop independently of template matching implementations.

The moving 128 by 120 crop retains relative motion between the badge and the metal components above it. A fixed mask removes the lower corners. There is a single affine luma adjustment per video. There is no video speed change or added vibration.

The 42 source intervals in [routing.json](routing.json) are disjoint even with their 96-sample guards. Each entry specifies the channel-2 start at 48 kHz and a pair [a,b] in 24 kHz samples. Downmix to mono, low-pass resample, subtract the mean and normalize RMS. At sample n, accumulate each waveform at n-a, n and n-b respectively. Guard samples avoid circular wrap or zero padding. One final gain per block keeps the pooled channel RMS near 3100 PCM units.

The idealized delays fit a right-angle array with two baselines of 18 samples of propagation time. Every pair satisfies a squared plus b squared at most 324. Two of the three directions share one projection in each block. The other baseline and the outer-channel differences remain separated. These are **controlled digital mixtures** of separate moments on one ride. The delays are exact routing records. They do not describe physical locations of three riders. The image contains only lossless FFV1 grayscale video and three-channel signed 16-bit PCM in the workspace, 25,101,094 bytes combined.

## Constructive solution

[decode.py](../solution/decode.py) reads only the released video and audio.

1. Estimate phase-normalized correlations of 4096-sample overlapping audio windows on the three baselines. The peaks for a single direction must agree at a, b and b-a. Score triples of compatible directions jointly. A shared peak is legitimate evidence for two sources. Regularized complex least squares in each Fourier bin separates the sources using the recovered phase shifts. Some individual bins can be singular. All 42 delay pairs are recovered.
2. For a four-stroke, a cycle spans two crank revolutions. In short overlapping audio frames we test trial cycle rates by accumulating spectral evidence at integer harmonic orders. A smooth path with a restart penalty handles abrupt changes of rate. A sustained drop between two local running levels during an upshift gives an acoustic landmark at the crossing of the midpoint of those levels. Rebounds, gradual ramps and poorly supported changes are downweighted. The landmark can precede or follow the display refresh.
3. Measure displacement of the badge and three points on the ignition by local optical flow on successive frames. For the engine reference, twice the integrated cycle rate gives crank phase. Demodulate the actual audio near that changing tone, low-pass its complex envelope with a 45 ms Gaussian and add its residual phase. This second clock captures deviations from the smoothed harmonic estimate.
4. Sample both phase trajectories at camera frame-pair midpoints. Differencing positions introduces a signed sine factor that changes sign across alias folds. Correlate with displacement over overlapping spans of 32, 48, 64 and 96 frames. Weight near-zero aliases weakly and average log power. Search 121 frame-spaced lags with a common 20 ms phase alignment correction.
5. Use relative horizontal motion and both clocks for identity, subtracting a blend of the source-wide and per-lag background responses. Maximize summed evidence over bijections after selecting the best source per candidate pair. For timing, use both axes and the measured clock. Apply event detection to the selected interval only and restore the channel-2 time origin.

## Why clip 4 matters

Source frame 16806 follows a 3 to 4 transition at 16799.5 by 108.44 ms. A 4 to 3 change follows inside the clip. The extra audio includes the earlier upshift. Event membership uses the recorded video interval before any timing tolerance applies. The correct list is empty.

The earlier integrated-phase method gave a competing peak about 140 ms early even on the correct source. In mix 10 the new identity scores are 0.42804, 0.68862 and 0.58899 for [-14,-5], [3,-14] and [3,2]. The last two have identical channel-1 delays. The selected start differs from the key by 25.90 ms. A single relative-motion trace still misses this start in [the ablation](motion_control.py).

[Membership](membership.py) grants source identity and tests five starts per clip, at offsets of -80, -40, 0, 40 and 80 ms from truth clipped to the permitted range. Detecting events on the entire recording first and then filtering by interval gives the correct counts and times in 70/70 cases. Cropping the waveform first also gives 70/70. In clip 4 the nearest preceding acoustic landmark is 120.11 ms before the start. Thus its exclusion does not rely on the event detector ignoring edges.

## Error budget and sensitivity

Across the distributed observations the smallest loss from forbidding a chosen pair and optimizing the whole assignment again is 0.11724. The smallest gap to another source in a matched block is 0.06825. The smallest gap to a lag outside tolerance is 0.03305. These are margins under this decoder. Smoothing widths of 1, 1.25, 1.5, 1.75 and 2 frames recover all 14 assignments, delays and starts within tolerance. Individual integration spans alone give 12, 14, 10 and 11 pairings respectively. The decoder uses their average.

[Offsets](offsets.py) draws six new sample leads per video. For this localization check the pairing and source identity are given, the mixture and separation are recomputed, and all lags are searched. All 84 delay sets were recovered. Median, 95th percentile and maximum absolute start errors were 20.53, 64.80 and 75.25 ms. The existing 80 ms tolerance covers this empirical range. With the identities fixed, [varying the phase correction](phase_offset.py) across 0, 10, 20, 30 and 40 ms gives 14, 14, 14, 14 and 13 acceptable starts on the release. On the release the worst error is 59.50 ms.

[Calibration](calibrate.py) uses the pre-existing 18 other upshift brackets. The window centered at 16739-16741 overlaps a restored target and is excluded by the disjointness test. Of the remaining 17, nine are disjoint from every source and guard. In both sets the largest absolute difference between a nearby acoustic landmark and the LCD midpoint is 124.09 ms. One frame for LCD ambiguity, half the 10 ms audio step and 1 ms of timestamp rounding bring the estimate below 147 ms. The 150 ms event tolerance covers that range. On the release the nine errors have mean 49.72 ms and maximum 90.56 ms. Even adding two adverse frame periods gives under 124 ms.

[Remix](remix.py) holds all target excerpts, leads and delay slots fixed and rotates all 28 interfering recordings by 2, 7 or 14 slots. It rebuilds the actual PCM and runs the full solution with the same key. Results are 14/14, 14/14 and 12/14 complete rows. Rotation 7 has one imperfect distractor delay set. Rotation 14 misses videos 4 and 13 despite recovering every delay set. This stress test illustrates sensitivity to the other recordings in the mixture.

## Reproduction

Run from the task root with Python 3.11 and the Dockerfile packages. The first five checks need the pinned source file. Give build.py an unused output directory. It verifies both input digests, the answer key and the review figure.

```sh
python authoring/build.py /path/to/master.webm /tmp/shift-rebuild
python authoring/read_lcd.py /path/to/master.webm
python authoring/calibrate.py /path/to/master.webm
python authoring/offsets.py /path/to/master.webm
python authoring/remix.py /path/to/master.webm
python authoring/lcd_audit.py . --sheet /tmp/edges.png
python authoring/stability.py
python authoring/motion_control.py
python authoring/membership.py
python authoring/phase_offset.py
python authoring/hilbert.py
python authoring/audio_only.py
python authoring/shortcut_audit.py .
python authoring/folded.py .
python authoring/regression.py
python authoring/boundaries.py .
python authoring/replay.py
```
