# Review checks for the released task

Run the commands below from the task root with the packages in the Dockerfile. These checks live outside the agent image. The [recorded submissions](results.md#final-blind-runs) remain unchanged.

## What the video contributes

Run `python authoring/motion_control.py`. Use just one 2D displacement trace in all three slots of the decoder, with identical tracking, filtering, weights, audio and assignment. The relative trace subtracts the coordinate-wise median of three ignition-area flows from the badge flow. The median length of this difference over 219 steps ranges from 0.521 to 1.183 pixels across clips. This includes road motion and tracking noise.

| Visual input | Correct pairs | Also correct delay | Also within 80 ms of start |
| --- | ---: | ---: | ---: |
| Badge motion in the moving crop | 8 | 8 | 7 |
| Relative motion alone | 13 | 13 | 13 |

The first control misses videos 3, 4, 8, 9, 12 and 13 on the joint criterion. Relative motion survives stabilization even in video 8, the largest median excursion. This test stops at alignment. The full decoder must also recover the events.

## Removing the video

Run `python authoring/audio_only.py` from the task root. Pairing by index with zero delay, midpoint start and no events yields zero complete rows. A permutation seeded by the prompt and every JSON, CSV or TXT sidecar also yields zero. There are no such sidecars.

The audio test reads only engine.wav as media. It uses the reference source separator and engine tracker, scores 121 candidate starts for every source and predicts shifts in the chosen interval. It tests 18 features including window averages, boundary statistics and time-weighted shift scores. Maximizing or minimizing each feature and applying 12 fixed-rank, cyclic-order, absolute-delay or best-feature source rules gives 432 guesses. The test freezes all predictions before loading the answer key. None scores a complete row when pairing by index.

Granting the exact audio permutation at scoring time gives the most favorable possible reordering of each set of per-audio predictions. Even then the median is zero complete rows and the best is 3/13. The best delay and start hit counts are 9/13 and 4/13, respectively, with each maximum taken separately. These are upper bounds over row reorderings of these particular predictions, not over all audio algorithms.

## Source confusion in the high trial

Run `python authoring/placement.py`. For video 8 the best assignment uses audio 9. Forbidding that edge and reoptimizing the entire bijection costs 0.22414 score units. Within audio 9, the peak scores above each lag mean are 0.33698, 0.64110 and 0.32865 for delays -12, -4 and +11. The preferred source leads by 0.30412. Its peak at tick 36 (0.6006 s) beats the best lag outside the allowed start interval by 0.17505. These are differences under the reference objective, without a probabilistic interpretation.

High chose -12 at 1.991 s with an increase at 3.043 s. The routed source has delay -4 and starts at 0.62147917 s. The display shows only a decrease from 4 to 3 around source frame 2515. This source error alone fails the task even if all LCD timing tolerances are relaxed.

## Sensitivity to selection

Development used alignment evidence. In earlier pilots, a window was moved from source frame 14856 to 14879 and ultimately replaced with 2420 during LCD boundary review and the mono candidate at 16806 was removed after competing lag peaks. During three-source development a competing assignment led to exchanging the first distractor starts in blocks 6 and 12. All 39 excerpts, the delay slots, the targets and the LCD key stayed fixed in that exchange. The placement decision depended on decoder behavior. The controls below cannot establish selection independence.

Run `python authoring/placement.py --master /path/to/master.webm` with the [pinned original](README.md#source-and-independent-measurements). It verifies the master hash and reproduces the released PCM exactly, exchanges the two starts (2461441 and 16106368 at 48 kHz), then resamples, mixes, separates and solves again. The earlier placement exposes a real weakness of the original score. Videos 4 and 9 exchange partners.

For a post hoc comparison, normalize the smoothed score of each source over all videos and lags. Subtract a blend of its overall mean and its mean at the current lag, with weight alpha on the latter, then divide by the pooled standard deviation for that source. This controls for peaks common to several videos at the same lag. Only the assignment changes. Lag readout and event estimation use the original method. The script checks predictions with the submitted verifier after computing them.

| Score | Released complete rows | Earlier complete rows | Released swaps | Earlier swaps |
| --- | ---: | ---: | ---: | ---: |
| Original | 13 | 11 | 282 | 9 |
| Normalized, alpha 0 | 13 | 11 | 308 | 22 |
| Normalized, alpha 0.25, 0.5, 0.75 or 1 (each) | 13 | 13 | 306 | 306 |

The last two columns count exact 13-source assignments under all 312 single exchanges of distractor score vectors across distinct blocks (78 pairs of blocks times four choices). These exchanges hold the extracted scores fixed. Only the two placements in the first two columns are actual waveform reconstructions. The normalization was explored on this item after seeing the difficult pairing. It supplies a constructive solution for both placements and does not measure generalization.

## Checking the LCD brackets

Run `python authoring/lcd_audit.py . --sheet /tmp/edges.png` from the task root. The script matches each complete video interval to the unique center-channel source interval containing it, using display.csv and routing.json without segments.json, acoustic predictions or the decoder. It checks the result against the answer key and prints signed deviations for the recorded solver trials. The image is for local review only. Its 13 rows show frames 0, 1, 109, 110, 218 and 219 of each released clip at original crop size. The 78 inspected frames show no readable gear, face or source overlay. The badge remains visible during the large attitude changes in rows 5 and 8. This is a spot check.

For an independent visual reading, inspect display.png produced by build.py from the pinned master. Each row contains five consecutive original frames, contrast adjusted. The following observations are from AI-assisted inspection. They do not attest to human review.

| Video | Five-frame span | Change | Observation |
| ---: | --- | --- | --- |
| 4 | 13922-13926 | 3 to 4 | A trace of 3 remains at 13924. The new 4 persists. |
| 6 | 397-401 | 1 to 2 | Partial refresh at 399, stable 2 at 400 and 401. |
| 6 | 517-521 | 2 to 3 | Ambiguous lower left segment at 519, clear 3 by 520. |
| 7 | 9811-9815 | 3 to 4 | Mixed segments at 9813 between repeated 3 and 4. |
| 9 | 7295-7299 | 1 to 2 | Partial 2 at 7297, complete by 7298. |
| 9 | 7349-7353 | 2 to 3 | The digit changes during 7351. |
| 11 | 11963-11967 | 3 to 4 | Dim partial refresh at 11965. |
| 12 | 13391-13395 | 2 to 3 | Low contrast, two stable outer frames on either side. |
| 13 | 2076-2080 | 3 to 4 | Glare at 2077-2078. Compare 2076 and 2079-2080. |

Xhigh localized all thirteen sources and starts. The three failing LCD events were late. Giving each event an independent continuous timing adjustment of up to two frame periods in its favor produces these conservative lower bounds.

| Video and event | Channel 2 time (s) | Absolute error (ms) | Best with one frame (ms) | Best with two frames (ms) |
| --- | ---: | ---: | ---: | ---: |
| 6, first | 1.06985417 | 190.146 | 173.463 | 156.779 |
| 7, first | 2.09407083 | 205.929 | 189.246 | 172.562 |
| 12, first | 1.00207500 | 207.925 | 191.242 | 174.558 |

All three remain outside 150 ms. Some passing events are close to the boundary, including video 4 at 147.058 ms. Under adverse perturbation the partial count can change. High's largest error among matching event counts is 106.925 ms. Its failure in video 8 is a different source, a 1.370 s placement error and a spurious upshift. Moving LCD midpoints cannot rescue either trial. The reference solver's largest error of 90.425 ms remains below 124 ms even with two adverse frame periods.

## What was isolated

The API client ran on the host. It sent the instruction, tool contract and conversation to the inference endpoint with no search or external tool access. For each Python call the host started Bubblewrap with `--unshare-all --die-with-parent --new-session --clearenv --cap-drop ALL`. It mounted the Python interpreter, required system libraries and packages read-only, created private /dev, /proc and /tmp, and bound the run's writable directory at /workspace. The two input hashes were checked before the run and after execution. The workspace persisted across calls within a trial. No repository, source recording, credentials, solution or verifier was bound into it.

A separate preflight with the same launcher (SHA-256 `774ed17808e1ec444252d4a6b7b690b66c96cd400e36f395e4a25a43c9a0e370`) produced the following results.

| Probe inside Python | Result |
| --- | --- |
| Sorted initial /workspace listing | engine.wav, mount.avi |
| socket.if_nameindex() | [(1, 'lo')] |
| /proc/net/route data rows | 0 |
| /tests and /solution | Both absent |

The preflight checks the execution environment. The recorded network field describes the launcher configuration. There is no retrospective packet capture. [Replay](replay.py) verifies hashes and grades saved answers without requiring the API.

## Review limits

Both efforts solved most rows, with one run per setting. The binary failures depend on requiring all rows. Neither trial estimates a population pass rate. For attribution, compare the [Commons record](https://commons.wikimedia.org/wiki/File:Slovenia_Tour_-_Showing_off_(POV-RAW).webm), including its license review dated 24 February 2022, with [NOTICE](../NOTICE). The digit readings and license record still warrant human inspection.
