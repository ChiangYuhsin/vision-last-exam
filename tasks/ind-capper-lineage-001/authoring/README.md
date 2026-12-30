# Recovering a capper's exposure log

The physical question is which machine strokes contributed to a single integrated inspection image. Empty pockets advance, four nearly identical bottles traverse the same station, and the spindle repeatedly occupies nearly the same pose. A still of an engaged head cannot specify which cycle it came from. Camera jitter moves every exposure relative to the others.

## What is real and what is controlled

The original is [Capping machine in action.webm](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm), Work With Sounds / La Fonderie, CC BY 3.0. See [NOTICE](../NOTICE). [Multimodal Inference Bench, wyr-en-004](https://github.com/evolvent-ai/multimodal_inference_bench/tree/ce6644699bda7cbe33fa75ddfe307e1d60825b72/tasks/wyr-en-004) uses a masked clip to ask three occupancy questions. This task uses the [unmasked source](https://github.com/evolvent-ai/multimodal_inference_bench/blob/ce6644699bda7cbe33fa75ddfe307e1d60825b72/evidence/wyr-en-004/source.webm) and a new forward experiment. The original answers are not used.

- The first 512 frames are native, consecutive 25 Hz samples. The camera sees the head, rotating wheel, incoming bottles and exit lane. The crop has no visible faces or identifying overlays. Audio is removed. For each frame we keep rows 0–863, columns 400–1599, and average disjoint 3 by 3 luma blocks. Lossless H.264 stores this 400 by 288 raster. The encoded Y values define the replay stimulus, with no claim of radiometric calibration.
- The tap selections, translations and meter are a **simulation**. This is a replay of recorded images through a discrete optical and electronic model. No factory trigger log or physical lock-in sensor is claimed. A unit-sum binomial footprint integrates nearby light. Programmable gates route each flash into exactly one accumulation buffer. The angles are the weights of a digital demodulator applied to those buffers. Three-phase demodulation rejects the common component. Retaining just magnitude discards absolute phase and orientation. An 11-bit wrapping readout then discards the high bits. The [modulo camera principle](https://www.saikit.org/static/projects/modulo/index.html) motivates limited counter depth. Here the register acts after demodulation. These idealizations make the discrete forward map independently testable.
- Start frames are sampled without replacement before any reconstruction. The fixed seed 61496704 was chosen during development when independent jitter replaced fixed registration. It reproduces the same schedule and first positions in the separate-origin, common-origin and double-exposure variants. The second stream uses 31709, chosen when adding paired flashes. Both are arbitrary RNG initializers. The inter-trigger spacing assertion passed on this schedule without any rejection draws. Every event is retained. The authoring tests exercise the optimizer on one schedule and do not claim generalization to arbitrary machine films. The generator uses the source color planes to test outgoing cap traffic independently of the grayscale solver. The replay meter therefore determines exposure membership and the original film determines bottle identity. No inferred subframe timing or fractional pixel position is graded.

## Why two flashes

Each trigger splits one unit of exposure between adjacent 40 ms samples of the replay. The two pulses have unequal energies (5 and 3 units out of 8), giving them a direction in time. Each sees a separate stage position. Only their weighted sum reaches the tap. Two pairs on different taps can include the same video sample, as happens at frames 333 and 393. That sample can therefore appear at different positions in the same measurement. Locking a registration for an entire stroke would erase this distinction. Neither the pulses nor the displacements are measured factory faults.

The variable exposure was added after one-flash trials revealed that sparse phase recovery alone could identify every position. Earlier variants used a fixed position per tap, separated tap origins, then a shared origin with a narrow 12-bit readout. A narrow 11-bit test could not be decoded reliably. Extending the view to the star wheel restored sufficient evidence. The final experiment retains the wider 11-bit view and tests adjacent-frame motion. These changes were made to the whole camera model. No individual event was rejected or relabelled by solver success.

## Independent bottle evidence

The table uses half-open frame intervals. `build.py` excludes three additional start frames at each boundary, leaving at least two frames after the second flash. The red witness is the peak number of pixels with red exceeding both other channels by more than 65 in the exit window x = 655–794, y = 262–394, over up to 25 frames after each interval. Zero versus at least 2,876 gives a large gap around the count threshold of 500. Only frames 510 and 511 remain for the last exit check. Its zero alone cannot establish an empty stroke. All four bottles have already left the station, the queue is empty, and the median of 134.71 independently belongs to the empty group.

| Engaged interval | Exit cap pixels | Gray neck median | State |
| --- | ---: | ---: | --- |
| [38,67) | 0 | 129.31 | X |
| [94,121) | 0 | 134.81 | X |
| [150,179) | 2908 | 155.40 | A |
| [204,234) | 2911 | 150.68 | B |
| [259,288) | 2979 | 151.36 | C |
| [315,344) | 2876 | 149.39 | D |
| [371,399) | 0 | 130.17 | X |
| [426,453) | 0 | 131.42 | X |
| [482,510) | 0 | 134.71 | X |

The grayscale solver infers its own intervals from the lower skirt at rows 92–114 and columns 137–201. It splits the medians of the neck patch at rows 131–157 and columns 160–183 into two groups. Across seven-frame neighborhoods around the trigger starts, the highest empty reading is 135.5 and the lowest occupied reading is 149.3 (one decimal). Frame order supplies the four identities. The wheel moves in one direction with no overtaking.

## Reconstruction and ambiguity checks

With a, b, c in units of 1/2048 luma (256 for the footprint and 8 for exposure), the squared vector length is the integer

```
P = a² + b² + c² − ab − bc − ca
```

The pre-rollover count n satisfies `max(0,64n−32)² ≤ P < (64n+32)²`. This gives a test of rounding including ties. Each pixel records n modulo 2048. Of 45,056 pixels, 24,865 have rolled over at least once. The maximum is eight turns. The three tap lists can be permuted without affecting any measurement. The verifier treats all six permutations equally.

[recover.py](../solution/recover.py) uses only the delivered movie and meter. It separates temporal sums from cropping so it can differentiate all 147 shift and tap combinations without storing a dense movie for each. It starts with bounded continuous weights, estimating how many wraps are plausible for each nonnegative amplitude. Locations with less variation over time and translation constrain the initial fit. It alternates a smaller active fit and a search for additional candidates using the full gradient. The two recovered peaks in consecutive frames vote together with weights 5 and 3, with no frame reused inside a tap. Discrete replay must match **all 45,056 integers** with 36 distinct start frames covering 70 different video frames. There is no key, stored schedule, external model, precomputed basis, answer fallback or hidden calibration in the solver.

[audit.py](audit.py) reimplements the footprint as a direct 25-term sum and independently replays all pixels. It then replaces any one complete trigger record with each of 511 start times and 49² displacement pairs, holding all other records fixed. Even replacements that violate a timing constraint are included. All 36 × (511 × 49² − 1) = 44,168,760 alternatives are excluded by probing up to 96 pixels. All 432 exchanges of two records between different taps change at least 92 of those pixels. A differing probe excludes exact agreement on the whole image. These tests establish isolation under these edits. They are not an exhaustive proof over arbitrary simultaneous substitutions.

Even with the start times and grouping known, guessing 72 independent uniform displacements succeeds with probability 49⁻⁷², about 2.02 × 10⁻¹²². A single pair contributes to many pixels jointly with every other pair. This coupling persists if all bottle labels are given.

## Reproduction

Run from the task directory with the packages in [Dockerfile](../environment/Dockerfile). The generator additionally uses FFmpeg 7.0.2 with libx264. Supply the unmodified WebM whose digest is checked in [build.py](build.py). Use an empty destination outside the task. The generator is unnecessary during evaluation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 authoring/build.py "$SOURCE" "$NEW_DIR"
cmp "$NEW_DIR/tests/gt.json" tests/gt.json
cmp "$NEW_DIR/environment/assets/meter.png" environment/assets/meter.png
cmp "$NEW_DIR/environment/assets/line.mp4" environment/assets/line.mp4
python3 authoring/audit.py
python3 authoring/check.py
python3 authoring/shallow.py
python3 authoring/naive.py
python3 authoring/stability.py
```

Container hashes depend on the encoder build. The pinned source check, independent decoded replay, exposure log and verifier operate on the samples. [Harbor results](harbor.json) bind the scored files to both trials per agent. [Blind evaluations](blind.json) record the independent coding attempts and development variants.

## Controls on the submitted media

The movie is encoded before schedule generation. The PNG has only one plane and no ancillary tags. The MP4 contains one full-range 8-bit video stream with a regular 25 Hz time base, no audio or source tags. The file names, dimensions and encoding settings are independent of the draws. A text-only or header-only agent has no individual exposure records.

| Start-frame selection | Start frames in the true set, ignoring tap and positions |
| --- | ---: |
| Uniform grid | 0/36 |
| Largest video packets | 0/36 |
| Highest mean / highest contrast | 2/36 and 3/36 |
| Largest consecutive / first-frame differences | 0/36 and 0/36 |
| Single-image residual correlation | 0/36 |
| Periodic least squares | 6/36 |

The last baseline takes the same inferred stroke intervals, optimizes the full dictionary under a periodic loss, and pairs adjacent peaks. It recovers **0/36** complete geometries. It changes several factors together, including loss, weighting, mass penalty and refinement. The comparison cannot isolate the effect of any one change.

The packaged initialization and four additional seeds (0–3) reproduce the entire meter and all 36 records up to tap permutation. A fresh build reproduced the source-derived media and key byte for byte. Six legal permutations passed and 32 additional malformed or wrong predictions scored zero in check.py. A separate container with networking disabled and only the two input files in its initial workspace reproduced the whole log. See blind.json for coding-agent performance. Development trials on other observation models are kept separate.
