# Recovering the partial plate scan

The question behind [MIB 20](https://github.com/evolvent-ai/multimodal_inference_bench/tree/main/tasks/wyr-impact-sounds-001) is what was struck after the picture stopped showing the contact. Its two demonstrations distinguished a cup and a keyboard. Here the recording drives several locations on one plate at once. The visual calibration identifies the physical array. The audio test records carry the hidden loads. We reused the original recording ID, with all thirteen annotated hits. No MIB answer, edited observation, code or prompt is distributed.

This is a **controlled reciprocal replay**. No claim is made that a microphone observed the simulated contacts. The hand, instrument operator and any bystanders are absent. Video frames contain only calibrated scientific maps. The strongest reason to review this as a vision task is that deleting the maps leaves an exact symmetry under permuting the sixteen contact pairs. Deleting the test signals leaves the scan unchanged for every load sequence.

## Source and intervention

- [Li et al., Mendeley Data V3](https://doi.org/10.17632/snd9j7y5hn.3) provide complex out-of-plane displacement measurements on a suspended steel plate under a point drive. A Polytec PSV-400 sampled the 53 by 55 grid. We use bins 17 through 640 inclusive on the published 3.125 Hz grid. The ordinate is reversed so high Y is at the top. One pixel is exactly one scan site.
- [Owens et al., Greatest Hits](https://andrewowens.com/vis/) provide the [denoised recording and event labels](knocks.md). Each window begins 80 ms before a labelled hit. We resample to 16 kHz, taper both ends for 10 ms and restrict the periodic signal to the measured bins. These sound pressures serve as electronic drive waveforms. They are not force measurements. Source hits cycle in original order, independently of the load assignment.
- Both sources are CC BY 4.0. See [NOTICE](../NOTICE). A simulated linear network equalizes each measured field by a common scalar to unit spatial RMS, with a fixed, reciprocal 0–4 ms delay at each terminal. This models unsynchronized path lengths and changes the nearly standing-wave regime. The same delayed transfer is used on transmit and receive. Bidirectional equality is a condition of this digital experiment. No raw displacement is interpreted as an absolute compliance.
- Each test superposes equal and opposite drives at the two ends of each pair. The calibration plays four unit sinusoids and reports differential RMS. We vary the readout gain independently in each map. Neither sensor delays nor map gains depend on test labels. A 53 by 55 lossless FFV1 frame stores native 16-bit codes. The two PCM channels are signed 32-bit. No source metadata is carried forward. The timing fields and generic muxer identifiers are common to the entire stream.
- [rebuild.py](rebuild.py) writes the key from the experimental design before synthesizing either stream. The 15 nonconstant orthogonal contrasts each serve once at weight two and once at weight one. All four sign combinations per adjacent pair give the prescribed marginal counts and second moments. Trial order and port order are randomized. Each band uses the first thirteen entries of an independent permutation. No load or frequency group was filtered by decoder error. The previous full schedule made a global sum over all frequencies observable. We kept its first thirteen sweeps and the complete audio. This removes that identity without changing any of the retained readings.

## Media-only recovery

The [oracle](../solution/solve.py) receives just the question's movie. Its numerical search thresholds are internal, not scoring tolerances.

1. A four-tone motion has eight real quadratures. A period RMS difference is the Euclidean distance between two such vectors divided by the square root of two. Each 4 by 4 neighborhood has all 120 distances, but their 24 direction scales are unknown. Double-centering squared distances yields a positive semidefinite Gram matrix of rank at most eight. Fit the common inverse squared gains on a fixed lattice of 88 neighborhoods by minimizing the components in the local null spaces.
2. Sum the local projectors orthogonal to the reconstructed coordinate and constant columns over all 2,600 neighborhoods. The low end of this sparse operator gives a global affine embedding. A symmetric metric fit and a Cholesky factor fix its shape. Translation cancels within each opposed pair. Spatial normalization can ignore the missing mean because all subsequent comparisons divide out the per-scan scale. The remaining unknown rotation or reflection in eight dimensions cancels in pair-space inner products.
3. Divide the complex channel spectra for each record. Stack real and imaginary parts horizontally. If X contains the settings, the resulting matrix is a row-scaled version of X times the unknown transfer. The stated balance implies XᵀX = 80 I + 130 J, with J all ones. Every row sums to 24 and has squared norm 56. Its column-space projector therefore has constant diagonal 16/60 before recording gains. Iteratively balance those diagonal entries. Whitening the known second moment recovers the tone responses up to one orthogonal basis change and a common scale. The all-ones axis is known in both bases.
4. Each visual pair Gram must agree with a sum of four rank-at-most-two acoustic Grams after rotation and trace normalization. There are 592,240,896 possible quartets per scan. Project onto the common axis, split the four bands into two pairs and search sorted pair sums. Compare the next projected moment and squared matrix norm before checking the eigenvalues of surviving candidates. Every scan participates. The recovered subsets do not have to cover the 624 tones.
5. Repeated action of each normalized Gram on the common axis generates corresponding vectors. Orthogonal Procrustes aligns them. Undoing the whitening gives continuous settings. Sort each row into its four specified classes. No stored settings, source matrices, random seeds or answer feedback are used.

## Physical checks

[certificate.log](certificate.log) records all thirteen searches. The minimum stress eigenvalue ratio at modes 10 and 9 is above 618. The largest winner residual is below 0.000264, while the smallest runner-up among screened quartets exceeds 0.0072. The maximum continuous setting error is 0.00452 or less against one-unit steps. The minimum reconstructed gap between adjacent classes is above 0.993. The singular bases need not be unique. The queried loads and frequencies are discrete.

[certificate.py](certificate.py) also checks uniqueness for the actual calibrated apparatus, independently of those search filters. It reads the original field and applies the known simulated terminal delays (seed 47119023) only after completing the blind decode. It never regenerates the contact table or tone schedule.

- Stack the real and imaginary transfer matrices of the opposed ports. This map has rank 16 and condition number 1.708. Even allowing a channel gain, the common norm and nonnegative settings resolve scale. Each 5,120-sample DFT bin has at most 2,560 units of PCM rounding error. The code allows an extra unit, bounds the response by Cauchy–Schwarz and the unknown gain correction by Parseval, and propagates the ratio error through the pseudoinverse. The worst setting error from rounding is below 0.000361 in original force units.
- For the first offset only, construct the 2,860 by 624 dictionary of measured single-tone differential powers. It has full column rank. Apply its left inverse to the squared decoded amplitudes in each scan. A valid source gives four positive coefficients at one common squared gain. Propagating half a grayscale step through the inverse logarithm, square and absolute left inverse leaves a minimum gap above 0.304 between those coefficients and every alternative. The instrument check recovers every tone and every setting without using the schedule seed.
- These are error bounds for the stated finite replay and measured transfer. They do not certify uniqueness across hypothetical different plates. [transfer.py](transfer.py) separately changes path delays, schedules, record and port permutations for three fresh trials. All recovered 960 settings and 52 tone numbers without decoder changes. See [transfer.log](transfer.log).

## Reproduction

Use Python 3.11 and the package versions in the Dockerfile. For exact container bytes we used FFmpeg 7.0.2 static. Obtain Data_steel_plate.mat from the linked V3 record and the WAV via [knocks.md](knocks.md). Source SHA-256 checks are mandatory in the builder. From this task directory, with PLATE and WAV pointing to those files, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
python authoring/rebuild.py "$PLATE" "$WAV" "$out"
cmp "$out/scan.mkv" environment/assets/scan.mkv
cmp "$out/gt.json" tests/gt.json
VLE_WORKSPACE_DIR="$out" bash solution/solve.sh
VLE_WORKSPACE_DIR="$out" VLE_LOG_DIR="$out/log" bash tests/test.sh
python authoring/certificate.py "$PLATE"
python authoring/transfer.py "$PLATE" "$WAV"
python authoring/controls.py .
python authoring/test_verifier.py
```

## Adversarial checks

[54 controls](controls.log) scored zero complete rows of either kind. These include text, file and packet features, endpoint images, RMS, zero crossings, amplitude regression, signed approximations and a balanced audio-only factorization. The best total was 266 of 1,012. The audio-only factor satisfies the design but labels only 224 of 960 entries correctly. No control recovered more than one tone. A uniform guess of the four ordered samples without replacement has probability (143!/156!)⁴, about 7.08 × 10⁻¹¹⁴, even before settings are considered. We do not treat balanced rows as independent trials.

See [runs.json](runs.json) for the exact media and instruction digests, sandbox protocol, stops and outcomes. The external API orchestrator sent the instruction, then the outputs of model-written Python including requested images. The Python process had the movie in a network-isolated workspace. It could analyze both PCM channels. The service did not receive raw audio playback or built-in video tools. No grading feedback was provided. Each attempt is a single sample. The provider's response identifies the model. No claim of a population success rate follows from these runs.
