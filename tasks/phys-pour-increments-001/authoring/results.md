## Blind model trials and matched pilot

The pilot used the same source windows, optical calibration, optical
reference, solution for estimating the two levels, and grading tolerance.
It had known endpoints and no rate error or channel inversion. It is
excluded from the released version's scores. In the pilot both efforts
underestimated q03 and overestimated q10. For q03 the five strip changes
span roughly 205 to 216 mL. For q10 they span 37 to 72 mL. This second
case is particularly sensitive to strip choice. The full-video consensus
is 51.76 mL and the second reading is 58.7 mL. No sample or tolerance
was changed on the basis of these predictions.

One attempt per effort on each version. Both versions used fresh
conversations, identical Python sandbox and round budgets, and the same
model ID returned by the provider. The proportional hit count is a
diagnostic. Only twelve simultaneous hits pass the task. These paired
single runs cannot establish a population pass rate or isolate a causal
effect of the array change.

| Version | Effort | Hits | Reward | Mean error (mL) | Max error (mL) | Python rounds | Viewed images |
|---|---|---:|---:|---:|---:|---:|---:|
| Pilot | high | 10/12 | 0 | 9.400 | 24.040 | 32 | 24 |
| Pilot | xhigh | 9/12 | 0 | 12.030 | 24.540 | 32 | 35 |
| Release | high | 11/12 | 0 | 10.592 | 27.540 | 31 | 30 |
| Release | xhigh | 7/12 | 0 | 19.293 | 50.430 | 32 | 42 |

### Release errors by observation

Nominal mL. Signed errors are prediction minus target. The second optical check is excluded from grading.

| Pour | Optical target | Second reading | Oracle error | High error | XHigh error |
|---|---:|---:|---:|---:|---:|
| q00 | 168.52 | 167.08 | +1.92 | -11.92 | -28.12 |
| q01 | 222.72 | 217.20 | -11.75 | -3.42 | +0.58 |
| q02 | 128.49 | 129.33 | +9.10 | +0.31 | -9.99 |
| q03 | 211.54 | 205.23 | -10.13 | -16.44 | -36.04 |
| q04 | 251.86 | 258.99 | -3.07 | -16.26 | -35.16 |
| q05 | 141.96 | 146.01 | +0.07 | -1.26 | -15.56 |
| q06 | 57.95 | 53.09 | +4.07 | +2.75 | -4.85 |
| q07 | 90.76 | 94.15 | -7.83 | -5.46 | +4.84 |
| q08 | 97.87 | 101.54 | -5.23 | +13.33 | +50.43 |
| q09 | 264.02 | 275.51 | +4.65 | +17.38 | +3.48 |
| q10 | 51.76 | 58.70 | +11.90 | +27.54 | +25.84 |
| q11 | 182.77 | 181.73 | -0.15 | +11.03 | +16.63 |

Replay the two release trials with `python authoring/replay.py`. The pilot does not use the release input hashes.

### Sensitivity of the decision

High missed q10 by 27.54 mL. XHigh missed q00, q03, q04, q08 and
q10. The high run had one more hit than its pilot and the xhigh run
had two fewer. Neither result demonstrates a diagnostic accuracy below
20%. The xhigh run ended at the execution limit with a valid saved file.

For a post-hoc check only, replace both reference endpoints with the
second reading. The oracle still hits 12/12 (maximum deviation 11.224 mL
rounded), high hits 10/12 and xhigh hits 6/12. In particular the q10
miss persists at 20.60 and 18.90 mL respectively. Alternatively take
the median of the five per-strip differences instead of the difference
of the endpoint medians. Hit counts remain 12, 11 and 7. Neither check
changes the verifier. The xhigh miss on q10 alone is marginal under
the second reading. Its other misses independently prevent a pass.
