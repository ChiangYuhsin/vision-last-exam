# Evidence on the distributed files

## Controls

The answer includes a permutation of 13 elements. Even with perfect knowledge of timing, a uniform permutation succeeds with probability 1/13! (about 1.61e-10). This bound applies to uniform guessing. Pairing by index gets one pair. Predicting the middle of every audio search interval with that strategy gets no starts within tolerance on that pair.

Video duration is 47.714333 s. Audio duration is 73.740333 s. The 13 pooled three-channel audio block RMS levels range from 3100.000 to 3100.001 PCM units to three decimals. Masked video block means span 81.805 to 81.867 and standard deviations span 43.084 to 43.181. Environmental noise and the varying engine signal are retained. FFV1 packet lengths vary with scene content.

Each attack uses a single channel at a time without separating the mixture. Both search 121 possible starts for every pair and commit predictions before opening the key. These are necessary conditions only. Neither predicts delays or upshifts. The following results use the center channel. The maxima can come from different probes.

| Method | Variants including ensembles | Median pairs | Best pairs | Best pairs with correct starts |
| --- | ---: | ---: | ---: | ---: |
| [Shallow features](shortcut_audit.py) | 3063 | 1 | 6 | 3 |
| [Folded magnitude spectra](folded.py) | 435 | 1 | 5 | 2 |

The first battery combines 17 video features, nine acoustic features, ten summaries, both signs and three ensembles. Features include first and last observations, packet size, PCM bytes, intensity, frame changes, unsigned motion, zero crossings, RMS, peaks and spectral bands. The second folds audio spectra into the camera band. Comparing each maximum joint score to 2000 random reassignments gives upper-tail probabilities of 0.2314 and 0.5662, respectively. Separate runs on each outer channel with `--channel 1` or `--channel 3` gave at most three and two joint matches, respectively. No tested shortcut solves the alignment problem. This evidence does not exclude untested methods.

## Engineering checks

Against main e4934ef41ba1b04dbfa04913a65ad00a2afb2e10, the task and PR-scope validators each passed with zero warnings. All 122 registry entries are frozen. A full rebuild using the Commons upload reproduces both assets and tests/gt.json byte for byte. See [harbor.json](harbor.json) for hashes, per-job measurements and the Harbor command.

| Agent | Run 1 | Run 2 | Errors | Retries |
| --- | ---: | ---: | ---: | ---: |
| oracle | 1.0 | 1.0 | 0 | 0 |
| nop | 0.0 | 0.0 | 0 | 0 |

Harbor 0.31.0 used rootless Docker 29.1.3 and Compose v2.40.3 on a remote Linux host. The host lacks a delegated CPU controller, so the runs use `--cpus ignore`. Harbor logged a skipped OS check when inspecting the temporary image name. A separate build of the same Dockerfile was inspected as linux/amd64. With networking disabled it reported Python 3.11.18 and exactly the two declared input files in /workspace. No tests, solution or previous answer were present. Harbor also logged an optional download failure for the missing answer on both nop runs. The verifier correctly produced zero and wrote a report. Reports were byte identical across repeats of the same agent. A separate docker run with networking disabled and read-only solution and test mounts scored one, with the same report SHA-256 as the two Harbor oracle runs.

The repository robustness checker ran in a network-disabled container with both strict options for NaN and duplicate keys. All seven probes passed. [regression.py](regression.py) exercised 368 cases through the shell entry point, including missing files, oversized input, invalid UTF-8, nested duplicate keys, wrong numeric types, near-boundary decimals, malformed lists and every transposition of a valid permutation.

## Blind API protocol

OpenLux served gpt-6.3-astra. The requested effort was high or xhigh, with a fresh conversation for each. Inference ran over the API. Model-written Python ran in an isolated offline Linux namespace with one CPU, 4 GiB, no network and no access to the reference, verifier, original source or repository. The initial directory contained only the two hash-checked assets. Each model received the unmodified instruction and a tool contract. It could request Python execution and inspect up to two images per turn. There was no web tool or grading feedback. The limits were 32 Python turns, 600 seconds per execution and 7200 seconds overall. This is an external coding-agent self-test, separate from the Harbor oracle and nop runs.

During development an ambiguous LCD boundary led to cancellation of two preliminary conversations before scoring. In the subsequent equal-length pilot both efforts solved all 14 rows with reward one, each using 31 Python rounds. We retained the timing task and required independent recovery of video placement within longer native audio excerpts. We dropped one temporally ambiguous clip and reshuffled the inputs. Xhigh still passed all 13 rows on this mono version using 32 Python turns. We stopped the unfinished high pilot when that candidate was superseded and did not score it. The final task mixes three real ride segments per block and requires the signed delay of the matching source. The trials below used new conversations and only the revised assets. The sample cannot establish a population pass rate below 20 percent.

## Final blind runs

| Effort | Python turns | Images | Pairs | Pairs with correct delay | Pairs with correct start | Complete rows | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| high | 32 | 19 | 13 | 12 | 12 | 12/13 | 0 |
| xhigh | 32 | 22 | 13 | 13 | 13 | 10/13 | 0 |

Both runs wrote valid files before the turn limit. The saved files were scored without repair. High paired video 8 with the correct mix but missed its delay by eight samples and its start by 1.3695 s. It reported an upshift in a downshift-only interval. Xhigh found every source, start and event count. Its first upshift in video 6 and the upshifts in videos 7 and 12 missed the LCD midpoints by 190.15, 205.93 and 207.93 ms. These misses exceed the tolerance even if each reference is moved one frame in the solver's favor.

The observed binary result is 0/1 at each effort. The partial scores are much higher. These two trials do not establish that the model cannot solve the task. Both runs exhausted their Python turn budgets. API transport retries did not receive grading feedback. High had four Python errors, one process exit 137 and one 600 s command timeout. Xhigh had four Python errors. Both continued and completed valid submissions. Only the submitted answers determine the binary outcomes.

[blind/runs.json](blind/runs.json) contains the exact tool contract, requested effort, response model, input digests, timing and execution counts. Each subdirectory includes the answer, report and reward. Run `python authoring/replay.py` to verify the media and runtime hashes, regrade both files and compare reports.
