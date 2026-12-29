# Evaluation on the resampled instance

## Blind trials

Each trial used the submitted instruction verbatim and began with
only the released media. OpenLux handled online model inference.
Python ran offline in a separate bubblewrap namespace with one CPU,
4 GiB memory, Python 3.11, NumPy, SciPy, Pillow and PyAV. The workspace
persisted across up to 32 Python rounds. Each round had a 600 second
limit within a 7200 second total wall clock including model calls.
The agent could return images to its own context. It received no web
tools, examples, answer feedback, hidden labels or reference code.
The requested effort and the returned model ID are recorded by the
client. The provider's internal routing and compute cannot be verified.

| GPT-6.3 Astra | Python rounds | Images viewed | Format valid | Complete runs | Positions | Reward |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| high | 31 | 20 | True | 2/3 | 28/30 | 0 |
| xhigh | 32 | 24 | True | 3/3 | 30/30 | 1 |

These are individual observations. Neither effort has enough trials
to estimate a pass rate. See `blind/runs.json` for the stop conditions,
hashes and Python exit counts. Run `python authoring/replay.py` from
the task directory to check hashes and regrade the submissions.
Transcripts and execution scratch are excluded.

High exchanged vessels 1 and 2 at stations 5 and 8 of the third run.
All global vessel counts still agree. This is a localization error
that the count constraint alone cannot resolve. XHigh left the exact
answer after using all 32 Python rounds. Its work included visual
calibration, orthogonal optimization and time-frequency analysis.
The recorded TLS interruption was retried in the same trial.
We retain this solved instance because the independent selection and
the catalog permutation test let reviewers distinguish cross-modal
recovery from shortcuts. A successful XHigh solution shows the limits
of the difficulty claim.

The earlier spectrally selected allocation scored 3/30 at both
efforts. Those predictions belong to different inputs. The revised
assignment uses only the pinned metadata. The independent readout,
balanced readout, perturbations, blind source separation and catalog
counterfactual are documented in [README.md](README.md).

A separate coding agent given only the instruction submitted a
format-valid 4/30 with no complete run and reward zero. Its prediction
and report are in `no_media.json`. The prediction satisfies the total
counts. See `baselines.json` for additional balanced guesses.

## Verification

Harbor 0.31.0 on rootless Docker gave two oracle scores of 1.0 and
two nop scores of 0.0 with no trial errors or retries. The host lacked
delegated CPU controls, so the command uses `--cpus ignore`. Harbor
skipped the OS precheck. Docker inspection confirmed linux/amd64.
Nop creates no answer, so its optional artifact download fails as
expected. A separate network-disabled Docker run checked the input
hashes and passed all nine verifier robustness probes. See
`harbor.json` for the job records. The task regression suite passed
all 71 cases.
