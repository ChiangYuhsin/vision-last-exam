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

| GPT-6.3 Astra | Python rounds | Images viewed | Format valid | Correct pairs ignoring rank | Positions | Reward |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| high | 32 | 34 | True | 8/10 | 8/10 | 0 |
| xhigh | 32 | 21 | True | 9/10 | 9/10 | 0 |

These are individual observations. Neither effort has enough trials
to estimate a pass rate. See `blind/runs.json` for the stop conditions,
hashes and Python exit counts. Run `python authoring/replay.py` from
the task directory to check hashes and regrade the submissions.
Transcripts and execution scratch are excluded.

## Controls and interpretation

High recovered all pressure ranks. Its two mismatches were valid
texture pairs on rock outside this scan. In block 3 it chose 54/70
instead of 55/72. In block 5 it chose 106/113 instead of 103/111.
The after crops are centered at (1120,832) and (736,1120). Their
nearest scan marks are at least 183 and 283 pixels from the respective
crop boundaries. For block 3 the reference score at the targeted patch
is 2.358 versus 2.094 at the competing control. The latter was kept
regardless of its response. Block 5 has only 4.65 percent local loss
in the green-band check.

XHigh also got every pressure rank right. Its sole error was the
same alternative pair (54/70) in block 3. The true exposure is
point 7 on sol 188. Its estimated loss peak is offset by (3,-13)
from the aim center. This makes center-based localization fragile.
The same-band check reports 24.89 percent loss there. The instrument
pointing determines which field received the burst.

Both trials used all 32 Python rounds. XHigh timed out on one Python
program at the 600 second cap and resumed in the same workspace. Two
High and one XHigh transport timeouts were retried within the original
budgets. Both final answers were valid and scored on content.

The previous cross-band version used detector-selected controls and
scored 9/10 at both efforts. A still earlier same-band prototype had
a successful XHigh run. Neither is a trial on the present inputs.
Compared with the previous submission all ten target tuples are
unchanged. No after-control center or half-block permutation was reused.
The WAV is byte-identical while the optical answers have changed.
The generator draws both frame orders without reading sound pressure.
This also provides a direct counterexample to recovering the pairs
from the waveform alone.

- A separate coding agent given only the prompt submitted a valid
  0/10, reward zero (`no_media.json`). There are no sidecar files.
- Using only the WAV to order blocks and guessing the first frame
  in each half gets 10/10 ranks but 0/10 pairs (`audio_only.json`).
  Given correct ranks and independently uniform guesses in both
  halves, exact chance is 144^-10. Even given the correspondence
  bijections, uniform guessing among twelve pairs gives 12^-10.
- With exact pressure order, the 16 shallow image rules in
  `shortcuts.json` score at most 6/10. Minimum registration score
  gives 1/10. With perfect sites, RMS ordering gets 3/10 positions,
  zero-crossing rate, first-record peaks and recording length get zero.
- Given the reference correspondence and order, the eleven simple
  difference and intensity rules in `audit.json` reach at most 6/10.
  This is meaningful partial information. None earns a reward.
- On the same fixed draw the previous solver misses two sites.
  The revised solver resolves all ten, but larger filter scale changes
  degrade localization. See [README.md](README.md) for the physical
  checks and sensitivity analysis. No case was swapped after the draw.

## Verification

Harbor 0.31.0 on rootless Docker gave two oracle scores of 1.0 and
two nop scores of 0.0 with no trial errors or retries. The host lacked
delegated CPU controls, so the command uses `--cpus ignore`. Harbor
skipped the OS precheck. Docker inspection confirmed linux/amd64.
Nop creates no answer, so its optional artifact download fails as
expected. A separate network-disabled Docker run checked the input
hashes and passed all nine verifier robustness probes. See
`harbor.json` for the job records. The task regression suite passed
all 302 cases.
