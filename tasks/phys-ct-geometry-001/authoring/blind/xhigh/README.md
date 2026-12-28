# XHigh solved the task

One fresh OpenLux Chat Completions session requested `gpt-6.3-astra`
with `reasoning_effort=xhigh`. The [submission](answer.json) scored
**96/96 records and 32/32 groups, reward 1**. Every one of the 480
discrete fields matched. See the [verifier output](report.json) and
[sanitized round log](rounds.json).

## Protocol

- The model received the task instruction and 83 named high-detail
  images. The sandbox initially contained only those 83 original files.
  Their digests matched the Harbor input manifest before and after each
  Python round. No grader, source scan, ground truth, prior attempts,
  reference code or hints were supplied.
- Hosted inference required network access. No provider tools or search
  were supplied (`web_search = 0`). Python ran in disposable Bubblewrap
  namespaces with a private network stack containing loopback only.
  The agent had Python 3.11.13, NumPy 2.2.6, SciPy 1.15.3 and Pillow 11.3.0.
  Each call ran in a fresh interpreter. Files persisted in the same
  private workspace, so the agent could save and reuse its own code.
- One CPU, 4 GiB memory, 7,200 wall seconds and at most 32 Python rounds
  were available. The harness returned program output (truncated above
  16,000 characters) and up to two requested PNGs of at most 1 MiB each
  per round. No correctness feedback was given.
- There were 22 API calls and 21 Python executions over 684.6 seconds,
  including 17 returned images. Summed API usage was 1,650,201 tokens,
  counting repeated input history. A syntax error in round 13 was
  recovered in the next round. The first answer appeared in round 20.
  The last reply ended the session. The harness graded only the final
  submission after the conversation closed.

## What changed before submission

The program recovered the readout, matched repeated source appearances,
estimated gains, unmixed the projections and compared crops against
projections of the registered slices. The first maximum-correlation
candidates required corrections. The agent inspected high-frequency
patterns in overlapping detector coordinates, including calibration
images. Its final program explicitly adjusted three source columns,
then reselected the best view at each adjusted coordinate. The agent
chose these adjustments during the blind run. The output alone cannot
establish which internal observation motivated each choice.

After scoring we re-executed the 21 generated code blocks in order,
starting from only the 83 images in a new isolated workspace. The exit
codes and final answer reproduced byte for byte. A separate post hoc call
to the same program's record builder, with its initial candidate array
in place of its final array, produced [these records](initial_candidates.json).
They match 84/96 records and 21/32 complete groups. This reconstruction
was never submitted or counted as a second trial.

| Initial (view, x) | Final (view, x) | Affected queries |
| --- | --- | --- |
| (83, 59) | (83, 58) | q03, q10, q18, q24 |
| (51, 52) | (49, 50) | q11, q13, q30, q32 |
| (67, 54) | (67, 53) | q10, q14, q15, q19 |

The 12 record changes touch 11 queries because q10 contains two corrected
sources. All rows and both reflection flags were unchanged. View 83
initially had the same +1 error as the independent agent. View 87 was
already correct. The [column audit](../../column_audit.md) compares
these positions using a separate pixel-level criterion.

## Limits of the comparison

This was a successful blind solve with session-specific edits. It does
not show that the edited program generalizes to new scans. The High
sessions had fewer rounds, no retained files and different resource
limits. These runs cannot isolate the effect of reasoning effort or
estimate a leaderboard pass rate. The service's internal model routing
cannot be independently confirmed.

Run `python3 authoring/replay.py` at the task root to regrade the final
answer, check the per-round counts and recover the pre/post differences.
The public archive includes numeric evidence and execution metadata.
Private model conversations and raw generated programs are excluded.
