# Validation record

## Repository and runtime

Validated on the remote HPC checkout against the repository pin Harbor
0.31.0 and rootless Docker 29.1.3. Harbor used the shipped Dockerfile, Python 3.11, NumPy 2.2.6,
SciPy 1.15.3 and Pillow 11.3.0. BuildKit used a wheel cache prewarmed
with Linux wheels checked against the SHA-256 values in PyPI metadata.
Neither the reference code nor the labels are in the task image.

```bash
t=tasks/phys-ct-geometry-001
python3 scripts/validate_tasks.py "$t"
harbor run -p "$t" --agent oracle --cpus ignore
harbor run -p "$t" --agent nop --cpus ignore
```

Static validation passed with zero warnings and 122 frozen v0.1 tasks.
The default CPU policy failed before agent startup because rootless
Docker did not expose the CFS quota controller. The three repetitions
below used the CLI CPU policy override. The engine and CLI were
launched with single-CPU affinity and low priority on the remote host.
The checked-in CPU request remains 2. The base image index digest was
`sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d`.

| Agent | Trial suffix | Mean | Errored trials | Exact records |
| --- | --- | ---: | ---: | ---: |
| oracle | aEeEmjA | 1.0 | 0 | 96 |
| oracle | Lef5Z3F | 1.0 | 0 | 96 |
| oracle | eaeEo3A | 1.0 | 0 | 96 |
| nop | gwMWa9G | 0.0 | 0 | 0 |
| nop | cfjoqZy | 0.0 | 0 | 0 |
| nop | DNJvKWP | 0.0 | 0 | 0 |

All three oracle artifacts have SHA-256
88e50de2bedcec146c0076e0a181ef4a17df8253f8e054fae5540486622ddb91.
Harbor logged a skipped image OS precheck. On nop it additionally
logged a best-effort download failure for the intentionally absent
answer. All six trials completed and wrote rewards and reports.
The verifier entry point passed 550 cases including all 480 single-field
perturbations, record permutations, malformed JSON, non-finite numbers,
wrong types, size boundaries, files with links, pipes and missing output.
The raw-data rebuild reproduced every PNG and the label file byte for byte.

## Shortcut tests

The 83 PNGs total 902,108 bytes. Each query has 2,590 bytes and the
same chunk layout. Query means range from 32767.9784 to 32768.0208,
with SD from 3199.9814 to 3200.0200. There are no repeated full records.
Even given the correct unordered collection of distinct query triples,
a uniform assignment succeeds with probability 1/32! = 3.8004e-36.
This is a blind shuffle calculation, not a bound on pixel-based inference.

For a more sensitive leakage probe, predict whether two images share
even one view (133 of 496 pairs). Test nearest-neighbor retrieval and
pairwise AUC with 99,999 label permutations and Holm adjustment across
24 tests. File order, bytes, PNG filters, mean, SD, RMS, histogram,
sorted intensities, first and last rows, gradient energy and block
energy give a maximum AUC of 0.52638. The best hit@1 is 0.4375.
No feature is significant after adjustment. These are exploratory
tests on one curated scan, with no claim about arbitrary classifiers.

Both stronger baselines receive the solved CT registration, column
ordering and timing offsets. Search all
510,048 remaining combinations of pose, crop and buffer offset in the
first round. At each of three rounds exclude already selected views
and refit all nonnegative gains. This tests independent image decoding.

| Inputs to greedy search | Views | Records | Complete groups | Reward |
| --- | ---: | ---: | ---: | ---: |
| Readout restored | 15/96 | 4/96 | 0/32 | 0 |
| Also given joint gain correction | 11/96 | 3/96 | 0/32 | 0 |

## Blind visual evaluation

| Setting | Submitted files | Passes | Correct records |
| --- | ---: | ---: | --- |
| High, fresh workspace each round | 1/3 | 0/3 | 23/96 on the valid file |
| XHigh, persistent workspace | 1/1 | 1/1 | 96/96 |
| Independent coding agent | 1/1 | 0/1 | 88/96 |

These protocols differ. The XHigh session had 32 available Python
rounds, workspace persistence, image inspection and 4 GiB memory. It
solved the task in 21 Python rounds. Its initial candidates had three
incorrect source origins, including one that also misled the independent
agent. The [XHigh report](blind/xhigh/README.md) documents the
corrections and includes a comparison using the initial candidates.
The [replay archive](blind/README.md) covers all five sessions. It
counts the two missing submissions as zero rewards under the verifier.
An absent answer does not measure the accuracy of visual reasoning.

### High protocol

The model endpoint was OpenLux Chat Completions, requesting
`gpt-6.3-astra` with `reasoning_effort=high`. Each new conversation
received the exact instruction and all 83 named images at high detail.
No provider tools or web search were supplied. Only the hosted inference calls
used a network. The model could request up to eight Python rounds with
NumPy, SciPy and Pillow. Each round began with a clean workspace. Only
the model's code output and remaining budget were returned. The scorer
and labels were withheld. No hints or correctness feedback were given.

Each Python block ran in a fresh Bubblewrap 0.6.1 namespace with
loopback only, read-only Python 3.11.13 and libraries, one CPU, 90 CPU
seconds, 240 wall seconds and a 3 GiB address-space limit. Code blocks
within one reply shared scratch files. Only the original files carried
over to the next round. Long output was truncated. The last saved
answer or a directly submitted final JSON object was graded. A missing
file scores zero. The harness verified all 83 digests per round. An
isolated control reproduced the Harbor oracle answer byte for byte.
The high-effort setting and model name are those requested of the
gateway. The underlying model routing cannot be independently verified.

An independent coding agent working blind in the offline sandbox used
eight rounds. It recovered every view, row and reflection flag. Eight
column coordinates were wrong, giving 88/96 records, 24/32 groups and
reward 0. This separate trial is excluded from the API pass rate.

A separate Docker control with networking disabled and only the solver
source supplied on stdin took 7.95 seconds and used 210 MiB peak RSS.
The answer digest matched both Harbor trials.

| Session | Rounds | Python blocks | Final result | Exact records | Groups | Reward |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| E1 | 8 | 16 | Valid JSON | 23/96 | 0/32 | 0 |
| E2 | 8 | 12 | Array broadcasting error, no file | — | — | 0 |
| E3 | 8 | 10 | CPU limit, no file | — | — | 0 |

E1 recovered 42/96 view indices. Ignoring view identity, 14 of its
24 four-query supports matched a true support. Only eight supports
were paired with the right view, and only five of these also had the
correct crop origin. Just one query had all three view IDs correct.
These errors already affect source grouping and assignment, well
before checking for exact agreement on every coordinate. E2 and E3 also encountered allocation
errors during exploration. All three conversations ended with a normal
API stop. Interrupted transport attempts were excluded. The outcome
measures end-to-end performance under the stated tool budget. Missing
submissions provide no direct estimate of geometric accuracy.

Zero successes in three sessions gives a one-sided 95% exact upper
bound of 63.2% under independent Bernoulli sampling. The sample cannot
establish a population success rate below 20%. This evaluation uses a
custom agent loop and does not measure leaderboard performance.

### High final program replays

To check resource sensitivity we ran the last Python program from each
session again in the task image with networking disabled, one CPU,
4 GiB of memory, no virtual address limit and 600 wall seconds. These
replays supply no additional feedback or model calls. E1 reproduced
its submission byte for byte. E2 reproduced the broadcasting error.
E3 exceeded 600 seconds. Its performance with a longer budget remains
unknown. Replays are excluded from the three-session estimate.
