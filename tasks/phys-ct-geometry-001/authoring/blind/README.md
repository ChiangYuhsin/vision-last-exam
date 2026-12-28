# Replaying the blind submissions

From the task root, run `python3 authoring/replay.py` with Python 3.11 and Bash.
No model calls, network or scientific packages are needed. The script
copies each submitted file into its own temporary workspace and runs
`tests/test.sh`. It compares the entire regenerated report, the binary
reward and the diagnostic counts with the archive. Two High runs failed
to produce a file. Those replays deliberately use an empty workspace.

- [Run manifest](runs.json) records the input fingerprint, budget, outcome
  and answer digest for each trial. The fingerprint hashes the instruction
  and all 83 PNGs in a fixed order, as defined in `authoring/replay.py`.
- [Evaluation protocol and limitations](../evaluation.md) distinguish
  provider inference, isolated Python execution and local regrading.
- [XHigh session](xhigh/README.md) documents the successful solve and
  the three corrections separating its initial candidates from its answer.
- [Independent replay](independent/README.md) includes a second solver
  and a post hoc test of its two adjacent-column decisions.
- [Physical checks](../column_audit.md) begin from the exported pixels.

## What the diagnostic counts mean

Each candidate answer identifies 24 source windows. Each window is used
in four distinct query images. A source's **support** is the unordered set
of those four query IDs. We compare the submission with the scorer's
reference after the run. The counts describe the output, without assuming
which method the model used.

| Field | Count |
| --- | --- |
| `shared_view_ids` | Submitted view IDs present anywhere in the reference |
| `matching_four_query_sets` | Distinct recovered supports, ignoring their view IDs |
| `correct_view_with_all_four_queries` | Correct associations between a view ID and its support |
| `correct_view_with_all_four_queries_and_origin` | Those associations with both crop coordinates correct |
| `groups_with_all_three_views` | Queries containing the right unordered set of view IDs |
| `exact_records` | Correct five-field records in their respective queries |

Only `tests/evaluate.py` determines reward. A correct support with a
wrong view ID earns no credit. A single incorrect crop origin can affect
four records even when all four uses are otherwise correct.

The archive contains only numeric submissions, verifier reports and
selected run metadata. It excludes private prompts outside the benchmark,
credentials, host identifiers, raw model conversations and temporary files.
A replay checks the original score. It cannot establish a provider's internal
model routing or guarantee that a fresh model call would reproduce an answer.
