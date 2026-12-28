# Independent submission and post hoc diagnosis

The archived submission matched 88 of 96 records and 24 of 32 queries exactly. Two source windows each appear in four queries. Both submitted left edges were one pixel too far right. All views, rows and reflection flags matched.

## Reproduce

Run `python -B diagnose.py` from this directory with Python 3.11, NumPy 2.2.6, SciPy 1.15.3 and Pillow 11.3.0. The script uses one numerical thread and writes only `diagnosis.json`.

The replay uses the package images to restore the readout, separate the windows, calibrate the slices and score projected crops. It serializes the complete prediction in memory before reading either answer file. It then verifies a byte-for-byte match with `answer.json` before loading the ground truth. The archived submission stays unchanged.

## Controlled comparison

For each erroneous source, the diagnostic holds the recovered signal, view, top row, reflection and circular shift fixed. It compares all 33 left edges from 45 to 77. Both the true and submitted positions were on the original refinement shortlist. The diagnostic extends the same fitted scoring rule to all 33 positions and checks that both original scores are reproduced.

The initial score uses normalized correlation after subtracting a single mean from each window. The column-centered variant changes only that subtraction, removing each column's mean across its 26 rows. Both initial variants use double precision here. The script checks agreement with the replay's single-precision initial scores within 0.000002. Refinement fits a projection correction using other windows and blends its score with the initial score.

Each entry below is the score at the true column minus the score at the submitted column. Positive values favor the true column.

| View | True x | Submitted x | Initial | Refined | Initial with column centering |
| --- | --- | --- | --- | --- | --- |
| 83 | 58 | 59 | −0.003493 | −0.002418 | +0.005742 |
| 87 | 70 | 71 | +0.001093 | −0.001156 | +0.008848 |

Refinement reversed the ranking for view 87. View 83 already favored the submitted column at the initial stage. Column centering ranked the true column first in both fixed searches. These two cases were selected after scoring. The comparison leaves open how column centering would affect the other sources and the full joint assignment.
