# Evidence on the 14-clip, two-delay task

## What can be recovered without the full signal?

A uniformly random video-to-audio permutation has probability 1/14! (about 1.15e-11) of success, even given all other answers. Pairing by index with zero delays, the middle start and no events gives 0 pairs and 0 complete rows. Shuffling that guess using the prompt and any JSON, CSV or TXT sidecars as a seed gives 1 pair and 0 complete rows. The workspace contains no such sidecars.

[Audio alone](audio_only.py) gets the reference separator and engine tracker. The script never opens the video. It scores 121 starts per separated recording with 18 features, both signs and 12 rules for choosing a source. All predictions are fixed before the key is opened. None of the 432 guesses completes a row in index order. Even giving away the exact permutation at scoring time, the median is zero complete rows and the maximum is 3/14. The best delay count is 10 and the best start count is 5, potentially from different guesses.

[Shallow statistics](shortcut_audit.py) include packet sizes, PCM bytes, intensity, frame changes, unsigned motion, zero crossings, RMS, peaks and spectral bands. [Folded spectra](folded.py) use local motion and audio magnitude spectra folded into the camera band, without tracking phase. Each sweep compares every pair over 121 offsets with one unseparated channel. These partial tests do not predict delays or events.

| Method | Variants per channel | Best pair counts, channels 1 / 2 / 3 | Best pairs also within 80 ms |
| --- | ---: | --- | --- |
| Shallow statistics | 3063 | 6 / 5 / 6 | 2 / 2 / 2 |
| Folded spectra | 435 | 5 / 5 / 5 | 4 / 4 / 3 |

Channel 2 median pair counts are one for both methods. Against 2,000 random reassignments, the respective upper-tail probabilities for the best joint counts are 0.985 and 0.004. The second control detects useful cross-modal structure. Its best result still leaves ten placements wrong. The channel 2 default can be changed with `--channel 1` or `--channel 3`. Block means range from 81.805 to 81.867 in video, and three-channel PCM RMS from 3099.999 to 3100.001. Real engine noise and FFV1 packet lengths vary.

[Motion controls](motion_control.py) retain the full audio model. Duplicating only the badge trace in all three motion slots gives eight correct pairs and seven correct joint placements. Duplicating only its motion relative to the median ignition flow gives 14 correct pairs and sources but misses the start in clip 4. The full model gets all 14. Median inter-landmark displacement per frame ranges from 0.521 to 1.183 pixels across clips and includes road motion and tracking error. [Reversal and scrambling](stability.py) give five and one correct pairs respectively, both with zero joint placements. A new permutation of both files gives identical answers after undoing the permutation.

[Direct bandpass control](hilbert.py) grants both reference separation and optical tracking. It substitutes a fixed-band analytic signal for engine estimation and compares its frame differences with horizontal motion. Across five frequency bands and three window lengths, the maxima are 7/14 pairs and 5/14 paired sources within start tolerance. This is a stronger conventional signal baseline than the single-channel tests.

As a check on index patterns, guessing an increase in every odd-numbered video and none in even videos gets the binary presence flag right in 12/14 cases. Videos 2 and 11 break the pattern. This post hoc rule provides no permutation, source identity, start or event timing. The video order was kept byte-identical to the full pilot.

## Engineering checks

[Harbor 0.31.0](harbor.json) ran twice per agent using rootless Docker 29.1.3 and Compose 2.40.3 on Linux. Both oracle trials scored 1.0 (14 rows) and both nop trials scored 0.0. Each agent's report was byte-identical across repeats. There were no errored trials or retries. CPU controller delegation was unavailable, so the command used `--cpus ignore`. Harbor skipped an OS check on its temporary image name and logged the absent optional nop answer. A separate build was inspected as linux/amd64. With networking disabled, exactly the two declared files were present in /workspace and neither tests nor solution was mounted.

All nine strict container probes passed. [Regression](regression.py) runs 711 cases through test.sh. [Boundaries](boundaries.py) adds 184 high-precision near-boundary probes and 19,166 replacements spanning every allowed ordered delay pair on every row. [Rebuild](build.py) reproduces both media files, the ground truth and the [LCD review sheet](lcd_report.md). Only the media enter the Docker context as inputs.

## Blind protocol

OpenLux served gpt-6.3-astra in separate high and xhigh conversations. The host API adapter supplied the unmodified task and the [tool contract](blind/runs.json). It offered no web tool, search, external data or grading feedback. Each run had 32 Python rounds, up to two image inspections per round, a 600 s execution limit per call and a 7,200 s overall limit. This external coding-agent test is separate from Harbor.

Model-written Python ran with one CPU and a 4 GiB limit in Bubblewrap with `--unshare-all --die-with-parent --new-session --clearenv --cap-drop ALL`. The interpreter, system libraries and packages were read-only. Each session had its own writable /workspace and private /tmp, /proc and /dev. Only the two hash-checked inputs were initially present. The adapter verified the input hashes before and after code execution. The host retained the API credential. A separate check of the launcher found only loopback, no IPv4 routes, no /tests and no /solution. This describes the execution namespace and does not assert offline API inference.

## Development history

Both efforts solved the equal-length 14-row pilot. Xhigh also solved the later 13-row mono candidate. The first three-source task used a single delay per channel step and 13 videos. High achieved 12/13 rows and xhigh 10/13, both reward zero. Those predictions apply only to the earlier task, archived at commit 9adba7f. The current task restores the complete pilot inventory, changes every mix and requires two delays. The [selection record](README.md#what-changed-and-what-was-selected) explains why the earlier exclusions and placement changes matter.

## Results on the released files

| Effort | Python rounds | Images | Pairs | Also correct source | Pairs with start in tolerance | Complete rows | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| high | 32 | 15 | 14 | 13 | 13 | 11/14 | 0 |
| xhigh | 32 | 29 | 14 | 13 | 12 | 12/14 | 0 |

**Both failures include the same physical source confusion.** Each paired video 4 with mix 10. Each picked [3, 2] in place of [3, -14], two directions sharing the same channel-1 delay. Their starts were early by 966.79 ms and 573.29 ms respectively. Each reported an increase where the display shows only a decrease. No change to event tolerance alone can correct the source identification.

High placed the increase in clip 5 and the first increase in clip 7 late by 176.36 and 172.52 ms. One frame of favorable LCD movement leaves both outside tolerance. Two frames would bring both inside. Xhigh got all nine true increases within tolerance on the correct sources, but placed clip 10's start 212.94 ms late despite choosing the correct source.

Both efforts used all 32 Python rounds. High submitted a direct final array after writing an answer in round 32. Xhigh wrote an answer by round 29 and retained an answer file through round 32. Its last response after the execution budget was another code block, which was not executed. The stored workspace file was graded unchanged. High had six Python exits with status 1. Xhigh had three such exits and one exit 137. One API transport timeout was retried in the same xhigh conversation without feedback. Both final submissions passed format checks.

Run [replay.py](replay.py) to verify all runtime hashes and recompute the saved reports. [lcd_audit.py](lcd_audit.py) reports signed timing errors and perturbed bounds on correctly identified sources. Each effort was tested once. These are observed binary failures with high partial accuracy, insufficient to infer a population pass rate.
