# Evaluation record

## Blind model trials

The following scores are from the submitted assets. Each trial started with only fields.avi and pressure.wav. OpenLux handled
model inference. The Python process ran inside a network-isolated
bubblewrap namespace on one CPU with a 4 GiB memory limit, Python 3.11,
NumPy, SciPy, Pillow and PyAV. The agent could inspect its own images
and run up to 32 programs of at most 600 seconds each within 7200 wall
seconds. Python sessions shared files. Each run received the instruction
verbatim and had no answer feedback, examples or access to authoring
files. No web tools were enabled. The requested effort is logged by
the client. The returned model ID matched. Provider routing and actual
reasoning budget cannot be independently verified.

| Requested model | Python rounds | Images viewed | Correct pairs ignoring rank | Correct positions | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6.3-astra high | 31 | 22 | 9/10 | 9/10 | 0 |
| gpt-6.3-astra xhigh | 32 | 27 | 9/10 | 9/10 | 0 |

Both submissions recovered the entire acoustic order. Both lost credit on optical localization. High missed the optical pair in block 8. XHigh missed the optical pair in block 5. The diagnostic counts require both frame numbers. A complete
success requires all ten and their pressure order. These are individual
attempts. They do not establish a population success rate below 20%.
See blind/runs.json for hashes, limits and exit counts. The stored
answers can be rescored with replay.py. Model transcripts and private
execution files are excluded.

### A shared false positive

High and the independent coding agent both selected frames 175 and 181
for block 8. They are a valid texture match. Their after center (773,
1395) lies over 313 pixels from the nearest aim mark in that scan.
Frames 176 and 192 cover point 2 on sol 162, with after center (1134,
1231) one pixel from the annotated aim mark. The LIBS and microphone
records share clock 681322227. The false candidate has a stronger
unnormalized local contrast residual (1.047 versus 0.622). The quieter
surround at the true site reverses the ordering after response
normalization (2.294 for the site versus 1.710 for the control).
The green-channel check measures a 27.0 percent local loss at the
predicted peak of the true field. Labels use no score threshold.

### The weak target in block 5

XHigh selected frames 105 and 111. The after center (1087, 874)
is over 182 pixels from the nearest aim mark. The labeled pair,
102 and 113, covers sol 188 point 3 at (1061, 1242). The cross-band
response is 3.404 at the true site versus 2.196 for that control.
The green-channel change at the predicted peak is only 4.65 percent.
This is a difficult case where the same-band check by itself provides
weak evidence. Both model errors were actual matched neighborhoods
outside the scan, with no formatting or rank errors.

## Development history and red team

A prior pressure-ordering prototype was solved at both efforts (60/60).
The present task changes the observable and the inference required.
The first green-channel version scored 9/10 at high and 8/10 at
xhigh, both reward 0. We audited the displacement estimates and a
registration shortcut, replaced ten controls and shuffled both
halves. On that revision high scored 9/10 with reward 0 and xhigh
scored 10/10 with reward 1. This motivated changing to cross-spectral
observation and selecting controls from the same surveys again. All
ten target locations and the pressure records are unchanged. Earlier
trials are separate from the table above.

A blind coding agent developed a quarter-turn FFT registration,
assignment and multiscale robust residual method on the first green
version. Replaying its fixed method on the cross-band inputs gave
2/10, down from 4/10. The best exploratory variant among its saved
regression and scale choices scored 3/10. The simple rule of picking
the highest masked FFT score scored 1/10.
A fresh coding agent working only from the final prompt and media recovered 3/10 pairs and 3/10 positions, reward 0. Its prediction was

~~~json
{"pairs": [[175, 181], [145, 162], [79, 92], [128, 140], [7, 19], [227, 236], [58, 70], [107, 115], [36, 42], [204, 206]]}
~~~

With correct audio order and reference registration, eleven intensity,
change and correspondence heuristics scored at most 3/10 (audit.json).
With an independent FFT matcher, the strongest of sixteen shallow
heuristics scored 3/10 (shortcuts.json). Given correct optical pairs,
RMS ranked 3/10 correctly, zero-crossing rate 0/10, first-shot peaks
0/10 and input order 0/10. Recording peaks themselves are intentional
signal. They do not specify which visual candidates were hit.

If the audio order and the correspondence of every candidate are given,
uniform independent selection still has probability 12^-10 of full
credit. With known visual pairs and a uniformly random order the
probability is 1/10!. These probabilities assume uniform
selection and do not bound strategies that use the signal. Ten additional shuffles with independent quarter turns retained 1,200/1,200 correspondences and 100/100 targeted pairs (rotations.py).

## Engineering

Two independent runs per agent on rootless Docker with Harbor 0.31.0
gave identical verifier reports within each agent, oracle 1.0 twice,
nop 0.0 twice, zero errored trials and zero retries. This host lacked
CPU controller delegation, so the command used --cpus ignore. Harbor
logged a skipped OS preflight. Nop also logged an unsuccessful optional
answer artifact download because it created no answer file. The verifier
still produced both required logs. A separate container run with
--network none confirmed the input hashes and passed the seven strict
repository robustness probes. The configured network mode remains public
for scheduling.

The shell regression suite exercises 302 cases, including 220 single
frame substitutions, all 45 transpositions of two ranks, exact size
boundaries, duplicate keys, non-finite numbers, invalid UTF-8, missing
files, a directory, a FIFO and a symlink. Every incomplete solution
received zero. One development run of this test harness timed out
with a ten-second subprocess limit. The successful rerun used the
task's 120-second verifier budget. The verifier itself was unchanged.
