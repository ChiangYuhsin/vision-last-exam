# Torn note evaluation

The input is a new photograph of physical paper. It retains the intended
sentence and task idea of a Multimodal Inference Bench problem. This
dependency matters for both originality and possible memorization of the
sentence. The earlier benchmark's photographs, including its intact note,
are excluded. They cannot validate the placement of these fragments.

A related submission, [VLE #98](https://github.com/vision-last-exam/vision-last-exam/pull/98),
uses DARPA cross-cut scans to answer three questions. Both tasks require
matching torn or cut boundaries and split handwriting. This photograph
contains irregular tears, cast shadows and curled pieces. The output here
is a complete mixed-script transcription, including decimal punctuation.
The degree of overlap in the underlying method is a review question.

## Evidence and limits

The transcript is supplied by the contributor. The oracle is a replay.
The following coordinates are approximate image pixels measured from
the top left. Near (600,590) a diagonal stroke and crossbar reach a
tapered tip. Near (810,610) multiple strokes approach different sides
of a small quadrangular piece. Near (845,953) ink crosses the lower
edge of a broad piece. In testing a candidate assembly, distinguish the
sheet boundary from the displaced dark shadow. A plausible contact needs
complementary boundaries and compatible ink positions and directions
after rotation. Check each proposed contact against the rest of the
line, as a local stroke match alone is ambiguous. No independently
verified complete assembly is supplied with this submission.

The released JPEG has identical decoded RGB values to the contributor's
file. Removing application metadata and a trailing payload left 97,015
bytes at 1279 by 1706 pixels. SHA-256 of the task image is
`09ce96cfdec3f7803a33eba288fc1e694908d98b1a52d0c0521478a08ba84bc9`.
Only that file is copied to the working directory. Neither its filename
nor the instruction alone reproduces the normalized target.

## Blind trials

OpenLux returned model ID `gpt-6.3-astra`. Efforts below are the values
requested. The initial messages supplied the task and photograph, with
no reference transcription or previous session. Each session had an
offline Python workspace with one CPU, 4 GiB RAM, a 32-round limit and
7,200 seconds including model calls. The API used no web tools. There
was no correctness feedback. Both sessions returned valid final JSON.

| Effort | Python rounds | Image previews | Seconds | Edit distance | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| high | 32 | 42 | 3274.8 | 15 | 0 |
| xhigh | 32 | 52 | 3917.8 | 13 | 0 |

The errors affect the lexical content even after normalizing punctuation,
case and spacing. These two observations cannot establish a failure
probability or prove that the full line can be recovered uniquely.
