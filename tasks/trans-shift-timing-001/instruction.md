Recover the sound source and every upshift for each of 13 silent excerpts from one ride on a four-stroke twin motorcycle.

- `/workspace/mount.avi` contains 13 consecutive blocks of 220 frames at 60000/1001 fps. The moving crop shows the ignition area and instrument housing. The gear display is outside the crop.
- `/workspace/engine.wav` contains 13 consecutive three-channel blocks of 136136 samples per channel at 24000 Hz. Each is a digital mix of three different continuous recordings from that ride. Exactly one recording in each mix covers one of the video blocks in full at original speed, with extra audio before and after it. Every video is used once.

In each mix the channels sum the same three sources. Each source has the same gain across channels and its own constant signed integer delay per channel step. Positive delay means that a sound arrives later in channel 2 than in channel 1, and later again by the same amount in channel 3. Delays are distinct within each mix.

Number blocks in each file from 1. Measure all times in seconds from the beginning of the matched audio block on channel 2. An upshift is an increase in the displayed gear, timed halfway between the last readable old digit and the first readable new digit in the original full view. Report only the target motorcycle's upshifts during the video interval. Ignore downshifts.

Write `/workspace/answer.json` as a UTF-8 JSON array (at most 65536 bytes) of 13 objects in video order. Each object must contain exactly these keys.

- `"audio"` is the matching audio block number. Use every number exactly once.
- `"delay"` is the target source's signed delay per channel step in samples, in [-18, 18].
- `"start"` is the time of the first video frame, a finite number in [0, 2.002].
- `"upshifts"` is a strictly increasing array of finite times in [0, 5.672333333333333), empty if none.

Use integers without decimal points or exponents for audio and delay. Duplicate keys are invalid. All matches, delays and counts must be exact. Absolute tolerances are 0.08 seconds for each start and 0.15 seconds for each ordered upshift, both inclusive.
