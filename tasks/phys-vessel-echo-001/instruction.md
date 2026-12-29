Which vessel receives the water at each of ten stations in each of
three hidden runs? The vessels can repeat or be absent, including
within one run. Across the three hidden runs together each vessel
appears exactly three times. Every pour is a different recording.

- `/workspace/catalog.png` shows the ten vessels in a 2 by 5 grid of
  160 by 160 portraits. Number them 1 through 10 in reading order.
- `/workspace/recorder.wav` contains six consecutive 3-second blocks
  of ten-channel PCM at 16 kHz. All ten stations play simultaneously.
  The first three blocks are references. Each uses each vessel once.
  In the first block, station j has vessel j. The next two use unknown
  orders. The last three blocks are the hidden runs, in order.
- `/workspace/monitor.avi` is a lossless recording of the reference
  portraits through the same digital delay network. Each reference
  block has 30 consecutive unsigned 16-bit grayscale frames, ten
  for red, ten for green, then ten for blue. Each set of ten is in
  network output order. A portrait shows the receiving vessel from
  that recording. The catalog uses separate recordings.

**Recorder specification**

Each station supplies one signal. An unknown real orthogonal 10 by 10
matrix mixes the ten signals. Sixteen stages follow in an unknown
order, eight of type X and eight of type Y. Each splits its input
vector into two perpendicular components using its own fixed unknown
orthogonal projection P of rank 4, 5 or 6. The component P applied to
the vector is delayed, the remainder passes directly. Their sum feeds
the next stage. The input mixer, stages and station numbering are the
same throughout.

For the monitor, each source color plane is a 160 by 160 image with
background 128. Subtract 128 and roll both axes cyclically by 80
pixels. X delays one pixel to the right, Y one pixel down, with zero
extension. The full 168 by 168 result is recorded with one common
positive gain, offset 32768 and rounding to the nearest integer.

For sound, X delays one sample and Y delays L samples, both cyclically
within a block. Each block has its own unknown L in {320, 384, 448,
512, 576, 640}. After the network a separate unknown real orthogonal
matrix mixes the ten outputs, constant within each block and different
between blocks. The WAV uses a common positive gain and integer rounding.
Before mixing, the pours were equalized to the same energy in each
400 Hz band from 200 to 6200 Hz and filtered to this range.

Write `/workspace/answer.json` as one UTF-8 JSON object in a regular
file of at most 65536 bytes. Include exactly the keys `run1`, `run2`
and `run3`, once each. Each value is an array of ten integer vessel
numbers from 1 through 10 inclusive, in station order from 1 to 10.
Use JSON integer literals only. All 30 identities must be correct for
reward 1. Otherwise the reward is 0.
