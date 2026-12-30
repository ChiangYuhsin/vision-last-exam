A bottle capper indexes even when a pocket is empty. Recover a lost strobe log and identify the bottle under the head at each trigger.

`/workspace/line.mp4` is a silent 25 fps recording. Number frames 0–511 in display order. Label the four bottles A, B, C, D in order of arrival under the head. Use X for an empty stroke. Each trigger spans two consecutive frames within the same stroke, clear of pocket transfers.

`/workspace/meter.png` is the modulation readout from a simulated three-tap integrating camera replaying that recording. Each of 36 triggers replays a pair of flashes into one programmable tap. Each tap accumulated 12 pairs. The 36 starting frames are distinct. Pairs in different taps can overlap in time. Pairs in the same tap never overlap. The camera retained neither phase nor the individual tap images.

Camera specification

- A trigger at frame f contributes 5/8 of the image sampled at f and 3/8 of the image sampled at f + 1. Each flash has its own registration.
- Use the decoded 8-bit Y plane as linear input. The optical footprint has separable weights (1, 4, 6, 4, 1)/16 on each axis, centered on the sample. There is no intermediate rounding.
- At meter column x, row y, a flash samples video column 82 + x + dx, row 12 + y + dy. Coordinates start at the top left at zero. Image motion gives each flash its own integer displacement (dy, dx), both components between −3 and 3 inclusive. Displacements may repeat.
- For tap sums a, b, c at that pixel, the camera computes 32 times the magnitude of the sum of three vectors of lengths a, b, c at angles 0°, 120°, 240°, rounded to the nearest integer (ties up). Its 11-bit register rolls over every 2048 counts. The unsigned 16-bit PNG stores only the remainder. There is no other noise or clipping.

Write `/workspace/answer.json` as a regular UTF-8 file (no symlink, at most 65,536 bytes). It must contain one JSON object with only the key `taps`. Its value is an array of three lists in any order. Each list contains exactly 12 records in increasing frame order. Each record is [f, dy at f, dx at f, dy at f + 1, dx at f + 1, bottle label].

Use JSON integers for all numbers and single uppercase strings for labels. Every frame, displacement, tap assignment and label must be exact.
