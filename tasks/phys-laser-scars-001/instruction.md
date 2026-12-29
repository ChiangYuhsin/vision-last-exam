Ten laser bursts struck rock. Identify the irradiated patch before
and after each burst. Report the ten pairs in descending order of the
largest absolute acoustic pressure during each burst.

The silent contact sequence /workspace/fields.avi contains ten blocks
of 24 frames. Within a block the first 12 frames show separate
neighborhoods before exposure. The last 12 show the same neighborhoods
afterward, in an independent order. One neighborhood received the
burst near its center. The other eleven were outside the laser scan.
The targeted area shows a compact local loss of reflectance. Only the
blue channel is available before exposure and only the red channel
afterward. Mineral colors vary within each field. There
are also natural differences in lighting, focus and viewing direction.
Each 80 by 80 crop has its own contrast equalization and quarter-turn
orientation. For the targeted pair, the centers differ by at most
eight pixels per axis after rotation.

The mono recording /workspace/pressure.wav contains ten blocks in the
same order as the ten image blocks. Each contains 29 consecutive
triggered records of 6000 samples each, with a common pressure scale.
For each burst take the greatest absolute sample over indices 600
through 1899 inclusive within all its records. Indices start at zero.
There are no ties between bursts.

Write /workspace/answer.json as a regular UTF-8 file of at most 65536
bytes. Use one JSON object with exactly one key "pairs". Its value
must be a list of ten [before, after] arrays in the requested pressure
order. Use global frame numbers from 1 to 240 in file order, integer
tokens only. Each pair must come from the appropriate halves of the
same block. Use each block once. Only an entirely correct list scores 1.
