# Independent display check

Run `python authoring/read_lcd.py /path/to/master.webm`. This audit verifies the original file hash and reads only its video stream. The window starts and badge coordinates locate 3,080 native luma patches just below the emblem. For each frame it matches six geometric seven-segment templates at three scales and eleven rotations. A sequential path may stay in gear or move one step either way. Its score sums squared positive template correlations weighted by the best squared correlation in that frame, minus a fixed cost per change. The decoder receives no gear labels, event counts, transition times, audio, routing or answer key.

At costs 0.75, 1, 1.25 and 1.5 all 14 paths agree with the recorded gear sequences, including nine increases and ten decreases. The halfway point between consecutive decoded states differs from the bracket midpoint by 0.5 frame in 17 cases and 1.5 frames in two (frames 13393 and 13506). The largest discrepancy is 25.025 ms. The window beginning at 16806 starts in fourth gear and has only a decrease at 16974.5. Its preceding increase falls outside the requested interval.

The scan is sensitive to regularization. At cost 0.5 the opening reflection at 6433 produces an extra increase. At 1.75 the short final third-gear segment of the window starting at 7165 is missed. These settings were explored on this footage. This is a consistency check on the same instrument readings, independent of the acoustic decoder. It neither sets the key nor certifies the exact instant of mechanical engagement. Inspect glare at 2077 and partial refresh at 13924 in the reconstruction sheet.

## Frames for review

The rows follow video order. Each row shows the same five consecutive frames used to inspect one LCD increase. Read the small gear digit to the left of the larger speed readout. Check the outer two frames on each side when the center is ambiguous.

| Video | Source frame range | Gear |
| ---: | --- | --- |
| 1 | 2076-2080 | 3 to 4 |
| 2 | 7295-7299 | 1 to 2 |
| 2 | 7349-7353 | 2 to 3 |
| 3 | 13922-13926 | 3 to 4 |
| 5 | 13391-13395 | 2 to 3 |
| 7 | 397-401 | 1 to 2 |
| 7 | 517-521 | 2 to 3 |
| 9 | 11963-11967 | 3 to 4 |
| 13 | 9811-9815 | 3 to 4 |

![Five frames around each LCD transition, with source frame indices](display.png)

[Slovenia Tour - Showing off (POV/RAW)](https://commons.wikimedia.org/wiki/File:Slovenia_Tour_-_Showing_off_(POV-RAW).webm) by dertypmitdermt, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). This review figure is distributed under the same license. The original video was cropped, converted to luma, contrast enhanced, labeled by zero-based frame number and arranged by [build.py](build.py). It stays outside the Docker build context.
