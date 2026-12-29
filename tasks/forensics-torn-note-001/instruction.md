The photograph `/workspace/observation.jpg` shows pieces of a torn handwritten note. Reconstruct its single line of text, which contains Latin letters, digits and Chinese characters, in the original reading order.

Write a UTF-8 JSON object with the sole key `text` and the reconstructed line as its string value to `/workspace/answer.json` (at most 4096 bytes). The complete line must match after Unicode NFKC normalization and case folding. Whitespace and punctuation are ignored except for decimal points between digits.
