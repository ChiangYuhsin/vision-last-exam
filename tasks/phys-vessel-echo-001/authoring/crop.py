"""Retain a measured trapezoid on the receiving cup in a square field."""

import numpy as np
from PIL import Image


def crop(image, bounds):
    left, right, top, bottom_left, bottom_right, bottom = bounds
    w = max(right - left, bottom_right - bottom_left)
    h = bottom - top
    x = (left + right + bottom_left + bottom_right) / 4
    y = (top + bottom) / 2
    half = int(np.ceil(0.56 * max(w, h)))
    yy, xx = np.indices(image.shape[:2])
    f = (yy - top) / h
    u = left * (1 - f) + bottom_left * f
    v = right * (1 - f) + bottom_right * f
    keep = (f >= 0) & (f <= 1) & (xx >= u) & (xx <= v)
    pixels = np.where(keep[:, :, None], image, 128).astype(np.uint8)
    square = Image.new("RGB", (2 * half, 2 * half), (128, 128, 128))
    square.paste(Image.fromarray(pixels), (half - round(x), half - round(y)))
    return np.array(square.resize((160, 160), Image.Resampling.LANCZOS))
