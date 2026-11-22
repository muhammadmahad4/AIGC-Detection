"""Run-length encoding used by the competition: column-major, 1-based, "start length" pairs."""

import numpy as np


def mask_to_rle(mask):
    """Copied verbatim from the TA template. Do not change."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Predicted mask must be 2D and contain only 0/1")
    pixels = mask.astype(np.uint8).ravel(order="F")
    padded = np.pad(pixels, (1, 1), constant_values=0)
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(str(v) for pair in zip(starts, lengths) for v in pair)


def rle_to_mask(rle, height, width):
    """Decode an RLE string to a (height, width) uint8 mask. Empty string or NaN gives all zeros."""
    n = int(height) * int(width)
    if not isinstance(rle, str) or not rle.strip():
        return np.zeros((int(height), int(width)), dtype=np.uint8)
    v = np.asarray(rle.split(), dtype=np.int64)
    starts = v[0::2] - 1
    ends = starts + v[1::2]
    delta = np.zeros(n + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, ends, -1)
    flat = (np.cumsum(delta[:-1]) > 0).astype(np.uint8)
    return flat.reshape((int(height), int(width)), order="F")


def rle_area(rle):
    """Number of positive pixels, computed without decoding."""
    if not isinstance(rle, str) or not rle.strip():
        return 0
    return int(np.asarray(rle.split(), dtype=np.int64)[1::2].sum())
