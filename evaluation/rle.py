"""Competition RLE: column-major flattening, 1-based starts, "start length" pairs. numpy only."""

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
    """RLE string -> (height, width) uint8 mask. Empty string or NaN -> all zeros."""
    height, width = int(height), int(width)
    if not isinstance(rle, str) or not rle.strip():
        return np.zeros((height, width), dtype=np.uint8)
    v = np.asarray(rle.split(), dtype=np.int64)
    starts = v[0::2] - 1
    delta = np.zeros(height * width + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts + v[1::2], -1)
    flat = (np.cumsum(delta[:-1]) > 0).astype(np.uint8)
    return flat.reshape((height, width), order="F")


def rle_problems(rle, height, width):
    """List of format problems in an RLE string (empty list = valid)."""
    if not isinstance(rle, str) or not rle.strip():
        return []
    try:
        v = np.asarray(rle.split(), dtype=np.int64)
    except ValueError:
        return ["contains non-integer tokens"]
    if len(v) % 2:
        return ["odd number of values (must be start/length pairs)"]
    starts, lengths = v[0::2], v[1::2]
    problems = []
    if (starts < 1).any():
        problems.append("start < 1 (positions are 1-based)")
    if (lengths < 1).any():
        problems.append("run length < 1")
    ends = starts + lengths - 1
    if (ends > int(height) * int(width)).any():
        problems.append("run goes past the last pixel (wrong height/width or row-major order?)")
    if len(starts) > 1 and (starts[1:] <= ends[:-1]).any():
        problems.append("runs overlap or are not in ascending order")
    return problems
