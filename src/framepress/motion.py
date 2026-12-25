"""Whole-pixel motion estimation and compensation on 16x16 macroblocks."""

import numpy as np

from .color import MACROBLOCK

MAX_RANGE = 15


def estimate(current, reference, search_range):
    """Find a (dy, dx) vector per macroblock by exhaustive search.

    Instead of looping over blocks, the whole reference is shifted by each
    candidate and the errors of all macroblocks are summed in one go.
    """
    r = search_range
    h, w = current.shape
    rows, cols = h // MACROBLOCK, w // MACROBLOCK
    current = current.astype(np.int16)
    padded = np.pad(reference, r, mode="edge").astype(np.int16)

    best_cost = np.full((rows, cols), np.inf)
    vectors = np.zeros((rows, cols, 2), dtype=np.int32)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            shifted = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            error = np.abs(current - shifted)
            cost = error.reshape(rows, MACROBLOCK, cols, MACROBLOCK).sum(axis=(1, 3))
            # Long vectors cost bits, so they must earn their place.
            cost = cost + 16 * (abs(dy) + abs(dx))
            better = cost < best_cost
            best_cost[better] = cost[better]
            vectors[better] = dy, dx
    return vectors


def compensate(reference, vectors, block):
    """Predict a plane by fetching each block from its displaced position."""
    h, w = reference.shape
    shift = vectors.repeat(block, axis=0).repeat(block, axis=1)
    rows = np.clip(np.arange(h)[:, None] + shift[..., 0], 0, h - 1)
    cols = np.clip(np.arange(w)[None, :] + shift[..., 1], 0, w - 1)
    return reference[rows, cols]


def predict(reference_planes, vectors):
    luma, cb, cr = reference_planes
    half = vectors >> 1
    return (
        compensate(luma, vectors, MACROBLOCK),
        compensate(cb, half, MACROBLOCK // 2),
        compensate(cr, half, MACROBLOCK // 2),
    )
