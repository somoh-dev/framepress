"""Conversion between 8-bit BGR images and padded YCbCr 4:2:0 planes."""

import numpy as np

MACROBLOCK = 16


def bgr_to_planes(image):
    """Return (Y, Cb, Cr) uint8 planes, edge-padded to whole macroblocks."""
    height, width = image.shape[:2]
    pad = ((0, -height % MACROBLOCK), (0, -width % MACROBLOCK), (0, 0))
    b, g, r = np.moveaxis(np.pad(image, pad, mode="edge").astype(np.float32), 2, 0)
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 + (b - luma) / 1.772
    cr = 128 + (r - luma) / 1.402
    return to_uint8(luma), to_uint8(_halve(cb)), to_uint8(_halve(cr))


def planes_to_bgr(planes, height, width):
    luma, cb, cr = (plane.astype(np.float32) for plane in planes)
    cb, cr = _double(cb) - 128, _double(cr) - 128
    r = luma + 1.402 * cr
    b = luma + 1.772 * cb
    g = (luma - 0.299 * r - 0.114 * b) / 0.587
    return to_uint8(np.stack([b, g, r], axis=2)[:height, :width])


def to_uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _halve(plane):
    h, w = plane.shape
    return plane.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def _double(plane):
    return plane.repeat(2, axis=0).repeat(2, axis=1)
