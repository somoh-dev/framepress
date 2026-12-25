"""Frame-level encoder and decoder.

A key frame is coded on its own. A delta frame is predicted from the previous
*decoded* frame, so encoder and decoder work from the same reference and
quantisation errors do not build up.
"""

import numpy as np

from . import motion, transform
from .bitio import BitReader, BitWriter
from .coefficients import read_blocks, write_blocks
from .color import MACROBLOCK, bgr_to_planes, planes_to_bgr, to_uint8
from .errors import CorruptStream
from .huffman import SymbolReader, write_symbols

KEY, DELTA = 0, 1
VECTOR_OFFSET = 2 * motion.MAX_RANGE


def _all_steps(quality):
    return {
        kind: [
            transform.step_sizes(quality, kind == DELTA, chroma)
            for chroma in (False, True, True)
        ]
        for kind in (KEY, DELTA)
    }


def _reconstruct(prediction, levels, steps):
    return tuple(
        to_uint8(pred + transform.inverse(lev, step, pred.shape))
        for pred, lev, step in zip(prediction, levels, steps)
    )


def _flat_prediction(shapes):
    return tuple(np.full(shape, 128, dtype=np.uint8) for shape in shapes)


class Encoder:
    def __init__(self, quality=50, key_interval=30, search_range=8):
        if not 1 <= quality <= 100:
            raise ValueError("quality must be between 1 and 100")
        if key_interval < 1:
            raise ValueError("key interval must be at least 1")
        if not 0 <= search_range <= motion.MAX_RANGE:
            raise ValueError(f"search range must be between 0 and {motion.MAX_RANGE}")
        self.key_interval = key_interval
        self.search_range = search_range
        self._steps = _all_steps(quality)
        self._reference = None
        self._count = 0

    def encode(self, image):
        """Encode one BGR frame and return (kind, payload)."""
        planes = bgr_to_planes(image)
        kind = KEY if self._count % self.key_interval == 0 else DELTA
        self._count += 1
        writer = BitWriter()

        if kind == KEY:
            prediction = _flat_prediction([plane.shape for plane in planes])
        else:
            vectors = motion.estimate(planes[0], self._reference[0], self.search_range)
            _write_vectors(writer, vectors)
            prediction = motion.predict(self._reference, vectors)

        steps = self._steps[kind]
        levels = [
            transform.forward(plane.astype(np.int16) - pred, step, kind == DELTA)
            for plane, pred, step in zip(planes, prediction, steps)
        ]
        self._reference = _reconstruct(prediction, levels, steps)

        if kind == KEY:
            levels = [_difference_dc(plane) for plane in levels]
        write_blocks(writer, levels[0])
        write_blocks(writer, np.concatenate(levels[1:]))
        return kind, writer.getvalue()


class Decoder:
    def __init__(self, height, width, quality):
        self.height, self.width = height, width
        self._steps = _all_steps(quality)
        self._reference = None
        h = height + -height % MACROBLOCK
        w = width + -width % MACROBLOCK
        self._shapes = [(h, w), (h // 2, w // 2), (h // 2, w // 2)]

    def decode(self, kind, payload):
        """Decode one frame and return it as a BGR image."""
        reader = BitReader(payload)
        h, w = self._shapes[0]
        if kind == KEY:
            prediction = _flat_prediction(self._shapes)
        elif kind == DELTA and self._reference is not None:
            vectors = _read_vectors(reader, h // MACROBLOCK, w // MACROBLOCK)
            prediction = motion.predict(self._reference, vectors)
        else:
            raise CorruptStream("unexpected frame type")

        luma = read_blocks(reader, h * w // 64)
        cb, cr = np.split(read_blocks(reader, h * w // 128), 2)
        levels = [luma, cb, cr]
        if kind == KEY:
            for plane in levels:
                plane[:, 0] = np.cumsum(plane[:, 0])
        self._reference = _reconstruct(prediction, levels, self._steps[kind])
        return planes_to_bgr(self._reference, self.height, self.width)


def _difference_dc(levels):
    """Store each block's mean relative to its left neighbour."""
    levels = levels.copy()
    levels[1:, 0] -= levels[:-1, 0].copy()
    return levels


def _write_vectors(writer, vectors):
    flat = vectors.reshape(-1, 2)
    deltas = np.diff(flat, axis=0, prepend=np.zeros((1, 2), dtype=flat.dtype))
    write_symbols(writer, deltas.ravel() + VECTOR_OFFSET)


def _read_vectors(reader, rows, cols):
    symbols = SymbolReader(reader)
    deltas = np.array([symbols.next() for _ in range(rows * cols * 2)])
    vectors = np.cumsum(deltas.reshape(-1, 2) - VECTOR_OFFSET, axis=0)
    if np.abs(vectors).max() > motion.MAX_RANGE:
        raise CorruptStream("motion vector out of range")
    return vectors.reshape(rows, cols, 2)
