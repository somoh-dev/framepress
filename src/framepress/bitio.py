"""Packing variable-length fields into bytes and reading them back."""

import numpy as np

from .errors import CorruptStream

MAX_PEEK = 32


class BitWriter:
    def __init__(self):
        self._values = []
        self._widths = []

    def write(self, value, width):
        self.write_many([value], [width])

    def write_many(self, values, widths):
        self._values.append(np.asarray(values, dtype=np.int64))
        self._widths.append(np.asarray(widths, dtype=np.int64))

    def getvalue(self):
        values = np.concatenate(self._values)
        widths = np.concatenate(self._widths)
        ends = np.cumsum(widths)
        # One entry per output bit: how far its field must be shifted right.
        shifts = ends.repeat(widths) - 1 - np.arange(ends[-1])
        bits = (values.repeat(widths) >> shifts) & 1
        return np.packbits(bits.astype(np.uint8)).tobytes()


class BitReader:
    def __init__(self, data):
        self.position = 0
        self._length = 8 * len(data)
        padded = np.frombuffer(data + bytes(5), dtype=np.uint8).astype(np.int64)
        # windows[i] holds bytes i..i+4, enough for 32 bits at any bit offset.
        windows = np.zeros(len(data) + 1, dtype=np.int64)
        for i in range(5):
            windows = windows << 8 | padded[i : i + len(windows)]
        self._windows = windows.tolist()

    def peek(self, width):
        """Return the next bits without consuming them, zero-padded at the end."""
        window = self._windows[self.position >> 3]
        return window >> (40 - width - (self.position & 7)) & ((1 << width) - 1)

    def skip(self, width):
        self.position += width
        if self.position > self._length:
            raise CorruptStream("unexpected end of frame data")

    def read(self, width):
        value = self.peek(width)
        self.skip(width)
        return value
