"""Run-length coding of quantised blocks.

Every non-zero level becomes a symbol (zeros skipped, bit size) followed by
its magnitude bits. Every block ends with END, including full ones, so the
decoder never has to infer where a block stops.
"""

import numpy as np

from .errors import CorruptStream
from .huffman import SymbolReader, write_symbols

END = 0
COEFFICIENTS = 64


def write_blocks(writer, levels):
    block, index = np.nonzero(levels)
    level = levels[block, index].astype(np.int64)

    previous = np.concatenate([[-1], index[:-1]])
    starts_block = np.concatenate([[True], block[1:] != block[:-1]])[: len(block)]
    previous = np.where(starts_block, -1, previous[: len(block)])
    run = index - previous - 1
    size = np.frexp(np.abs(level).astype(np.float64))[1].astype(np.int64)

    # Token i is preceded by one END for each block before its own.
    slots = np.arange(len(block)) + block
    total = len(block) + len(levels)
    symbols = np.full(total, END, dtype=np.int64)
    values = np.zeros(total, dtype=np.int64)
    widths = np.zeros(total, dtype=np.int64)
    symbols[slots] = run << 4 | size
    values[slots] = np.where(level > 0, level, level + (1 << size) - 1)
    widths[slots] = size
    write_symbols(writer, symbols, values, widths)


def read_blocks(reader, count):
    symbols = SymbolReader(reader)
    levels = np.zeros((count, COEFFICIENTS), dtype=np.int32)
    for block in range(count):
        index = -1
        while (symbol := symbols.next()) != END:
            size = symbol & 15
            index += (symbol >> 4) + 1
            if index >= COEFFICIENTS or size == 0:
                raise CorruptStream("block data out of range")
            value = reader.read(size)
            if not value >> (size - 1):
                value -= (1 << size) - 1
            levels[block, index] = value
    return levels
