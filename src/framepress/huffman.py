"""Canonical, length-limited Huffman codes.

Only the code lengths are stored in the stream. Both sides derive the same
codes from them, so a table costs 14 bits per symbol in use.
"""

import heapq

import numpy as np

from .errors import CorruptStream

SYMBOL_BITS = 10
ALPHABET = 1 << SYMBOL_BITS
MAX_LENGTH = 16


def code_lengths(counts):
    """Return {symbol: length} for a {symbol: count} mapping."""
    if len(counts) == 1:
        return {symbol: 1 for symbol in counts}
    while True:
        # The symbol list doubles as a tie-breaker, which keeps this deterministic.
        heap = [(count, [symbol]) for symbol, count in counts.items()]
        heapq.heapify(heap)
        lengths = dict.fromkeys(counts, 0)
        while len(heap) > 1:
            count_a, a = heapq.heappop(heap)
            count_b, b = heapq.heappop(heap)
            for symbol in a + b:
                lengths[symbol] += 1
            heapq.heappush(heap, (count_a + count_b, a + b))
        if max(lengths.values()) <= MAX_LENGTH:
            return lengths
        # Flattening the distribution shortens the longest codes.
        counts = {symbol: count // 2 + 1 for symbol, count in counts.items()}


def canonical(lengths):
    """Return [(symbol, length, code)] ordered by (length, symbol)."""
    table = []
    code = previous = 0
    for length, symbol in sorted((n, s) for s, n in lengths.items()):
        code <<= length - previous
        table.append((symbol, length, code))
        code += 1
        previous = length
    return table


def write_symbols(writer, symbols, extra_values=None, extra_widths=None):
    """Write a table, then each symbol followed by its raw extra bits."""
    used, counts = np.unique(symbols, return_counts=True)
    table = canonical(code_lengths(dict(zip(used.tolist(), counts.tolist()))))

    writer.write(len(table), SYMBOL_BITS + 1)
    codes = np.zeros(ALPHABET, dtype=np.int64)
    lengths = np.zeros(ALPHABET, dtype=np.int64)
    for symbol, length, code in table:
        writer.write(symbol << 4 | length - 1, SYMBOL_BITS + 4)
        codes[symbol], lengths[symbol] = code, length

    values, widths = codes[symbols], lengths[symbols]
    if extra_values is not None:
        values = values << extra_widths | extra_values
        widths = widths + extra_widths
    writer.write_many(values, widths)


class SymbolReader:
    """Decodes one symbol per table lookup instead of walking a tree."""

    def __init__(self, reader):
        self._reader = reader
        lengths = {}
        for _ in range(reader.read(SYMBOL_BITS + 1)):
            entry = reader.read(SYMBOL_BITS + 4)
            lengths[entry >> 4] = (entry & 15) + 1
        if not lengths:
            raise CorruptStream("empty code table")

        self._width = max(lengths.values())
        self._lookup = [None] * (1 << self._width)
        for symbol, length, code in canonical(lengths):
            if code >> length:
                raise CorruptStream("oversubscribed code table")
            span = 1 << (self._width - length)
            self._lookup[code * span : (code + 1) * span] = [(symbol, length)] * span

    def next(self):
        entry = self._lookup[self._reader.peek(self._width)]
        if entry is None:
            raise CorruptStream("invalid code")
        self._reader.skip(entry[1])
        return entry[0]
