import numpy as np
import pytest

from framepress import motion, transform
from framepress.bitio import BitReader, BitWriter
from framepress.coefficients import read_blocks, write_blocks
from framepress.errors import CorruptStream
from framepress.huffman import MAX_LENGTH, SymbolReader, code_lengths, write_symbols


def roundtrip_blocks(levels):
    writer = BitWriter()
    write_blocks(writer, levels)
    return read_blocks(BitReader(writer.getvalue()), len(levels))


def test_bit_fields_roundtrip():
    rng = np.random.default_rng(0)
    widths = rng.integers(1, 33, 500)
    values = [int(rng.integers(0, 1 << w)) for w in widths]
    writer = BitWriter()
    writer.write_many(values, widths)
    reader = BitReader(writer.getvalue())
    assert [reader.read(int(w)) for w in widths] == values


def test_reading_past_the_end_fails():
    with pytest.raises(CorruptStream):
        BitReader(b"\xff").read(9)


def test_dct_is_orthonormal():
    np.testing.assert_allclose(transform.DCT @ transform.DCT.T, np.eye(8), atol=1e-6)


def test_scan_visits_low_frequencies_first():
    assert sorted(transform.SCAN) == list(range(64))
    diagonals = [i // 8 + i % 8 for i in transform.SCAN]
    assert diagonals == sorted(diagonals)


def test_split_and_join_are_inverse():
    plane = np.arange(48 * 32).reshape(48, 32)
    np.testing.assert_array_equal(transform.join(transform.split(plane), plane.shape), plane)


def test_code_lengths_are_limited_and_decodable():
    fibonacci = [1, 1]
    while len(fibonacci) < 30:
        fibonacci.append(sum(fibonacci[-2:]))
    lengths = code_lengths(dict(enumerate(fibonacci)))
    assert max(lengths.values()) <= MAX_LENGTH
    assert sum(2.0**-n for n in lengths.values()) <= 1


@pytest.mark.parametrize("symbols", [[5], [5, 5, 5], [0, 1023, 0, 7, 7, 7]])
def test_symbols_roundtrip(symbols):
    writer = BitWriter()
    write_symbols(writer, np.array(symbols))
    reader = SymbolReader(BitReader(writer.getvalue()))
    assert [reader.next() for _ in symbols] == symbols


@pytest.mark.parametrize("density", [0, 0.02, 0.5, 1])
def test_blocks_roundtrip(density):
    rng = np.random.default_rng(1)
    levels = rng.integers(-4080, 4081, (50, 64)) * (rng.random((50, 64)) < density)
    np.testing.assert_array_equal(roundtrip_blocks(levels), levels)


def test_full_blocks_next_to_sparse_ones():
    levels = np.zeros((4, 64), dtype=int)
    levels[0] = levels[3] = np.arange(1, 65)
    levels[1, 63] = -1
    np.testing.assert_array_equal(roundtrip_blocks(levels), levels)


def test_motion_search_finds_a_known_shift():
    rng = np.random.default_rng(2)
    reference = rng.integers(0, 256, (64, 96), dtype=np.uint8)
    current = np.roll(reference, (3, -5), axis=(0, 1))
    vectors = motion.estimate(current, reference, 8)
    assert (vectors[1:-1, 1:-1] == (-3, 5)).all()
    predicted = motion.compensate(reference, vectors, 16)
    np.testing.assert_array_equal(predicted[16:-16, 16:-16], current[16:-16, 16:-16])
