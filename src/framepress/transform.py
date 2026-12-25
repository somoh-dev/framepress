"""Block transform and quantisation, applied to every block of a plane at once."""

import numpy as np

N = 8


def _dct_matrix():
    freq, pos = np.mgrid[:N, :N]
    matrix = np.sqrt(2 / N) * np.cos(np.pi * freq * (2 * pos + 1) / (2 * N))
    matrix[0] /= np.sqrt(2)
    return matrix.astype(np.float32)


def _scan_order():
    """Flat block indices ordered from low to high frequency along diagonals."""
    def key(index):
        row, col = divmod(index, N)
        diagonal = row + col
        return diagonal, row if diagonal % 2 else col

    return np.array(sorted(range(N * N), key=key))


DCT = _dct_matrix()
SCAN = _scan_order()
UNSCAN = np.argsort(SCAN)


def split(plane):
    """(H, W) plane -> (blocks, 8, 8) in raster order."""
    h, w = plane.shape
    return plane.reshape(h // N, N, w // N, N).swapaxes(1, 2).reshape(-1, N, N)


def join(blocks, shape):
    h, w = shape
    return blocks.reshape(h // N, w // N, N, N).swapaxes(1, 2).reshape(h, w)


def step_sizes(quality, inter, chroma):
    """Quantiser step per coefficient.

    The base step halves about every 17 quality points. Steps grow linearly
    with frequency, where errors are harder to see. Motion-compensated
    residuals look more like noise than like image content, so they get a
    flatter curve.
    """
    base = 64 * 2 ** (-6 * quality / 100)
    slope = 0.08 if inter else 0.25
    row, col = np.mgrid[:N, :N]
    steps = base * (1 + slope * (row + col)) * (1.3 if chroma else 1.0)
    return np.maximum(steps, 1).astype(np.float32)


def forward(residual, steps, inter):
    """Residual plane -> quantised levels, shape (blocks, 64), in scan order."""
    scaled = DCT @ split(residual.astype(np.float32)) @ DCT.T / steps
    # Rounding down more often turns isolated +-1 levels into cheap zeros.
    bias = 1 / 3 if inter else 1 / 2
    levels = np.sign(scaled) * np.floor(np.abs(scaled) + bias)
    return levels.astype(np.int32).reshape(-1, N * N)[:, SCAN]


def inverse(levels, steps, shape):
    coefficients = levels[:, UNSCAN].reshape(-1, N, N) * steps
    return join(DCT.T @ coefficients.astype(np.float32) @ DCT, shape)
