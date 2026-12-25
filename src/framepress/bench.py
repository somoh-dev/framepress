"""Rate-distortion measurements against JPEG-compressing every frame."""

import cv2
import numpy as np

from .codec import Decoder, Encoder

QUALITIES = (10, 25, 40, 55, 70, 85)
VARIANTS = {
    "framepress": {},
    "without motion search": {"search_range": 0},
    "key frames only": {"key_interval": 1},
}


def psnr(squared_error):
    return float("inf") if squared_error == 0 else 10 * np.log10(255**2 / squared_error)


def squared_error(a, b):
    return np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)


def measure_codec(frames, quality, **options):
    """Return (bits per pixel, PSNR in dB) over the whole clip."""
    height, width = frames[0].shape[:2]
    encoder = Encoder(quality, **options)
    decoder = Decoder(height, width, quality)
    size, errors = 0, []
    for frame in frames:
        kind, payload = encoder.encode(frame)
        size += len(payload)
        errors.append(squared_error(frame, decoder.decode(kind, payload)))
    return 8 * size / (len(frames) * width * height), psnr(np.mean(errors))


def measure_jpeg(frames, quality):
    height, width = frames[0].shape[:2]
    options = [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    size, errors = 0, []
    for frame in frames:
        data = cv2.imencode(".jpg", frame, options)[1]
        size += len(data)
        errors.append(squared_error(frame, cv2.imdecode(data, cv2.IMREAD_COLOR)))
    return 8 * size / (len(frames) * width * height), psnr(np.mean(errors))


def run(frames, qualities=QUALITIES):
    """Return {name: [(quality, bits per pixel, PSNR)]}."""
    curves = {
        name: [(q, *measure_codec(frames, q, **options)) for q in qualities]
        for name, options in VARIANTS.items()
    }
    curves["JPEG per frame"] = [(q, *measure_jpeg(frames, q)) for q in qualities]
    return curves


def plot(curves, path):
    try:
        from matplotlib.figure import Figure
    except ImportError as error:
        raise RuntimeError("plotting needs matplotlib: pip install 'framepress[plot]'") from error

    figure = Figure(figsize=(7.5, 4.5), layout="constrained")
    axes = figure.subplots()
    styles = [("#2563eb", "o"), ("#0d9488", "s"), ("#d97706", "^"), ("#6b7280", "D")]
    for (name, points), (color, marker) in zip(curves.items(), styles):
        _, rate, quality = zip(*points)
        axes.plot(rate, quality, marker=marker, color=color, label=name, linewidth=2, markersize=5)
    axes.set_xscale("log")
    axes.set_xlabel("Bits per pixel (log scale)")
    axes.set_ylabel("PSNR (dB)")
    axes.grid(alpha=0.25, which="both")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False)
    figure.savefig(path, dpi=160)
