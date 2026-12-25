import argparse
import sys
from itertools import islice
from pathlib import Path

from . import bench, container, synth
from .codec import Decoder, Encoder
from .errors import CorruptStream
from .video import VideoSink, VideoSource


def encode(args):
    source = VideoSource(args.input)
    encoder = Encoder(args.quality, args.key_interval, args.search_range)
    header = None
    raw = 0
    with open(args.output, "wb") as stream:
        for frame in source:
            if header is None:
                height, width = frame.shape[:2]
                header = container.Header(width, height, source.fps, 0, args.quality)
                stream.write(header.pack())
            container.write_frame(stream, *encoder.encode(frame))
            header.frames += 1
            raw += frame.nbytes
        if header is None:
            raise OSError(f"no frames in {args.input}")
        size = stream.tell()
        # The frame count is only known now, so fill in the header again.
        stream.seek(0)
        stream.write(header.pack())
    print(f"{header.frames} frames, {size / 1024:.1f} KiB, {raw / size:.0f}x smaller than raw RGB")


def decode(args):
    with open(args.input, "rb") as stream:
        header = container.read_header(stream)
        decoder = Decoder(header.height, header.width, header.quality)
        with VideoSink(args.output, header.fps, header.width, header.height) as sink:
            for kind, payload in container.read_frames(stream, header.frames):
                sink.write(decoder.decode(kind, payload))
    print(f"{header.frames} frames written to {args.output}")


def run_bench(args):
    frames = list(islice(VideoSource(args.input), args.frames))
    if not frames:
        raise OSError(f"no frames in {args.input}")
    curves = bench.run(frames)
    print(f"{'':24}{'quality':>8}{'bits/pixel':>12}{'PSNR':>8}")
    for name, points in curves.items():
        for quality, rate, value in points:
            print(f"{name:24}{quality:8}{rate:12.3f}{value:8.2f}")
    if args.plot:
        bench.plot(curves, args.plot)


def demo(args):
    height, width = 240, 320
    with VideoSink(args.output, 25, width, height) as sink:
        for frame in synth.frames(args.frames, width, height):
            sink.write(frame)


def build_parser():
    parser = argparse.ArgumentParser(prog="framepress", description="A small video codec.")
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("encode", help="compress a video to .fpv")
    command.add_argument("input", type=Path)
    command.add_argument("output", type=Path)
    command.add_argument("-q", "--quality", type=int, default=50, help="1-100 (default: 50)")
    command.add_argument("--key-interval", type=int, default=30, help="frames between key frames")
    command.add_argument("--search-range", type=int, default=8, help="motion search in pixels, 0-15")
    command.set_defaults(run=encode)

    command = commands.add_parser("decode", help="turn .fpv back into .avi, .mkv or .mp4")
    command.add_argument("input", type=Path)
    command.add_argument("output", type=Path)
    command.set_defaults(run=decode)

    command = commands.add_parser("bench", help="compare quality and size with JPEG")
    command.add_argument("input", type=Path)
    command.add_argument("--frames", type=int, default=60, help="frames to use (default: 60)")
    command.add_argument("--plot", type=Path, help="save a chart to this file")
    command.set_defaults(run=run_bench)

    command = commands.add_parser("demo", help="generate a test clip")
    command.add_argument("output", type=Path)
    command.add_argument("--frames", type=int, default=60)
    command.set_defaults(run=demo)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (CorruptStream, OSError, RuntimeError, ValueError) as error:
        print(f"framepress: {error}", file=sys.stderr)
        return 1
    return 0
