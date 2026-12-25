"""The .fpv file format. All integers are little-endian.

Header (18 bytes):  magic "FPV1", width u16, height u16, frame rate in
                    millihertz u32, frame count u32, quality u8, reserved u8
Each frame:         kind u8, payload size u32, payload
"""

import struct
from dataclasses import dataclass

from .errors import CorruptStream

MAGIC = b"FPV1"
_HEADER = struct.Struct("<4sHHIIBx")
_FRAME = struct.Struct("<BI")


@dataclass
class Header:
    width: int
    height: int
    fps: float
    frames: int
    quality: int

    def pack(self):
        return _HEADER.pack(
            MAGIC, self.width, self.height, round(self.fps * 1000), self.frames, self.quality
        )


def write_frame(stream, kind, payload):
    stream.write(_FRAME.pack(kind, len(payload)))
    stream.write(payload)


def read_header(stream):
    magic, width, height, rate, frames, quality = _HEADER.unpack(_exactly(stream, _HEADER.size))
    if magic != MAGIC:
        raise CorruptStream("not an .fpv file")
    if not (width and height and rate and 1 <= quality <= 100):
        raise CorruptStream("invalid header")
    return Header(width, height, rate / 1000, frames, quality)


def read_frames(stream, count):
    for _ in range(count):
        kind, size = _FRAME.unpack(_exactly(stream, _FRAME.size))
        yield kind, _exactly(stream, size)


def _exactly(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise CorruptStream("file is truncated")
    return data
