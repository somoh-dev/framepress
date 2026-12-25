"""Reading and writing ordinary video files through OpenCV."""

from pathlib import Path

import cv2

# FFV1 is lossless, so .avi and .mkv output shows exactly what was decoded.
_FOURCC = {".avi": "FFV1", ".mkv": "FFV1", ".mp4": "mp4v"}


class VideoSource:
    def __init__(self, path):
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise OSError(f"cannot open video: {path}")
        self.fps = self._capture.get(cv2.CAP_PROP_FPS) or 25.0

    def __iter__(self):
        try:
            while True:
                ok, frame = self._capture.read()
                if not ok:
                    return
                yield frame
        finally:
            self._capture.release()


class VideoSink:
    def __init__(self, path, fps, width, height):
        suffix = Path(path).suffix.lower()
        if suffix not in _FOURCC:
            raise ValueError(f"output must end in one of: {', '.join(_FOURCC)}")
        fourcc = cv2.VideoWriter_fourcc(*_FOURCC[suffix])
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self._writer.isOpened():
            raise OSError(f"cannot write video: {path}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._writer.release()

    def write(self, frame):
        self._writer.write(frame)
