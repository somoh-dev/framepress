"""framepress: a small motion-compensated video codec written in NumPy."""

from .codec import Decoder, Encoder
from .errors import CorruptStream

__all__ = ["CorruptStream", "Decoder", "Encoder"]
__version__ = "0.1.0"
