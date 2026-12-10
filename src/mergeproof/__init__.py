"""Independent, explicit LoRA merge artifact checks."""
from ._version import __version__
from .verify import verify

__all__ = ['verify', '__version__']
