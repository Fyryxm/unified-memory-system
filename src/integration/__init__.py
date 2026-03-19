"""Integration layer - Framework adapters"""

from .openclaw import OpenClawMemory
from .standalone import StandaloneMemory

__all__ = ["OpenClawMemory", "StandaloneMemory"]