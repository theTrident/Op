"""Interface definitions for IR operations.

This module contains abstract base classes and interfaces that operations
can implement to participate in various transformations.
"""

from .core_dim import CoreDimAdjustable, CoreDimStateChanger

__all__ = [
    'CoreDimAdjustable',
    'CoreDimStateChanger',
]
