"""Memory space definitions for NNRT-L."""

from enum import Enum, auto


class MemorySpace(Enum):
    """Memory space enumeration for tensor location tracking.
    
    - TCM: Tightly Coupled Memory (func arguments, store destinations)
    - L2: L2 Buffer (load results, compute results)
    """
    TCM = auto()
    L2 = auto()
