"""NNRT-L based vector operators.

This module provides vector operators implemented using the NNRT-L DSL.
These implementations offer a more readable and maintainable code compared
to the original vector operators.

Usage:
    Set environment variable USE_NNRTL=1 to use these implementations.
"""

from .add import AddTask
from .rms_norm import RMSNormTask
