"""Unified CoreParallelInfo definition.

This module provides a single definition of CoreParallelInfo that should be
used by both agops_backend.py and numpy_backend.py to ensure consistency.

Previously, CoreParallelInfo was defined separately in:
- codegen/agops_backend.py (class-based)
- codegen/numpy_backend.py (dataclass-based)

This consolidation ensures that both backends share the same semantics.
"""

from dataclasses import dataclass
from typing import Optional, List


@dataclass
class CoreParallelInfo:
    """Information about core-level parallel distribution.

    Records how a tensor is distributed across cores. This is used by:
    - LoadStoreLoweringPass: To compute L2 distribution strides
    - AgopsBackend: To generate correct SHJob kernels
    - NumpyBackend: To simulate core-parallel execution
    - DMAStrideComputePass: To compute correct stride patterns

    Attributes:
        core_axis: Which axis is distributed across cores (typically 0 after CoreSplit)
        core_num: Number of cores (typically 4)
        core_map: Optional bitmask for active cores (default 1 means all cores)

    Example:
        For a tensor distributed across 4 cores on axis 0:
        - Shape before CoreSplit: [256, 256]
        - Shape after CoreSplit: [4, 64, 256] (core_axis=0, core_num=4)
        - Each core sees: [64, 256]
    """
    core_axis: int
    core_num: int
    core_map: int = 1  # Bitmask for active cores, 1 means all cores active

    def clone(self) -> 'CoreParallelInfo':
        """Create a copy of this parallel info."""
        return CoreParallelInfo(
            core_axis=self.core_axis,
            core_num=self.core_num,
            core_map=self.core_map
        )

    @property
    def is_distributed(self) -> bool:
        """Check if tensor is distributed across multiple cores."""
        return self.core_num > 1

    def get_local_shape(self, global_shape: tuple, axis: Optional[int] = None) -> tuple:
        """Compute local (per-core) shape from global shape.

        Args:
            global_shape: Global tensor shape including core dimension
            axis: Override axis (default uses self.core_axis)

        Returns:
            Local shape without core dimension
        """
        ax = axis if axis is not None else self.core_axis
        if ax < 0 or ax >= len(global_shape):
            return global_shape
        return global_shape[:ax] + global_shape[ax+1:]

    def get_global_shape(self, local_shape: tuple, axis: Optional[int] = None) -> tuple:
        """Compute global shape from local (per-core) shape.

        Args:
            local_shape: Local tensor shape without core dimension
            axis: Override axis (default uses self.core_axis)

        Returns:
            Global shape with core dimension inserted
        """
        ax = axis if axis is not None else self.core_axis
        return local_shape[:ax] + (self.core_num,) + local_shape[ax:]

    def __repr__(self) -> str:
        return f"CoreParallelInfo(core_axis={self.core_axis}, core_num={self.core_num}, core_map={self.core_map})"


def create_default_core_parallel(core_num: int = 4, core_axis: int = 0) -> CoreParallelInfo:
    """Create a default CoreParallelInfo for typical 4-core configuration.

    Args:
        core_num: Number of cores (default 4)
        core_axis: Axis for core distribution (default 0)

    Returns:
        CoreParallelInfo instance
    """
    return CoreParallelInfo(core_axis=core_axis, core_num=core_num)
