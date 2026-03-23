"""Common utilities for NNRT-L compilation pipeline.

This module provides shared utilities to ensure consistency between
the IR printer and backend code generation, as per CLAUDE.md guidelines:

"IR一致性保证" (IR Consistency Guarantee):
- Printer IR output must match backend's actual data handling
- Symbolic expressions must use same logic in both printer and backend
- Cannot have printer showing one value, backend seeing another

Modules:
- core_parallel: Unified CoreParallelInfo definition
- stride_utils: Unified stride computation for DMA operations
- tensor_converter: Tensor → KlTensorType conversion utilities
"""

from .core_parallel import CoreParallelInfo
from .stride_utils import (
    StrideCompute,
    DMA_UNITS,
    L2_SIZE_PER_CORE,
    compute_l2_strides,
    compute_tcm_strides,
    to_dma_unit,
    is_contiguous,
)
from .tensor_converter import TensorConverter, extract_tensor_info

__all__ = [
    # Core parallel
    'CoreParallelInfo',
    # Stride utilities
    'StrideCompute',
    'DMA_UNITS',
    'L2_SIZE_PER_CORE',
    'compute_l2_strides',
    'compute_tcm_strides',
    'to_dma_unit',
    'is_contiguous',
    # Tensor converter
    'TensorConverter',
    'extract_tensor_info',
]
