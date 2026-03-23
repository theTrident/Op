"""Unified stride computation utilities.

This module provides a single source of truth for stride computation logic,
ensuring consistency between:
- transform/stride_compute.py (basic utility)
- transform/dma_stride_compute.py (pass-level computation)
- codegen/agops_backend.py (L2 dst stride computation)
- ir/printer.py (stride display)

Hardware Architecture:
- DMA_UNITS: 128 bytes (DMA transfer unit)
- L2_SIZE_PER_CORE: 256KB per core
- L2 stride between cores: 256KB / 128 = 2048 DMA units

KL Stride Format:
- [[len0, len1, len2, len3], [str0, str1, str2, str3]]
- First array: lengths (shape dimensions, padded to 4)
- Second array: strides (element strides in DMA units, padded to 4)

For RDMA (TCM -> L2):
- src_strides: Read pattern from TCM (None if contiguous)
- dst_strides: Distribution pattern to 4 cores' L2

For WDMA (L2 -> TCM):
- src_strides: Gather pattern from 4 cores' L2
- dst_strides: Write pattern to TCM (None if contiguous)
"""

from typing import List, Tuple, Optional, Any, Union

from AGOPS.utility.task.expression import BracketExpr
from ..types.contiguity import is_row_major_contiguous

# Hardware constants
DMA_UNITS: int = 128  # DMA transfer unit in bytes
L2_SIZE_PER_CORE: int = 256 * 1024  # 256KB per core
L2_STRIDE_UNITS: int = L2_SIZE_PER_CORE // DMA_UNITS  # 2048


class StrideCompute:
    """Unified stride computation for DMA operations.

    This class provides methods to compute strides in the KL format
    for both TCM and L2 memory operations.
    """

    def __init__(self, dma_units: int = None, l2_size_per_core: int = None,
                 core_num: int = 4, elem_bytes: int = 2):
        """Initialize stride computer.

        Args:
            dma_units: DMA transfer unit in bytes (default 128)
            l2_size_per_core: L2 memory size per core (default 256KB)
            core_num: Number of cores (default 4)
            elem_bytes: Element size in bytes (default 2 for fp16)
        """
        self.dma_units = dma_units if dma_units is not None else DMA_UNITS
        self.l2_size_per_core = l2_size_per_core if l2_size_per_core is not None else L2_SIZE_PER_CORE
        self.core_num = core_num
        self.elem_bytes = elem_bytes

    def compute_l2_strides(self, local_shape: Tuple[int, ...],
                           core_num: int = None,
                           elem_bytes: int = None) -> List[List[int]]:
        """Compute L2 destination strides for core distribution.

        The L2 stride pattern enables DMA to correctly distribute data
        across multiple cores in L2 memory.

        Args:
            local_shape: Local shape (single core's data)
            core_num: Number of cores (default from init)
            elem_bytes: Element size in bytes (default from init)

        Returns:
            Stride configuration: [[len0, len1, 1, 1], [str0, str1, 0, 0]]
            - len0: Data size per core in DMA units
            - len1: Number of cores
            - str0: Stride within core (1, contiguous)
            - str1: Stride between cores (L2_SIZE_PER_CORE / DMA_UNITS = 2048)
        """
        if core_num is None:
            core_num = self.core_num
        if elem_bytes is None:
            elem_bytes = self.elem_bytes

        # Compute bytes per core
        bytes_per_core = elem_bytes
        for dim in local_shape:
            bytes_per_core *= dim

        # Compute stride values
        len0 = max(1, bytes_per_core // self.dma_units)
        len1 = core_num
        str0 = 1  # Contiguous within core
        str1 = self.l2_size_per_core // self.dma_units  # 2048 for 256KB

        return [[len0, len1, 1, 1], [str0, str1, 0, 0]]

    def compute_l2_strides_from_global_shape(self, global_shape: Tuple[int, ...],
                                              core_axis: int = 0,
                                              elem_bytes: int = None) -> List[List[int]]:
        """Compute L2 strides from global shape with core dimension.

        Args:
            global_shape: Global shape including core dimension
            core_axis: Axis representing core dimension
            elem_bytes: Element size in bytes

        Returns:
            Stride configuration
        """
        if len(global_shape) == 0:
            return None

        if elem_bytes is None:
            elem_bytes = self.elem_bytes

        core_num = global_shape[core_axis]

        # Compute bytes after core axis
        bytes_after_core = elem_bytes
        for i in range(core_axis + 1, len(global_shape)):
            bytes_after_core *= global_shape[i]

        len0 = max(1, bytes_after_core // self.dma_units)
        len1 = core_num
        str0 = 1
        str1 = self.l2_size_per_core // self.dma_units

        return [[len0, len1, 1, 1], [str0, str1, 0, 0]]

    # Alias for backward compatibility
    def compute_l2_strides_from_shape(self, global_shape: Tuple[int, ...],
                                       core_axis: int = 0,
                                       elem_bytes: int = 2) -> List[List[int]]:
        """Alias for compute_l2_strides_from_global_shape for backward compatibility."""
        return self.compute_l2_strides_from_global_shape(global_shape, core_axis, elem_bytes)

    def compute_tcm_strides(self, shape: Tuple[int, ...],
                            core_num: int = None,
                            core_stride: Any = None,
                            elem_bytes: int = None) -> Optional[List[List[Any]]]:
        """Compute TCM strides for DMA operations.

        TCM stride format:
        - [[data_per_core_dma_units, core_num, 1, 1], [1, core_stride_dma_units, 0, 0]]
        - data_per_core_dma_units = bytes_per_core / 128
        - core_stride_dma_units = core_stride_elements * elem_bytes / 128

        Args:
            shape: Tensor shape (global view with core dimension)
            core_num: Number of cores
            core_stride: Core-to-core stride in elements (may be symbolic)
            elem_bytes: Element size in bytes

        Returns:
            TCM stride format or None
        """
        if core_num is None:
            core_num = self.core_num
        if elem_bytes is None:
            elem_bytes = self.elem_bytes

        if not shape:
            return None

        # Find core dimension (typically axis 0 with core_num elements)
        core_axis = None
        resolved_shape = [resolve_value(s) for s in shape]

        if len(resolved_shape) > 0 and resolved_shape[0] == core_num:
            core_axis = 0

        if core_axis is not None and core_num > 1:
            # Compute data per core (all dimensions after core axis)
            data_elements = 1
            for i in range(core_axis + 1, len(resolved_shape)):
                dim_val = resolved_shape[i]
                if isinstance(dim_val, (int, float)) and not isinstance(dim_val, bool):
                    data_elements *= int(dim_val)
                else:
                    return None  # Symbolic dimension

            # Convert to DMA units
            data_bytes = data_elements * elem_bytes
            data_dma_units = max(1, data_bytes // self.dma_units)

            # Core stride in DMA units
            if core_stride is not None:
                core_stride_dma_units = to_dma_unit(core_stride, elem_bytes, self.dma_units)
            else:
                # Default: contiguous layout
                core_stride_dma_units = data_dma_units

            return [[data_dma_units, core_num, 1, 1], [1, core_stride_dma_units, 0, 0]]

        return None

    def validate_strides(self, strides: List[List[int]]) -> bool:
        """Validate stride configuration format.

        Args:
            strides: Stride configuration to validate

        Returns:
            True if valid, False otherwise
        """
        if strides is None:
            return True

        if not isinstance(strides, list) or len(strides) != 2:
            return False

        for stride_row in strides:
            if not isinstance(stride_row, list) or len(stride_row) != 4:
                return False

        return True


# Module-level convenience functions

def compute_l2_strides(local_shape: Tuple[int, ...],
                       core_num: int = 4,
                       elem_bytes: int = 2) -> List[List[int]]:
    """Compute L2 destination strides for core distribution.

    Args:
        local_shape: Local shape (single core's data)
        core_num: Number of cores
        elem_bytes: Element size in bytes

    Returns:
        Stride configuration: [[len0, len1, 1, 1], [str0, str1, 0, 0]]
    """
    return StrideCompute(core_num=core_num, elem_bytes=elem_bytes).compute_l2_strides(
        local_shape, core_num, elem_bytes
    )


def compute_tcm_strides(shape: Tuple[int, ...],
                        core_num: int = 4,
                        core_stride: Any = None,
                        elem_bytes: int = 2) -> Optional[List[List[Any]]]:
    """Compute TCM strides for DMA operations.

    Args:
        shape: Tensor shape (global view)
        core_num: Number of cores
        core_stride: Core-to-core stride in elements
        elem_bytes: Element size in bytes

    Returns:
        TCM stride format or None
    """
    return StrideCompute(core_num=core_num, elem_bytes=elem_bytes).compute_tcm_strides(
        shape, core_num, core_stride, elem_bytes
    )


def to_dma_unit(value: Any, elem_bytes: int = 2, dma_unit: int = 128) -> Any:
    """Convert element count to DMA unit (128 bytes).

    Formula: value_in_128bytes = value_in_elements * elem_bytes // 128

    Args:
        value: Value to convert (may be int or symbolic expression)
        elem_bytes: Element size in bytes
        dma_unit: DMA unit size in bytes (default 128)

    Returns:
        Converted value in DMA units
    """
    # Check for special values 0 and 1
    if isinstance(value, int):
        if value == 0 or value == 1:
            return value
        result = value * elem_bytes // dma_unit
        return result if result > 0 else 1

    # For symbolic expressions, create BracketExpr
    return BracketExpr(value * elem_bytes / dma_unit)


def is_contiguous(shape: List, strides: List) -> bool:
    """Check if tensor is contiguous (row-major layout).

    A tensor is contiguous if stride[i] = product(shape[i+1:]) for all i,
    ignoring core dimension (stride=0).

    Args:
        shape: Tensor shape
        strides: Tensor strides

    Returns:
        True if tensor is contiguous in memory
    """
    if not shape or not strides or len(shape) != len(strides):
        return False

    resolved_shape = [resolve_value(s) for s in shape]
    resolved_strides = [resolve_value(s) for s in strides]

    # Find and skip core dimension (stride=0)
    core_dim_idx = None
    for i, s in enumerate(resolved_strides):
        if s == 0:
            core_dim_idx = i
            break

    # Remove core dimension for contiguity check
    if core_dim_idx is not None:
        work_shape = resolved_shape[:core_dim_idx] + resolved_shape[core_dim_idx+1:]
        work_strides = resolved_strides[:core_dim_idx] + resolved_strides[core_dim_idx+1:]
    else:
        work_shape = resolved_shape
        work_strides = resolved_strides

    if not work_shape:
        return True  # Only core dimension, considered contiguous

    # Reuse shared row-major contiguity logic.
    # This utility keeps its conservative policy:
    # dynamic/unknown -> treat as non-contiguous.
    return is_row_major_contiguous(work_shape, work_strides) is True


def resolve_value(value: Any) -> Any:
    """Resolve a single value, handling constexpr and other types.

    Args:
        value: Value to resolve (may be int, constexpr, or symbolic)

    Returns:
        Resolved integer value or original value if symbolic
    """
    if isinstance(value, (int, float)):
        return value

    # Handle constexpr
    if hasattr(value, 'value'):
        inner = value.value
        if isinstance(inner, int):
            return inner
        return resolve_value(inner)

    # Handle string expressions - keep as-is
    if isinstance(value, str):
        return value

    return value


def format_stride_for_printer(strides: Optional[List[List[Any]]]) -> str:
    """Format stride configuration for IR printer output.

    This ensures the printer displays strides in the same format
    that the backend will process.

    Args:
        strides: Stride configuration [[lens], [strides]]

    Returns:
        Formatted string representation
    """
    if strides is None:
        return "none"

    if not isinstance(strides, list) or len(strides) != 2:
        return str(strides)

    lens = strides[0]
    strs = strides[1]

    def format_val(v):
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            return v
        if hasattr(v, '__str__'):
            return str(v)
        return str(v)

    lens_str = ", ".join(format_val(v) for v in lens)
    strs_str = ", ".join(format_val(v) for v in strs)

    return f"[[{lens_str}], [{strs_str}]]"
