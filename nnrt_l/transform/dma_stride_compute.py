"""DMA Stride Compute Pass.

This pass computes the correct src/dst strides for DMA operations (KlRDMA/KlWDMA)
based on the tensor layout transformations (reshape, transpose, subview, etc.).

Hardware Architecture:
- Single DMA engine and single TCM (Tightly Coupled Memory)
- Multiple L2 caches (one per core, typically 4 cores)
- For RDMA: DMA reads ALL data from TCM, distributes to 4 cores' L2 via dst_strides
- For WDMA: DMA gathers from 4 cores' L2, writes to TCM

This pass should be run after LoadStoreLoweringPass.
"""

from typing import List, Optional, Any
from ..ir.pass_manager import FunctionPass
from ..ir.kl import KlRDMA, KlWDMA, KlTensorType

# Import unified stride utilities
from ..common.stride_utils import (
    DMA_UNITS, L2_SIZE_PER_CORE, L2_STRIDE_UNITS,
    resolve_value, to_dma_unit,
    StrideCompute,
)

# Import BracketExpr for creating symbolic expressions
try:
    from AGOPS.utility.task.expression import BracketExpr
    _HAS_BRACKET_EXPR = True
except ImportError:
    _HAS_BRACKET_EXPR = False


class DMAStrideComputePass(FunctionPass):
    """Pass that computes correct strides for DMA operations.

    Uses MLIR-style runOnOperation() API with walk-based traversal.
    Delegates stride computation to stride_utils.StrideCompute.
    """

    def __init__(self, core_num: int = 4, elem_bytes: int = 2):
        """Initialize pass.

        Args:
            core_num: Number of cores (default 4)
            elem_bytes: Element size in bytes (default 2 for fp16)
        """
        super().__init__("DMAStrideComputePass")
        self._core_num = core_num
        self._elem_bytes = elem_bytes
        self._stride_compute = StrideCompute(
            core_num=core_num, elem_bytes=elem_bytes
        )

    def runOnOperation(self) -> None:
        """Execute pass on a single function using walk mechanism."""
        func = self.getOperation()

        def process_rdma(op):
            self._process_rdma(op)
            return None

        def process_wdma(op):
            self._process_wdma(op)
            return None

        func.walk_ops(KlRDMA, process_rdma)
        func.walk_ops(KlWDMA, process_wdma)

    def _process_rdma(self, rdma: KlRDMA) -> None:
        """Process RDMA (TCM -> L2): compute src and dst strides."""
        # Skip NOC operations (strides set by NocCommLoweringPass)
        if rdma.noc_op_kind is not None:
            return

        # Compute src_strides (TCM side) - based on element_stride continuity
        src_type = rdma.src_type
        src_strides = self._compute_tcm_strides_from_layout(src_type)
        if src_strides:
            self._update_src_strides(rdma, src_strides)

        # Compute dst_strides (L2 side) - based on core distribution
        dst_type = rdma.dst_type
        dst_strides = self._compute_l2_strides(dst_type)
        if dst_strides:
            self._update_dst_strides(rdma, dst_strides)

    def _process_wdma(self, wdma: KlWDMA) -> None:
        """Process WDMA (L2 -> TCM): compute src and dst strides."""
        # Skip NOC operations (strides set by NocCommLoweringPass)
        if wdma.noc_op_kind is not None:
            return

        # Compute src_strides (L2 side) - based on core distribution
        src_type = wdma.src_type
        src_strides = self._compute_wdma_src_l2_strides(src_type)
        if src_strides:
            self._update_src_strides(wdma, src_strides)

        # Compute dst_strides (TCM side) - based on element_stride continuity
        dst_type = wdma.dst_type
        dst_strides = self._compute_tcm_strides_from_layout(dst_type)
        if dst_strides:
            self._update_dst_strides(wdma, dst_strides)

    def _compute_l2_strides(self, kl_type: KlTensorType) -> Optional[List]:
        """Compute L2 strides, delegating to StrideCompute."""
        if kl_type is None or not kl_type.shape:
            return None

        # If already has strides, resolve constexpr values
        if kl_type.stride:
            return self._resolve_strides(kl_type.stride)

        shape = list(kl_type.shape)
        core_axis, core_num = self._find_core_dimension(kl_type, shape)

        if core_axis is not None and core_num > 1:
            resolved_shape = tuple(resolve_value(s) for s in shape)
            # Check all dimensions are numeric
            if all(isinstance(d, (int, float)) and not isinstance(d, bool)
                   for d in resolved_shape[core_axis + 1:]):
                return self._stride_compute.compute_l2_strides_from_global_shape(
                    resolved_shape, core_axis, self._elem_bytes
                )
        return None

    def _compute_wdma_src_l2_strides(self, kl_type: KlTensorType) -> Optional[List]:
        """Compute WDMA src_strides on L2 side.

        WDMA src_strides keeps existing explicit remap strides unchanged.
        For auto-computed L2 pattern on core-split tensors:
        - len0: contiguous payload after core axis in DMA units
        - len1: core count (core-axis iteration count)
        - len2: product of dimensions before core axis
        - str1: fixed per-core L2 stride (2048 DMA units)
        - str2: per-repeat step in source (len0)
        """
        if kl_type is None or not kl_type.shape:
            return None

        # Keep explicit strides unchanged.
        if kl_type.stride:
            return self._resolve_strides(kl_type.stride)

        base = self._compute_l2_strides(kl_type)
        if base is None:
            return None

        shape = list(kl_type.shape)
        core_axis, core_num = self._find_core_dimension(kl_type, shape)
        if core_axis is None or core_num <= 1:
            return base

        prefix = [resolve_value(d) for d in shape[:core_axis]]
        suffix = [resolve_value(d) for d in shape[core_axis + 1:]]
        if not suffix or not all(
            isinstance(d, (int, float)) and not isinstance(d, bool) for d in suffix
        ):
            return base
        if not all(isinstance(d, (int, float)) and not isinstance(d, bool) for d in prefix):
            return base

        prefix = [int(d) for d in prefix]
        suffix = [int(d) for d in suffix]

        contiguous_elements = 1
        for d in suffix:
            contiguous_elements *= d
        len0 = max(1, (contiguous_elements * self._elem_bytes) // DMA_UNITS)

        len2 = 1
        for d in prefix:
            len2 *= d

        str2 = len0 if len2 > 1 else 0
        return [[len0, core_num, len2, 1], [1, L2_STRIDE_UNITS, str2, 0]]

    def _compute_tcm_strides_from_layout(self, kl_type: KlTensorType) -> Optional[List]:
        """Compute TCM strides based on element_stride continuity.

        This method checks if the data in TCM is contiguous. If not, it computes
        the stride pattern needed for DMA to perform strided access.

        The computation is independent of "core" concept - it purely looks at
        the memory layout described by element_stride.

        Args:
            kl_type: The KlTensorType describing the TCM tensor

        Returns:
            Stride configuration [[len0, len1, 1, 1], [str0, str1, 0, 0]] or None if contiguous

        Example:
            shape = (4, 1, 16, 16), element_stride = [(16*%m), 256, 16, 1]
            - Expected contiguous stride for dim 0: 1*16*16 = 256
            - Actual stride: (16*%m) != 256, so non-contiguous at dim 0
            - Result: [[4, 4, 1, 1], [1, (16*%m)/64, 0, 0]]
              where 4 = 256*2/128 (contiguous part in DMA units)
              and (16*%m)/64 = (16*%m)*2/128 (jump stride in DMA units)
        """
        if kl_type is None or not kl_type.shape:
            return None

        element_stride = getattr(kl_type, 'element_stride', None)
        if not element_stride:
            return None  # No element_stride, assume contiguous

        shape = list(kl_type.shape)
        if len(shape) != len(element_stride):
            return None

        # Find discontinuity point by checking from last dim to first
        # Contiguous means: stride[i] == product(shape[i+1:])
        expected_stride = 1
        discontinuity_axis = None

        for i in range(len(shape) - 1, -1, -1):
            actual_stride = resolve_value(element_stride[i])
            dim_size = resolve_value(shape[i])

            # Skip size-1 dimensions (stride doesn't matter)
            if dim_size == 1:
                expected_stride *= dim_size
                continue

            # Check if stride matches expected contiguous value
            if isinstance(actual_stride, (int, float)) and isinstance(expected_stride, (int, float)):
                if actual_stride != expected_stride:
                    discontinuity_axis = i
                    break
            else:
                # Symbolic stride - check if it could be non-contiguous
                # For symbolic, we assume non-contiguous if stride is symbolic
                discontinuity_axis = i
                break

            expected_stride *= dim_size

        if discontinuity_axis is None:
            return None  # Fully contiguous, no stride needed

        # Compute contiguous part size (dimensions after discontinuity_axis)
        contiguous_elements = 1
        for i in range(discontinuity_axis + 1, len(shape)):
            dim_val = resolve_value(shape[i])
            if isinstance(dim_val, (int, float)) and not isinstance(dim_val, bool):
                contiguous_elements *= int(dim_val)
            else:
                return None  # Symbolic dimension in contiguous part, cannot compute

        contiguous_bytes = contiguous_elements * self._elem_bytes
        contiguous_dma_units = max(1, contiguous_bytes // DMA_UNITS)

        # Jump count is the size of discontinuity dimension
        jump_count = resolve_value(shape[discontinuity_axis])
        if not isinstance(jump_count, (int, float)) or isinstance(jump_count, bool):
            return None  # Symbolic jump count

        jump_count = int(jump_count)

        # Jump stride from element_stride at discontinuity point
        jump_stride_elements = element_stride[discontinuity_axis]
        jump_stride_dma = to_dma_unit(jump_stride_elements, self._elem_bytes, DMA_UNITS)

        return [[contiguous_dma_units, jump_count, 1, 1], [1, jump_stride_dma, 0, 0]]

    def _find_core_dimension(self, kl_type: KlTensorType,
                             shape: List) -> tuple:
        """Find core dimension axis and core count.

        Returns:
            (core_axis, core_num) or (None, 1)
        """
        if kl_type.core_map is not None:
            return kl_type.core_map.axis, kl_type.core_map.core_num

        if len(shape) > 0:
            first_dim = resolve_value(shape[0])
            if first_dim == self._core_num:
                return 0, first_dim

        return None, 1

    def _resolve_strides(self, strides: List) -> List:
        """Resolve constexpr values in strides."""
        if strides is None:
            return None

        if not isinstance(strides, (list, tuple)) or len(strides) != 2:
            return strides

        resolved = []
        for row in strides:
            if isinstance(row, (list, tuple)):
                resolved.append([resolve_value(v) for v in row])
            else:
                resolved.append(resolve_value(row))
        return resolved

    def _update_dst_strides(self, dma_op, strides) -> None:
        """Update DMA operation's dst_strides attribute."""
        dma_op.dst_strides = strides

    def _update_src_strides(self, dma_op, strides) -> None:
        """Update DMA operation's src_strides attribute."""
        dma_op.src_strides = strides
