"""Core dimension interfaces for IR operations.

These interfaces define how operations participate in core dimension
materialization during the CoreDimMaterializePass.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..value import Value


class CoreDimAdjustable(ABC):
    """Interface for operations that need adjustment when core dimension is added.

    Operations that have axis/shape parameters affected by core dimension insertion
    should implement this interface.

    Two methods:
    - adjust_for_core_dim: Adjust operation parameters (axis indices, etc.)
    - adjust_result_for_core_dim: Adjust result type (insert core_num at core_axis)

    Example:
        class Subview(UnaryOp, CoreDimAdjustable):
            def adjust_for_core_dim(self, core_num, core_axis):
                # Insert 0 at core_axis in offsets, core_num in sizes
                offsets = list(self.offsets)
                sizes = list(self.sizes)
                self.offsets = offsets[:core_axis] + [0] + offsets[core_axis:]
                self.sizes = sizes[:core_axis] + [core_num] + sizes[core_axis:]
    """

    # Declare expected attributes from implementing classes
    res: Optional['Value']

    @abstractmethod
    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Adjust operation parameters for core dimension insertion at specified axis.

        Args:
            core_num: Number of cores
            core_axis: The axis where core dimension is inserted
        """
        pass

    def adjust_result_for_core_dim(self, core_num: int, core_axis: int):
        """Adjust result type for core dimension insertion.

        Default implementation inserts core_num at core_axis position.
        Override for special handling (e.g., Reshape, CoreMerge).

        For L2 results (compute operations), uses contiguous stride.
        For TCM/view results, inherits stride from operand.

        Args:
            core_num: Number of cores
            core_axis: The axis where core dimension is inserted
        """
        from ...types.tensor_impl import infer_stride_continuous

        # Use get_results() to handle multiple results
        results = self.get_results() if hasattr(self, 'get_results') else []
        if not results and self.res is not None:
            results = [self.res]

        for result in results:
            self._adjust_single_result_for_core_dim(result, core_num, core_axis, infer_stride_continuous)

    def _adjust_single_result_for_core_dim(self, result, core_num, core_axis, infer_stride_continuous):
        """Adjust a single result value for core dimension."""
        res_type = result.type

        if result.get_tensor() is None:
            return

        # Check if already adjusted (core_dim_axis >= 0 means in core view)
        if isinstance(res_type.core_dim_axis, int) and res_type.core_dim_axis >= 0:
            return

        # Insert core_num at core_axis position
        old_shape = list(res_type.shape)
        new_shape = old_shape[:core_axis] + [core_num] + old_shape[core_axis:]
        res_type.shape = new_shape

        # Determine if result is in L2 - compute operations produce contiguous L2 results
        from ...types.memory_space import MemorySpace
        loc = getattr(res_type, 'loc', None)
        is_l2_result = loc == MemorySpace.L2

        if is_l2_result:
            # Compute operations produce contiguous L2 results
            res_type.stride = infer_stride_continuous(new_shape)
        elif res_type.stride:
            # View operations preserve stride relationship from operand
            core_stride = self._get_operand_core_stride(core_axis)
            old_stride = list(res_type.stride)
            res_type.stride = old_stride[:core_axis] + [core_stride] + old_stride[core_axis:]

        # Mark as adjusted
        res_type.core_dim_axis = core_axis

    def _get_operand_core_stride(self, core_axis: int):
        """Get core dimension stride from operand.

        Args:
            core_axis: The axis where core dimension is located

        Returns:
            The core stride from operand, or 0 if not found
        """
        # Access operands from implementing class
        operands = getattr(self, 'operands', [])
        for operand in operands:
            if operand is None:
                continue
            tensor = operand.get_tensor() if hasattr(operand, 'get_tensor') else None
            if tensor and hasattr(tensor, 'stride') and tensor.stride:
                # Get core_dim_axis from operand's tensor
                op_core_axis = getattr(tensor, 'core_dim_axis', None)
                # Unwrap constexpr if needed
                if hasattr(op_core_axis, 'value'):
                    op_core_axis = op_core_axis.value
                if isinstance(op_core_axis, int) and op_core_axis >= 0:
                    if op_core_axis < len(tensor.stride):
                        return tensor.stride[op_core_axis]
        return 0  # Fallback


class CoreDimStateChanger:
    """Interface for operations that change core dimension state.

    Operations like CoreMerge (removes core dim) and CoreBroadcast (restores core dim)
    implement this to handle their result's core_dim_axis state.

    The core dimension state flows through the IR:
    - After CoreSplit: core_dim_axis = original parallel axis (in core view)
    - After CoreMerge: core_dim_axis = None (merged mode)
    - After CoreBroadcast: core_dim_axis = original axis (back to core view)

    Example:
        class CoreMerge(CoreCommOp, CoreDimStateChanger):
            def get_result_core_dim_state(self, core_num, core_axis):
                return None  # Merged mode
    """

    def get_result_core_dim_state(self, core_num: int, core_axis: int = None):
        """Return the core_dim_axis value for the result.

        Override this method to specify the core dimension state after
        this operation executes.

        Args:
            core_num: Number of cores
            core_axis: The axis where core dimension was in the operand

        Returns:
            int: axis index if result has core dimension
            None: if result is in merged mode (no core dimension)
        """
        return core_axis if core_axis is not None else 0  # Default: preserve core_axis
