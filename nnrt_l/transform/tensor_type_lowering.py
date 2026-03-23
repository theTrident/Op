"""Tensor Type Lowering Pass.

This pass converts High IR Tensor types to KlTensorType.

The transformation:
1. Converts all Tensor types to KlTensorType
2. Determines MemoryLocation (TCM/L2)
3. Preserves address and dtype information

Note: strides and core_map are computed by later passes.

This pass should be run after CoreDimMaterializePass.

Usage:
    from AGOPS.nnrt_l.ir.pass_manager import PassManager
    from AGOPS.nnrt_l.transform import TensorTypeLoweringPass

    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.run(module)
"""

from typing import Dict, Any
from ..ir.pass_manager import FunctionPass
from ..ir.node import Func, Load, Store
from ..ir.kl.types import KlTensorType, MemoryLocation, CoreMapping
from ..types import Tensor
from ..types.tensor import CORE_DIM_UNPROCESSED
from ..types.memory_space import MemorySpace


class TensorTypeLoweringPass(FunctionPass):
    """Pass that converts Tensor types to KlTensorType.

    This pass transforms High IR tensor types to Kl-IR tensor types.

    Key features:
    1. Converts all Tensor types to KlTensorType
    2. Maps MemorySpace to MemoryLocation
    3. Preserves address and dtype information

    Note: strides and core_map are computed by later passes.
    """

    def __init__(self):
        """Initialize pass."""
        super().__init__("TensorTypeLoweringPass")
        self._converted_types: Dict[int, KlTensorType] = {}  # id(Tensor) -> KlTensorType

    def run_on_function(self, func: Func) -> bool:
        """Execute pass in strict SSA style.

        Instead of mutating Value.type in place, this pass creates new SSA Values
        (function args and op results) with lowered types, replaces all uses, and
        updates operation result storage accordingly.
        """
        self._converted_types = {}
        modified = False

        if self._convert_function_arguments_ssa(func):
            modified = True

        def _convert_op(op):
            nonlocal modified
            if op is func:
                return None
            if self._convert_operation_results_ssa(op):
                modified = True
            return None

        # Post-order traversal guarantees nested results are rewritten bottom-up.
        func.walk(_convert_op)
        return modified

    def _convert_function_arguments_ssa(self, func: Func) -> bool:
        """Lower function arguments by creating new SSA values (no in-place type edit)."""
        from ..ir.value import OpResult

        modified = False
        for i, old_arg in enumerate(list(func.arg_values)):
            if old_arg is None or not isinstance(old_arg.type, Tensor):
                continue
            if isinstance(old_arg.type, KlTensorType):
                continue

            kl_type = self._convert_tensor_type(old_arg.type, is_func_arg=True)
            new_type = kl_type.clone() if hasattr(kl_type, "clone") else kl_type
            new_arg = OpResult(value_type=new_type, owner_op=func, result_number=i)

            if getattr(old_arg, "source_name", None) is not None:
                new_arg.source_name = old_arg.source_name

            old_arg.replaceAllUsesWith(new_arg)
            func.arg_values[i] = new_arg
            modified = True

        return modified

    def _convert_operation_results_ssa(self, op: Any) -> bool:
        """Lower op results by replacing each Tensor-typed result with a new OpResult."""
        if not hasattr(op, "get_results") or not hasattr(op, "_replace_result"):
            return False

        old_results = list(op.get_results())
        modified = False

        for idx, old_res in enumerate(old_results):
            if old_res is None:
                continue
            old_type = getattr(old_res, "type", None)
            if not isinstance(old_type, Tensor):
                continue
            if isinstance(old_type, KlTensorType):
                continue

            kl_type = self._convert_tensor_type(old_type, stmt=op)
            new_type = kl_type.clone() if hasattr(kl_type, "clone") else kl_type
            new_res = op._replace_result(new_type, idx)
            if new_res is None:
                continue

            if getattr(old_res, "source_name", None) is not None:
                new_res.source_name = old_res.source_name

            old_res.replaceAllUsesWith(new_res)
            self._rewrite_block_arg_alias(op, old_res, new_res)
            modified = True

        return modified

    @staticmethod
    def _rewrite_block_arg_alias(op: Any, old_res: Any, new_res: Any) -> None:
        """Keep Parallel.block_args alias list in sync when its OpResult is replaced."""
        block_args = getattr(op, "block_args", None)
        if not isinstance(block_args, list):
            return
        for i, arg in enumerate(block_args):
            if arg is old_res:
                block_args[i] = new_res

    def _convert_tensor_type(self, tensor: Tensor, is_func_arg: bool = False,
                             stmt: Any = None) -> KlTensorType:
        """Convert a High IR Tensor to KlTensorType.

        Args:
            tensor: High IR Tensor type
            is_func_arg: True if this is a function argument
            stmt: The statement that defines this tensor (for context)

        Returns:
            Converted KlTensorType
        """
        # Check cache
        tensor_id = id(tensor)
        if tensor_id in self._converted_types:
            return self._converted_types[tensor_id]

        # Get shape (convert to tuple)
        shape = tuple(tensor.shape) if tensor.shape else ()

        # Get dtype and address (must be set by frontend, checked in Operation.__init__)
        dtype = tensor.dtype
        addr = tensor.addr

        # Determine memory location
        location = self._get_memory_location(tensor, is_func_arg, stmt)

        # Get core_map from tensor.core_dim_axis
        core_map = self._get_core_map(tensor, shape)

        # Preserve High-IR element stride
        element_stride = getattr(tensor, 'stride', None)
        if element_stride is not None:
            element_stride = list(element_stride)  # Copy to avoid reference issues

        # Create KlTensorType (DMA stride computed by later passes)
        kl_type = KlTensorType(
            shape=shape,
            dtype=dtype,
            loc=location,
            addr=addr,
            offset=getattr(tensor, 'offset', None),  # Preserve element-level offset
            stride=None,  # DMA format, computed by later passes
            element_stride=element_stride,  # Preserve original element stride
            core_map=core_map,
            name=getattr(tensor, 'name', None),
        )

        # Cache result
        self._converted_types[tensor_id] = kl_type

        return kl_type

    def _get_core_map(self, tensor: Tensor, shape: tuple) -> CoreMapping:
        """Get CoreMapping from tensor's core_dim_axis.

        Args:
            tensor: High IR Tensor
            shape: Tensor shape (tuple)

        Returns:
            CoreMapping if tensor has core dimension, None otherwise
        """
        core_dim_axis = getattr(tensor, 'core_dim_axis', CORE_DIM_UNPROCESSED)

        # Skip if unprocessed or no core dimension
        if core_dim_axis == CORE_DIM_UNPROCESSED or core_dim_axis is None:
            return None

        # Validate axis is within shape bounds
        if core_dim_axis < 0 or core_dim_axis >= len(shape):
            return None

        # Prefer explicit metadata when available. This keeps core_num stable even if
        # some ops choose a different intermediate shape convention.
        core_num = getattr(tensor, "core_num", None)
        if not isinstance(core_num, int) or core_num <= 0:
            # Fallback to legacy implicit convention: shape[core_dim_axis] stores core_num
            core_num = shape[core_dim_axis]
        split_logical_axis, split_explicit_axis = self._extract_validated_core_split_axes(
            tensor=tensor,
            shape=shape,
            core_dim_axis=core_dim_axis,
        )

        return CoreMapping(
            axis=core_dim_axis,
            core_num=core_num,
            split_logical_axis=split_logical_axis,
            split_explicit_axis=split_explicit_axis,
        )

    def _extract_validated_core_split_axes(self, tensor: Tensor, shape: tuple, core_dim_axis: int):
        """Extract and validate core split source-axis metadata from tensor.

        Returns:
            Tuple(split_logical_axis, split_explicit_axis), both can be None.

        Raises:
            ValueError/TypeError when metadata is partially specified or inconsistent.
        """
        split_logical_axis = getattr(tensor, "core_split_logical_axis", None)
        split_explicit_axis = getattr(tensor, "core_split_explicit_axis", None)

        if split_logical_axis is None and split_explicit_axis is None:
            return None, None

        if split_logical_axis is None or split_explicit_axis is None:
            raise ValueError(
                "core split metadata must provide both core_split_logical_axis and core_split_explicit_axis"
            )
        if not isinstance(split_logical_axis, int) or not isinstance(split_explicit_axis, int):
            raise TypeError("core split metadata axes must be int values")

        logical_rank = len(shape) - 1
        if split_logical_axis < 0 or split_logical_axis >= logical_rank:
            raise ValueError(
                f"core_split_logical_axis={split_logical_axis} out of range for logical rank {logical_rank}"
            )
        if split_explicit_axis < 0 or split_explicit_axis >= len(shape):
            raise ValueError(
                f"core_split_explicit_axis={split_explicit_axis} out of range for rank {len(shape)}"
            )
        if split_explicit_axis == core_dim_axis:
            raise ValueError("core_split_explicit_axis cannot be the core dimension axis")

        expected_explicit = split_logical_axis + (
            1 if split_logical_axis >= core_dim_axis else 0
        )
        if split_explicit_axis != expected_explicit:
            raise ValueError(
                f"core split metadata mismatch: expected explicit axis {expected_explicit}, "
                f"got {split_explicit_axis} (logical={split_logical_axis}, core_axis={core_dim_axis})"
            )

        return split_logical_axis, split_explicit_axis

    def _get_memory_location(self, tensor: Tensor, is_func_arg: bool,
                             stmt: Any) -> MemoryLocation:
        """Determine memory location for tensor.

        Args:
            tensor: High IR Tensor
            is_func_arg: True if this is a function argument
            stmt: The statement that defines this tensor

        Returns:
            MemoryLocation enum value
        """
        # Check tensor's loc attribute
        loc = getattr(tensor, 'loc', None)

        if loc == MemorySpace.L2:
            return MemoryLocation.L2
        elif loc == MemorySpace.TCM:
            return MemoryLocation.TCM

        # Infer from context
        if is_func_arg:
            return MemoryLocation.TCM

        # Load results go to L2
        if stmt is not None and isinstance(stmt, Load):
            return MemoryLocation.L2

        # Store results come from TCM
        if stmt is not None and isinstance(stmt, Store):
            return MemoryLocation.TCM

        # Default to L2 for intermediate results
        return MemoryLocation.L2
