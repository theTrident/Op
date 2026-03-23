"""Core Dimension Materialize Pass.

This pass eliminates core_parallel operations and materializes core dimensions
by inserting explicit CoreSplit operations.

The transformation:
1. Eliminates core_parallel operations
2. Inserts CoreSplit operations to convert tile view to core-level global view
3. Lifts inner operations to the outer block
4. Remaps operands to use CoreSplit results

The core dimension is inserted at the original parallel axis position to maintain
consistent semantics with the user's code.

Example:
    Before:
        %7: tensor<(m/16)x8x16x16>  // tile view
        nnrt.parallel([%7, ...]) level = "core", num = 4, axis = [1, ...] {
          ^entry(%10: tensor<(m/16)x2x16x16>, ...):  // local view
            %13 = nnrt.subview(%10) ...
        }

    After:
        %7: tensor<(m/16)x8x16x16>  // tile view (unchanged)
        %7_split = nnrt.core_split(%7) axis = 1, num = 4
        // result: tensor<(m/16)x4x2x16x16> with core_dim_axis = 1
        %13 = nnrt.subview(%7_split) ...  // operates on split tensor

Usage:
    from AGOPS.nnrt_l.ir.pass_manager import PassManager
    from AGOPS.nnrt_l.transform import CoreDimMaterializePass

    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.run(module)
"""

from ..ir.pass_manager import (
    FunctionPass, PatternRewriter, RewritePattern,
    RewritePatternSet, applyOpPatternsGreedily
)
from ..ir.node import (
    Func, Parallel, For, If, CoreSplit,
    CoreDimAdjustable, CoreDimStateChanger,
    MakeTensorView,
)
from ..common.utils import is_list_like
from ..types import Tensor, CORE_DIM_UNPROCESSED


class CoreParallelEliminationPattern(RewritePattern):
    """MLIR-style pattern to eliminate core_parallel and insert CoreSplit.

    This pattern matches core_parallel operations and rewrites them by:
    1. Creating CoreSplit operations for each operand
    2. Using replaceAllUsesWith to remap block_arg uses to CoreSplit results
    3. Inlining the body operations

    Core dimension adjustment is handled by CoreDimAdjustmentPattern,
    which is applied by the framework's recursive traversal.

    Usage:
        patterns = RewritePatternSet()
        populateCoreParallelEliminationPatterns(patterns)
        applyOpPatternsGreedily(func, patterns)
    """

    def match_and_rewrite(self, op, rewriter: PatternRewriter) -> bool:
        """Match core_parallel and rewrite to CoreSplit + inlined ops."""
        # Match: only core_parallel operations
        if not isinstance(op, Parallel) or op.level != "core":
            return False

        core_num = op.num
        core_axis = is_list_like(op.parallel_axis)
        parent_block = op.parent_block

        # Mark MakeTensorView operations inside core_parallel body
        # This must be done before inlining, while we still have context
        self._mark_make_tensor_view_in_core_body(op, core_num)

        # Step 1: Create CoreSplit operations and replace block_arg uses
        for i, block_arg in enumerate(op.block_args):
            outer_operand = op.operands[i]
            axis = core_axis[i]

            split_res_type = self._compute_core_split_result_type(outer_operand.type, axis, core_num)
            core_split = CoreSplit(operand=outer_operand, axis=axis, num=core_num, res_type=split_res_type)

            # Insert CoreSplit before core_parallel
            parent_block.insert_before(op, [core_split])

            # MLIR-style: replace all uses of block_arg with CoreSplit result
            block_arg.replaceAllUsesWith(core_split.res)

        # Step 2: Inline body regions before core_parallel
        for region in op.body:
            rewriter.inline_region_before(region, parent_block, op)

        # Step 3: Erase the core_parallel op
        rewriter.erase_op(op)

        return True

    def _compute_core_split_result_type(self, input_type: Tensor, axis: int, core_num: int) -> Tensor:
        """Compute result type for CoreSplit operation.

        The core dimension is inserted at the original axis position, not at axis 0.
        This preserves the original axis semantics for downstream operations.
        """
        old_shape = list(input_type.shape)
        old_stride = list(input_type.stride)

        split_dim = old_shape[axis]
        local_dim = split_dim // core_num
        # Insert core_num and local_dim at axis position
        new_shape = old_shape[:axis] + [core_num, local_dim] + old_shape[axis+1:]

        res_type = Tensor(shape=new_shape)
        # Core dimension stride = local_dim * original_axis_stride
        # This represents the distance between consecutive cores' data
        core_stride = local_dim * old_stride[axis]
        new_stride = old_stride[:axis] + [core_stride, old_stride[axis]] + old_stride[axis+1:]
        res_type.stride = new_stride
        res_type.offset = input_type.offset
        res_type.dtype = input_type.dtype
        res_type.addr = input_type.addr
        res_type.core_dim_axis = axis  # Core dim is at original axis position
        # CoreSplit materializes explicit core dim from the original logical axis.
        res_type.core_split_logical_axis = axis
        res_type.core_split_explicit_axis = axis + 1

        return res_type

    def _mark_make_tensor_view_in_core_body(self, parallel_op, core_num):
        """Mark MakeTensorView operations inside core_parallel body.

        Sets in_core_view=True and core_num on the result tensor,
        so CoreDimAdjustmentPattern can add core dimension later.
        """
        def mark_callback(op):
            if isinstance(op, MakeTensorView):
                if op.res is not None:
                    tensor = op.res.get_tensor()
                    if tensor is not None:
                        tensor.in_core_view = True
                        tensor.core_num = core_num
            return None  # Continue walking

        parallel_op.walk(mark_callback)


class CoreDimAdjustmentPattern(RewritePattern):
    """MLIR-style pattern to adjust core dimensions for operations.

    Follows MLIR principle: types are immutable. Instead of mutating types,
    we create new operations with the correct result types.

    Relies on fixed-point iteration: if operand not yet processed, skip and retry.

    core_dim_axis states:
    - CORE_DIM_UNPROCESSED (-1): not yet processed
    - int >= 0: in core view, core dimension at this axis
    - None: merged mode, no core dimension
    """

    @staticmethod
    def _unwrap_constexpr(value):
        """Unwrap constexpr to get the underlying value."""
        from ..types.dtype import constexpr
        if isinstance(value, constexpr):
            return value.value
        return value

    @staticmethod
    def _clear_split_metadata(tensor: Tensor) -> None:
        """Clear core split source-axis metadata on tensor."""
        tensor.core_split_logical_axis = None
        tensor.core_split_explicit_axis = None

    @classmethod
    def _compute_split_explicit_axis(cls, split_logical_axis: int, core_axis: int) -> int:
        """Compute explicit split axis from logical split axis and core axis."""
        return split_logical_axis + (1 if split_logical_axis >= core_axis else 0)

    @classmethod
    def _apply_split_metadata(cls, tensor: Tensor, split_logical_axis: int, core_axis: int) -> None:
        """Apply split metadata and recompute explicit axis for current core axis."""
        tensor.core_split_logical_axis = split_logical_axis
        tensor.core_split_explicit_axis = cls._compute_split_explicit_axis(split_logical_axis, core_axis)

    def _get_operand_split_logical_axis(self, op):
        """Get split logical axis metadata from first valid tensor operand."""
        for operand in op.operands:
            if operand is None or isinstance(operand, list):
                continue
            tensor = operand.get_tensor()
            if tensor is None:
                continue
            split_logical_axis = getattr(tensor, "core_split_logical_axis", None)
            if split_logical_axis is not None:
                return self._unwrap_constexpr(split_logical_axis)
        return None

    def match_and_rewrite(self, op, rewriter: PatternRewriter) -> bool:
        # Skip control flow
        if isinstance(op, (Parallel, For, If)):
            return False

        # Skip if already processed
        if self._is_result_processed(op):
            return False

        # Special case: MakeTensorView has no operands, uses in_core_view marker
        # MakeTensorView is special because it has no res_type parameter - it creates
        # its result type from shape/dtype attributes directly
        if isinstance(op, MakeTensorView):
            return self._handle_make_tensor_view(op, rewriter)

        # Get operand's core_dim state
        operand_state = self._get_operand_core_state(op)

        # If operand not yet processed, skip and wait for next iteration
        if operand_state == CORE_DIM_UNPROCESSED:
            return False

        # Handle CoreDimStateChanger specially (they change the state)
        if isinstance(op, CoreDimStateChanger):
            return self._handle_state_changer(op, operand_state, rewriter)

        # For CoreDimAdjustable ops with custom adjust_result_for_core_dim logic:
        # Clone with original type first, then let the adjust methods modify the clone
        if isinstance(op, CoreDimAdjustable) and operand_state is not None:
            return self._handle_core_dim_adjustable(op, operand_state, rewriter)

        # For regular ops: compute new type and replace
        new_res_type = self._compute_new_res_type(op, operand_state)
        if new_res_type is None:
            return False

        # MLIR-style: clone op with new type, replace, erase
        return self._replace_with_new_type(op, new_res_type, rewriter)

    def _is_result_processed(self, op) -> bool:
        """Check if op's result has been processed (core_dim_axis != -1)."""
        if op.res is None:
            return True  # No result to process
        res = op.res[0] if isinstance(op.res, list) else op.res
        if res is None:
            return True
        tensor = res.get_tensor()
        if tensor is None:
            return True
        axis = self._unwrap_constexpr(tensor.core_dim_axis)
        return axis != CORE_DIM_UNPROCESSED

    def _get_operand_core_state(self, op):
        """Get core_dim state from first valid operand.

        Returns:
            CORE_DIM_UNPROCESSED (-1): operand not yet processed
            None: operand in merged mode
            (core_axis, core_num): operand in core view
        """
        for operand in op.operands:
            if operand is None or isinstance(operand, list):
                continue
            tensor = operand.get_tensor()
            if tensor is None:
                continue

            axis = self._unwrap_constexpr(tensor.core_dim_axis)
            if axis == CORE_DIM_UNPROCESSED:
                return CORE_DIM_UNPROCESSED  # Not yet processed
            if axis is None:
                return None  # Merged mode
            # Core view: return (axis, core_num)
            core_num = tensor.shape[axis]
            return (axis, core_num)

        return CORE_DIM_UNPROCESSED  # No valid operand

    def _compute_new_res_type(self, op, operand_state):
        """Compute new result type with core dimension (without modifying original).

        This method computes the new type that should be used for the result,
        following MLIR's immutable type principle.

        Args:
            op: The operation to compute new result type for
            operand_state: None (merged mode) or (core_axis, core_num) tuple

        Returns:
            New Tensor type with correct core dimension, or None if no result
        """
        from ..types.tensor_impl import infer_stride_continuous
        from ..types.memory_space import MemorySpace

        if op.res is None:
            return None

        res = op.res[0] if isinstance(op.res, list) else op.res
        if res is None:
            return None

        old_tensor = res.get_tensor()
        if old_tensor is None:
            return None

        # Clone the tensor type
        new_tensor = old_tensor.clone()
        split_logical_axis = self._get_operand_split_logical_axis(op)

        if operand_state is None:
            # Merged mode: just set core_dim_axis = None
            new_tensor.core_dim_axis = None
            self._clear_split_metadata(new_tensor)
        else:
            # Core view: insert core dimension
            core_axis, core_num = operand_state
            old_shape = list(new_tensor.shape)

            # Check if core dim already exists
            if core_axis < len(old_shape) and old_shape[core_axis] == core_num:
                new_tensor.core_dim_axis = core_axis
            else:
                # Insert core dimension
                new_shape = old_shape[:core_axis] + [core_num] + old_shape[core_axis:]
                new_tensor.shape = new_shape

                # Update stride
                loc = getattr(new_tensor, 'loc', None)
                if loc == MemorySpace.L2:
                    new_tensor.stride = infer_stride_continuous(new_shape)
                elif new_tensor.stride:
                    core_stride = self._get_operand_core_stride(op, core_axis)
                    old_stride = list(new_tensor.stride)
                    new_tensor.stride = old_stride[:core_axis] + [core_stride] + old_stride[core_axis:]

                new_tensor.core_dim_axis = core_axis

            # Propagate split source-axis metadata through core-view ops.
            if split_logical_axis is None:
                self._clear_split_metadata(new_tensor)
            else:
                self._apply_split_metadata(new_tensor, split_logical_axis, core_axis)

        return new_tensor

    def _replace_with_new_type(self, op, new_res_type, rewriter: PatternRewriter) -> bool:
        """MLIR-style: clone op with new type, replace all uses, erase old op.

        Args:
            op: The operation to replace
            new_res_type: The new result type
            rewriter: PatternRewriter for making changes

        Returns:
            True if replacement was made
        """
        # Clone op with new result type
        new_op = op.clone_with_new_res_type(new_res_type)

        # Insert new op before old op
        if op.parent_block:
            op.parent_block.insert_before(op, [new_op])

        # Replace all uses of old result with new result
        if op.res is not None:
            old_res = op.res[0] if isinstance(op.res, list) else op.res
            new_res = new_op.res[0] if isinstance(new_op.res, list) else new_op.res
            if old_res is not None and new_res is not None:
                old_res.replaceAllUsesWith(new_res)

        # Erase old op
        rewriter.erase_op(op)

        return True

    def _handle_core_dim_adjustable(self, op, operand_state, rewriter: PatternRewriter) -> bool:
        """Handle CoreDimAdjustable ops with MLIR-style replacement.

        For ops that implement CoreDimAdjustable interface with custom
        adjust_result_for_core_dim() logic (like Load, Reduce, Reshape):
        1. Clone with original type
        2. Call adjust_for_core_dim() on clone (adjusts parameters)
        3. Call adjust_result_for_core_dim() on clone (adjusts result type)
        4. Replace old op's uses with clone's result
        5. Erase old op

        This approach lets custom logic in adjust_result_for_core_dim() work
        while still following MLIR's principle of not mutating the original op.

        Args:
            op: CoreDimAdjustable operation
            operand_state: (core_axis, core_num) tuple
            rewriter: PatternRewriter for making changes

        Returns:
            True if replacement was made
        """
        if op.res is None:
            return False

        res = op.res[0] if isinstance(op.res, list) else op.res
        if res is None:
            return False

        old_tensor = res.get_tensor()
        if old_tensor is None:
            return False

        core_axis, core_num = operand_state
        split_logical_axis = self._get_operand_split_logical_axis(op)

        # Clone with original type (will be modified by adjust methods)
        original_type = old_tensor.clone()
        new_op = op.clone_with_new_res_type(original_type)

        # Call adjust methods on the clone
        # adjust_for_core_dim modifies operation parameters (like axis indices)
        new_op.adjust_for_core_dim(core_num, core_axis)
        # adjust_result_for_core_dim modifies the clone's result type
        new_op.adjust_result_for_core_dim(core_num, core_axis)

        # Insert new op before old op
        if op.parent_block:
            op.parent_block.insert_before(op, [new_op])

        # Replace all uses of old result with new result
        old_res = op.res[0] if isinstance(op.res, list) else op.res
        new_res = new_op.res[0] if isinstance(new_op.res, list) else new_op.res
        if old_res is not None and new_res is not None:
            new_tensor = new_res.get_tensor() if hasattr(new_res, "get_tensor") else None
            if new_tensor is not None:
                result_core_axis = self._unwrap_constexpr(getattr(new_tensor, "core_dim_axis", None))
                if split_logical_axis is None or result_core_axis is None:
                    self._clear_split_metadata(new_tensor)
                else:
                    self._apply_split_metadata(new_tensor, split_logical_axis, result_core_axis)
            old_res.replaceAllUsesWith(new_res)

        # Erase old op
        rewriter.erase_op(op)

        return True

    def _handle_state_changer(self, op, operand_state, rewriter: PatternRewriter) -> bool:
        """Handle CoreMerge and CoreBroadcast with MLIR-style replacement.

        Args:
            op: CoreDimStateChanger operation
            operand_state: None (merged mode) or (core_axis, core_num) tuple
            rewriter: PatternRewriter for making changes

        Returns:
            True if replacement was made
        """
        from ..ir.node import CoreBroadcast, CoreMerge

        if op.res is None:
            return False

        res = op.res[0] if isinstance(op.res, list) else op.res
        if res is None:
            return False

        old_tensor = res.get_tensor()
        if old_tensor is None:
            return False

        # Clone the tensor type
        new_tensor = old_tensor.clone()

        if isinstance(op, CoreMerge):
            # CoreMerge: result enters merged mode
            new_tensor.core_dim_axis = None
            self._clear_split_metadata(new_tensor)

        elif isinstance(op, CoreBroadcast):
            # CoreBroadcast: result re-enters core view
            # Fixed semantic: core dimension is always at axis 0
            core_axis = 0
            if operand_state is None:
                core_num = 4  # Default for target hardware
            else:
                _, core_num = operand_state

            old_shape = list(new_tensor.shape)
            # INSERT core_num at axis 0
            new_shape = [core_num] + old_shape
            new_tensor.shape = new_shape

            # Core stride is 0 for broadcast (all cores see same data)
            if new_tensor.stride:
                old_stride = list(new_tensor.stride)
                new_tensor.stride = [0] + old_stride

            new_tensor.core_dim_axis = core_axis
            split_logical_axis = self._get_operand_split_logical_axis(op)
            if split_logical_axis is None:
                self._clear_split_metadata(new_tensor)
            else:
                self._apply_split_metadata(new_tensor, split_logical_axis, core_axis)

        # MLIR-style replacement
        return self._replace_with_new_type(op, new_tensor, rewriter)

    def _handle_make_tensor_view(self, op, rewriter: PatternRewriter) -> bool:
        """Handle MakeTensorView with MLIR-style replacement.

        MakeTensorView is special - it creates its result type from shape/dtype
        attributes directly, not from a res_type parameter.
        """
        if op.res is None:
            return False

        tensor = op.res.get_tensor()
        if tensor is None:
            return False

        if not getattr(tensor, 'in_core_view', False):
            return False  # Not in core view

        # Compute new type with core dimension
        core_num = getattr(tensor, 'core_num', 4)
        new_tensor = tensor.clone()
        old_shape = list(new_tensor.shape)

        split_from_axis = getattr(op, "split_from_axis", 0)
        split_from_axis = self._unwrap_constexpr(split_from_axis)
        if not isinstance(split_from_axis, int):
            raise TypeError(
                f"MakeTensorView split_from_axis must be int or constexpr[int], got {type(split_from_axis).__name__}"
            )
        logical_rank = len(old_shape)
        if logical_rank <= 0:
            raise ValueError("MakeTensorView in core view requires rank >= 1 to materialize split metadata")
        if split_from_axis < 0:
            split_from_axis += logical_rank
        if split_from_axis < 0 or split_from_axis >= logical_rank:
            raise ValueError(
                f"MakeTensorView split_from_axis out of range: {split_from_axis} for logical rank {logical_rank}"
            )

        core_axis = getattr(op, "core_axis", None)
        if core_axis is None:
            # Default: materialize core axis at the split axis position.
            core_axis = split_from_axis
        else:
            core_axis = self._unwrap_constexpr(core_axis)
            if not isinstance(core_axis, int):
                raise TypeError(
                    f"MakeTensorView core_axis must be int or constexpr[int], got {type(core_axis).__name__}"
                )

        final_rank = len(old_shape) + 1
        if core_axis < 0:
            core_axis += final_rank
        if core_axis < 0 or core_axis >= final_rank:
            raise ValueError(
                f"MakeTensorView core_axis out of range: {core_axis} for final rank {final_rank}"
            )

        # Materialize an explicit core dimension at core_axis. split_from_axis
        # records which logical axis this core dimension is split from.
        new_tensor.shape = old_shape[:core_axis] + [core_num] + old_shape[core_axis:]
        if new_tensor.stride:
            old_stride = list(new_tensor.stride)
            # Local L2 views are per-core address spaces, so the materialized core dimension
            # is a broadcast-style virtual axis with stride 0.
            new_tensor.stride = old_stride[:core_axis] + [0] + old_stride[core_axis:]
        new_tensor.core_dim_axis = core_axis
        new_tensor.core_num = core_num
        self._apply_split_metadata(new_tensor, split_from_axis, core_axis)

        return self._replace_with_new_type(op, new_tensor, rewriter)

    def _get_operand_core_stride(self, op, core_axis):
        """Get core stride from operand."""
        for operand in op.operands:
            if operand is None:
                continue
            tensor = operand.get_tensor()
            if tensor and tensor.stride and core_axis < len(tensor.stride):
                return tensor.stride[core_axis]
        return 0


def populateCoreParallelEliminationPatterns(patterns: RewritePatternSet) -> None:
    """Populate patterns for core_parallel elimination (MLIR-style).

    This function adds all patterns needed to eliminate core_parallel operations
    and materialize core dimensions.

    Patterns added:
    - CoreParallelEliminationPattern: eliminates core_parallel, inserts CoreSplit
    - CoreDimAdjustmentPattern: adjusts core dimensions for all operations

    Args:
        patterns: RewritePatternSet to populate

    Usage:
        patterns = RewritePatternSet()
        populateCoreParallelEliminationPatterns(patterns)
        applyOpPatternsGreedily(func, patterns)
    """
    patterns.add(CoreParallelEliminationPattern())
    patterns.add(CoreDimAdjustmentPattern())


class CoreDimMaterializePass(FunctionPass):
    """Pass that converts nnrt-l local view to tile-level global view.

    This pass eliminates core_parallel operations and inserts explicit
    CoreSplit operations to convert tile view to global view with core dimension.

    The core dimension is inserted at the original parallel axis position,
    preserving the original axis semantics for downstream operations.

    Implementation uses MLIR-style RewritePatterns:
    - CoreParallelEliminationPattern: eliminates core_parallel, inserts CoreSplit
    - CoreDimAdjustmentPattern: adjusts core dimensions (applied recursively by framework)

    View transformation example:
        Before: tensor<(m/16)x8x16x16> (tile view, axis=1 is parallel dim)
        After CoreSplit: tensor<(m/16)x4x2x16x16> (core_dim at axis=1)
    """

    def __init__(self):
        super().__init__("CoreDimMaterializePass")

    def run_on_function(self, func: Func) -> bool:
        """Execute pass using MLIR-style Pattern rewriting.

        Uses two patterns:
        1. CoreParallelEliminationPattern: eliminates core_parallel, inserts CoreSplit
        2. CoreDimAdjustmentPattern: adjusts core dimensions (recursively applied)
        """
        patterns = RewritePatternSet()
        populateCoreParallelEliminationPatterns(patterns)
        return applyOpPatternsGreedily(func, patterns)
