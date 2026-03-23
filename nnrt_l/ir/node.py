"""IR Node definitions for NNRT-L.

This module defines all IR operations, blocks, regions, and types.
For printing IR, use the IRPrinter class from printer.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, TypeVar, Type, Optional, Union, TYPE_CHECKING
from ..types import dtype as ty
from ..types.tensor import Tensor
from .value import Value, ConstantValue, OpResult, BlockArgument
from .operand import OpOperand
from .interface import CoreDimAdjustable, CoreDimStateChanger
from .walk import WalkResult, WalkOrder
from copy import copy

# Type variable for type-filtered walk
OpT = TypeVar('OpT', bound='Operation')


# ============================================================================
# Type System
# ============================================================================


class Type:
    """Base class for all IR types."""
    pass


class IndexType(Type):
    """Index type for loop indices."""

    def __str__(self):
        return "index"

    def __repr__(self):
        return "index"


class IntegerType(Type):
    """Integer type for scalar integer values."""

    def __init__(self, width=32, signed=True):
        self.width = width
        self.signed = signed

    def __str__(self):
        prefix = "i" if self.signed else "ui"
        return f"{prefix}{self.width}"

    def __repr__(self):
        return str(self)


# ============================================================================
# Value System (MLIR-style: no name storage in Values)
# ============================================================================


def reset_ssa_names():
    """Reset SSA name state (no-op for MLIR-style design).

    In the MLIR-style design, names are dynamically allocated during printing
    by AsmState, not stored in Values. This function is kept for backward
    compatibility but does nothing.
    """
    pass


def _normalize_constexpr_attr(value: Any) -> Any:
    """Recursively unwrap ty.constexpr values for IR attribute storage.

    Translator uses ``ty.constexpr`` heavily for compile-time evaluation. Once values
    are materialized as IR operation attributes, keeping the wrapper increases
    formatting/lowering/codegen complexity without preserving extra semantics.
    """
    if isinstance(value, ty.constexpr):
        return _normalize_constexpr_attr(value.value)
    if isinstance(value, list):
        return [_normalize_constexpr_attr(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalize_constexpr_attr(v) for v in value)
    if isinstance(value, dict):
        return {k: _normalize_constexpr_attr(v) for k, v in value.items()}
    return value


# ============================================================================
# Operation Base Class
# ============================================================================


class Operation(object):
    """Base class for all IR operations.

    Provides common functionality for parent tracking, similar to MLIR's Operation class.

    Use-Def Chain Support:
        Operations use OpOperand wrappers for operands, which automatically
        maintain the use-def chain. This enables replaceAllUsesWith() to work correctly.

    MLIR Alignment:
        - _operands: List[OpOperand] - wraps Value references
        - _results: List[OpResult] - operation results
        - get_operand(i), set_operand(i, v), get_operands() - operand access
        - get_result(i), get_num_results() - result access
    """

    def __init__(self):
        self.parent_block = None  # Will be set when added to a block
        self.sb = []  # Send barrier value (local)
        self.wb = []  # Wait barrier value (local)
        self.head_id = None  # Optional head address id for kernel barriers
        self.inter_sb = []  # Inter-tile set barrier
        self.inter_wb = []  # Inter-tile wait barrier
        self._operands = []  # List[OpOperand] - MLIR-style operand wrappers
        self._results = []   # List[OpResult] - MLIR-style results

    def __setattr__(self, name, value):
        """Normalize constexpr wrappers at IR storage boundary."""
        object.__setattr__(self, name, _normalize_constexpr_attr(value))

    # ========================================================================
    # Operand Management (MLIR-style)
    # ========================================================================

    def _add_operand(self, value: Value) -> None:
        """Add an operand, creating OpOperand wrapper.

        The OpOperand automatically adds itself to value's _uses list.

        Args:
            value: The Value to add as an operand
        """
        operand = OpOperand(self, len(self._operands), value)
        self._operands.append(operand)

    def get_operand(self, index: int) -> Value:
        """Get operand value at index.

        Args:
            index: Operand index

        Returns:
            The Value at the given index, or None if out of range
        """
        if 0 <= index < len(self._operands):
            return self._operands[index].get()
        return None

    def set_operand(self, index: int, value: Value) -> None:
        """Set operand value at index.

        The OpOperand automatically updates the use-def chain.

        Args:
            index: Operand index
            value: New Value to set
        """
        if 0 <= index < len(self._operands):
            self._operands[index].set(value)

    def get_operands(self) -> list:
        """Get all operand values.

        Returns:
            List of Values (not OpOperands)
        """
        return [op.get() for op in self._operands]

    def get_num_operands(self) -> int:
        """Get number of operands.

        Returns:
            Number of operands
        """
        return len(self._operands)

    @property
    def operands(self):
        """Get the list of operand values (backward compatible).

        Returns a list of Values, not OpOperands, for backward compatibility.
        """
        return self.get_operands()

    @operands.setter
    def operands(self, new_operands):
        """Set operands from a list of Values (backward compatible).

        Clears existing operands and adds new ones.
        """
        # Drop all existing operands
        for op_operand in self._operands:
            op_operand.drop()
        self._operands.clear()

        # Add new operands
        if new_operands:
            for value in new_operands:
                if value is not None:
                    self._add_operand(value)

    def set_operands(self, *operands):
        """Set operands with automatic use-def chain tracking.

        Args:
            *operands: Variable number of operand values.

        Example:
            op.set_operands(a, b, c)
        """
        self.operands = [op for op in operands if op is not None]

    # ========================================================================
    # Result Management (MLIR-style)
    # ========================================================================

    def _create_result(self, res_type) -> OpResult:
        """Create SSA result value as OpResult (MLIR-style, no name allocation).

        This ensures each operation owns its type independently,
        preventing shared reference bugs where modifying one op's type
        affects another op that shares the same type object.

        Names are not stored in Values - they are dynamically allocated
        during printing by AsmState. Operations can suggest names via
        get_asm_result_names() interface.

        Args:
            res_type: The type for the result

        Returns:
            The created OpResult
        """
        # Clone the type to ensure independence (MLIR-style)
        if hasattr(res_type, 'clone'):
            res_type = res_type.clone()
        result = OpResult(
            value_type=res_type,
            owner_op=self,
            result_number=len(self._results)
        )
        self._results.append(result)
        return result

    def get_result(self, index: int = 0) -> OpResult:
        """Get result at index.

        Args:
            index: Result index (default 0)

        Returns:
            The OpResult at the given index, or None if out of range
        """
        if 0 <= index < len(self._results):
            return self._results[index]
        return None

    def get_num_results(self) -> int:
        """Get number of results.

        Returns:
            Number of results
        """
        return len(self._results)

    @property
    def res(self):
        """Get primary result value (backward compatible).

        Always returns the first result, or None if no results.
        For operations with multiple results, use get_results() or get_result(i).
        """
        if len(self._results) == 0:
            return None
        return self._results[0]

    @res.setter
    def res(self, value):
        """Set result value(s) (backward compatible).

        For migration: allows direct assignment of Value/OpResult.
        If value is a list, sets all results.
        """
        if value is None:
            self._results = []
        elif isinstance(value, list):
            self._results = list(value)
        else:
            # Single value - ensure it's in the list
            if len(self._results) == 0:
                self._results = [value]
            else:
                self._results[0] = value

    def get_results(self):
        """Get all result values as a list.

        Returns:
            List of all result values.
        """
        return self._results

    def _replace_result(self, new_type, result_idx: int = 0) -> 'OpResult':
        """Replace a result with a new type, returning the new OpResult.

        This follows SSA rules: creates a new OpResult instead of modifying
        the existing one's type. The old result should be replaced using
        replaceAllUsesWith() after calling this method.

        Args:
            new_type: The new type for the result
            result_idx: Which result to replace (default 0)

        Returns:
            The new OpResult, or None if result_idx is out of range
        """
        from .value import OpResult

        # Get the old result
        if result_idx >= len(self._results):
            return None

        # Create new OpResult with new type (MLIR-style, no name)
        new_res = OpResult(
            value_type=new_type,
            owner_op=self,
            result_number=result_idx
        )

        # Update internal result storage
        self._results[result_idx] = new_res

        return new_res

    def _track_users(self, *operands):
        """Track use-def chains for operands.

        Note: This method is deprecated. Use set_operands() or _add_operand()
        instead, which automatically tracks users via OpOperand.
        """
        # No-op: use-def chain is now managed by OpOperand
        pass

    def get_parent_op(self):
        """Get the operation that contains this operation's parent region.

        Returns:
            The parent operation, or None if not in a block/region.
        """
        if self.parent_block is not None:
            return self.parent_block.get_parent_op()
        return None

    def get_parent_region(self):
        """Get the parent region of this operation.

        Returns:
            The parent Region, or None.
        """
        if self.parent_block is not None:
            return self.parent_block.get_parent_region()
        return None

    def get_block(self):
        """Get the block that contains this operation.

        Returns:
            The parent Block, or None.
        """
        return self.parent_block

    def is_nested(self):
        """Check if this operation is nested inside another operation.

        Returns:
            True if this operation is inside a region of another operation.
        """
        return self.get_parent_op() is not None

    def get_parent_of_type(self, op_type):
        """Walk up the parent chain and return the first parent of the given type.

        Args:
            op_type: The type of operation to search for (e.g., Func, For, Parallel).

        Returns:
            The first parent operation of the given type, or None if not found.
        """
        parent = self.get_parent_op()
        while parent is not None:
            if isinstance(parent, op_type):
                return parent
            parent = parent.get_parent_op() if hasattr(parent, 'get_parent_op') else None
        return None

    def clone_with_new_res_type(self, new_res_type):
        """Clone this operation with a new result type (MLIR-style).

        Creates a new operation with the same operands but a new result type.
        This follows MLIR's principle that types are immutable - if you need
        to change a type, create a new operation.

        The default implementation uses shallow copy + re-creates result.
        Subclasses can override for special handling if needed.

        Args:
            new_res_type: The new result type (Tensor)

        Returns:
            A new Operation instance with the same operands but new result type

        Note:
            The new operation is not inserted into any block.
            Use rewriter.insert() or block.insert_before() to insert it.
        """
        # Shallow copy the operation
        cloned = copy(self)

        # IMPORTANT: Create new OpOperand objects for the cloned operation!
        # We cannot share OpOperand objects because they track the owner operation.
        # Each OpOperand must be owned by exactly one operation for use-def chain to work.
        old_operand_values = [op.get() for op in self._operands]
        cloned._operands = []
        for value in old_operand_values:
            if value is not None:
                cloned._add_operand(value)

        # Clear results and create new result with the new type
        cloned._results = []
        cloned._create_result(new_res_type)

        # Copy barrier attributes
        cloned.sb = list(self.sb) if self.sb else []
        cloned.wb = list(self.wb) if self.wb else []
        cloned.head_id = self.head_id
        cloned.inter_sb = list(self.inter_sb) if self.inter_sb else []
        cloned.inter_wb = list(self.inter_wb) if self.inter_wb else []

        # New op is not yet inserted into any block
        cloned.parent_block = None

        return cloned

    def verify(self) -> None:
        """Verify operation invariants after pass transformations.

        Base implementation checks use-def chain integrity.
        Override in subclasses to add operation-specific verification.

        Raises:
            VerificationError: If the operation violates an invariant.
        """
        from AGOPS.nnrt_l.ir.passes.verifier import VerificationError

        # Check use-def chain: result should have this op as defining_op
        for i, r in enumerate(self._results):
            if r is not None and r.get_defining_op() is not self:
                raise VerificationError(
                    f"{type(self).__name__} result[{i}] has wrong defining_op"
                )

    # ========================================================================
    # SSA Name Suggestion (MLIR OpAsmOpInterface style)
    # ========================================================================

    def get_asm_result_names(self, set_name_fn: Callable) -> None:
        """Suggest SSA names for results (MLIR OpAsmOpInterface style).

        Override in subclasses to provide meaningful names for results.
        By default, does nothing (uses numeric names from AsmState).

        Args:
            set_name_fn: Callback function(value, name) to set suggested name
                        for a result value.

        Example:
            def get_asm_result_names(self, set_name_fn):
                if self.res is not None:
                    set_name_fn(self.res, f"my_op_result")
        """
        pass

    # ========================================================================
    # Walk Methods (MLIR-compatible)
    # ========================================================================

    def get_regions(self):
        """Get all regions owned by this operation.

        Override in subclasses that have regions (Func, For, Parallel, If, etc.).

        Returns:
            List of Region objects, or empty list if no regions.
        """
        # Check common region attribute names
        if hasattr(self, 'regions'):
            return self.regions
        if hasattr(self, 'body'):
            return self.body if isinstance(self.body, list) else [self.body]
        return []

    def walk(
        self,
        callback: Callable[['Operation'], Optional[WalkResult]],
        order: WalkOrder = WalkOrder.PostOrder
    ) -> WalkResult:
        """Walk all nested operations.

        Matches MLIR's Operation::walk() semantics.
        See: https://mlir.llvm.org/doxygen/classmlir_1_1Operation.html

        Args:
            callback: Function called for each operation.
                     Returns WalkResult or None (treated as advance)
            order: PreOrder (top-down) or PostOrder (bottom-up) traversal

        Returns:
            WalkResult indicating if walk was interrupted

        Example:
            # Print all operations
            func.walk(lambda op: print(type(op).__name__))

            # Stop on first Load
            def find_load(op):
                if isinstance(op, Load):
                    return WalkResult.interrupt()
            func.walk(find_load)
        """
        # Pre-order: visit self first
        if order == WalkOrder.PreOrder:
            result = callback(self)
            if result is not None:
                if result.wasInterrupted():
                    return WalkResult.interrupt()
                if result.wasSkipped():
                    return WalkResult.advance()

        # Walk nested regions
        for region in self.get_regions():
            result = region.walk(callback, order)
            if result.wasInterrupted():
                return WalkResult.interrupt()

        # Post-order: visit self last
        if order == WalkOrder.PostOrder:
            result = callback(self)
            if result is not None and result.wasInterrupted():
                return WalkResult.interrupt()

        return WalkResult.advance()

    def walk_ops(
        self,
        op_type: Type[OpT],
        callback: Callable[[OpT], Optional[WalkResult]],
        order: WalkOrder = WalkOrder.PostOrder
    ) -> WalkResult:
        """Walk operations of a specific type (type-filtered walk).

        Matches MLIR's templated walk<OpT>() pattern.

        Args:
            op_type: Only call callback for operations of this type
            callback: Function called for matching operations
            order: PreOrder or PostOrder traversal

        Returns:
            WalkResult indicating if walk was interrupted

        Example:
            # Process all Load operations
            func.walk_ops(Load, lambda load: print(load.l2_addr))

            # Collect all For loops
            for_loops = []
            func.walk_ops(For, lambda f: for_loops.append(f))
        """
        def filtered_callback(op: 'Operation') -> Optional[WalkResult]:
            if isinstance(op, op_type):
                return callback(op)
            return None

        return self.walk(filtered_callback, order)


# ============================================================================
# Block and Region
# ============================================================================


class Block(object):
    """A basic block containing a list of operations.

    MLIR Alignment:
        - _arguments: List[BlockArgument] - block arguments
        - add_argument(arg_type, name) - create a new BlockArgument
        - get_argument(i), get_arguments() - access arguments
    """

    def __init__(self, parent_region=None):
        self.stmts = []
        self.parent_region = parent_region
        self._arguments = []  # List[BlockArgument]

    # ========================================================================
    # BlockArgument Management (MLIR-style)
    # ========================================================================

    def add_argument(self, arg_type) -> BlockArgument:
        """Add a block argument.

        Args:
            arg_type: Type for the argument

        Returns:
            The created BlockArgument
        """
        arg = BlockArgument(arg_type, self, len(self._arguments))
        self._arguments.append(arg)
        return arg

    def get_argument(self, index: int) -> BlockArgument:
        """Get block argument at index.

        Args:
            index: Argument index

        Returns:
            The BlockArgument at the given index, or None if out of range
        """
        if 0 <= index < len(self._arguments):
            return self._arguments[index]
        return None

    def get_arguments(self) -> list:
        """Get all block arguments.

        Returns:
            List of BlockArguments
        """
        return self._arguments

    def get_num_arguments(self) -> int:
        """Get number of block arguments.

        Returns:
            Number of arguments
        """
        return len(self._arguments)

    def append_stmt(self, stmt):
        """Append a statement/op to this block and set its parent."""
        self.stmts.append(stmt)
        if hasattr(stmt, 'parent_block'):
            stmt.parent_block = self

    def insert_before(self, op, new_ops):
        """Insert new operations before a specific operation.

        Args:
            op: The operation to insert before
            new_ops: List of operations to insert
        """
        idx = self.stmts.index(op)
        for i, new_op in enumerate(new_ops):
            self.stmts.insert(idx + i, new_op)
            if hasattr(new_op, 'parent_block'):
                new_op.parent_block = self

    def insert_after(self, op, new_ops):
        """Insert new operations after a specific operation.

        Args:
            op: The operation to insert after
            new_ops: List of operations to insert
        """
        idx = self.stmts.index(op) + 1
        for i, new_op in enumerate(new_ops):
            self.stmts.insert(idx + i, new_op)
            if hasattr(new_op, 'parent_block'):
                new_op.parent_block = self

    def erase_op(self, op):
        """Remove an operation from this block.

        Args:
            op: The operation to remove
        """
        if op in self.stmts:
            self.stmts.remove(op)
            if hasattr(op, 'parent_block'):
                op.parent_block = None

    def inline_block_before(self, op, src_block):
        """Inline all operations from src_block before op.

        This is MLIR-style inlining: moves all operations from src_block
        to this block, inserting them before op.

        Args:
            op: The operation to insert before (in this block)
            src_block: The source block whose operations will be moved
        """
        idx = self.stmts.index(op)
        for i, stmt in enumerate(src_block.stmts):
            self.stmts.insert(idx + i, stmt)
            if hasattr(stmt, 'parent_block'):
                stmt.parent_block = self
        src_block.stmts = []

    def splice_ops(self, dest_block, dest_op=None):
        """Move all operations from this block to dest_block.

        Args:
            dest_block: Target block to move operations to
            dest_op: If specified, insert before this op; otherwise append
        """
        if dest_op is None:
            for stmt in self.stmts:
                dest_block.append_stmt(stmt)
        else:
            dest_block.inline_block_before(dest_op, self)
        self.stmts = []

    def begin(self):
        return 0

    def end(self):
        return len(self.stmts)

    def has_terminator(self):
        if len(self.stmts) == 0:
            return False
        return isinstance(self.stmts[-1], Yield)

    def get_parent_op(self):
        """Get the operation that contains this block's parent region."""
        if self.parent_region is not None:
            return self.parent_region.get_parent_op()
        return None

    def get_parent_region(self):
        """Get the parent region of this block."""
        return self.parent_region

    def walk(
        self,
        callback: Callable[[Operation], Optional[WalkResult]],
        order: WalkOrder = WalkOrder.PostOrder
    ) -> WalkResult:
        """Walk all operations in this block.

        Args:
            callback: Function called for each operation
            order: PreOrder or PostOrder traversal

        Returns:
            WalkResult indicating if walk was interrupted
        """
        for stmt in self.stmts:
            if hasattr(stmt, 'walk'):
                result = stmt.walk(callback, order)
            else:
                # For non-Operation statements, just call callback
                result = callback(stmt)

            if result is not None and result.wasInterrupted():
                return WalkResult.interrupt()

        return WalkResult.advance()


class Region(object):
    """A region containing a list of blocks."""

    def __init__(self, parent_op=None):
        self.parent_op = parent_op
        self.blocks = [Block(parent_region=self)]

    def append_block(self, block):
        """Append a block to this region and set its parent."""
        block.parent_region = self
        self.blocks.append(block)

    def get_parent_op(self):
        """Get the operation that contains this region."""
        return self.parent_op

    def walk(
        self,
        callback: Callable[[Operation], Optional[WalkResult]],
        order: WalkOrder = WalkOrder.PostOrder
    ) -> WalkResult:
        """Walk all operations in this region.

        Args:
            callback: Function called for each operation
            order: PreOrder or PostOrder traversal

        Returns:
            WalkResult indicating if walk was interrupted
        """
        for block in self.blocks:
            result = block.walk(callback, order)
            if result.wasInterrupted():
                return WalkResult.interrupt()
        return WalkResult.advance()


# ============================================================================
# Container Operations
# ============================================================================


class Module(Operation):
    """Top-level module containing functions."""

    def __init__(self):
        super().__init__()
        reset_ssa_names()
        _reset_for_counter()  # Reset induction variable counter
        self.regions = [Region(parent_op=self)]

    def append_region(self, region):
        """Append a region to this module and set its parent."""
        region.parent_op = self
        self.regions.append(region)

    def get_regions(self):
        return self.regions

    def get_entry_block(self):
        return self.regions[0].blocks[0]

    def push_back(self, op):
        self.get_entry_block().append_stmt(op)


class Func(Operation):
    """Function definition.

    MLIR Alignment:
        Function arguments are stored as arg_values (separate from _results).
        They use OpResult type but are not in _results list because Func
        itself doesn't produce results in the traditional operation sense.
    """

    def __init__(self, name, param_type):
        super().__init__()
        self.name = name
        self.func_type = param_type
        self.regions = [Region(parent_op=self)]
        self.arg_values = []
        for i, param_tensor in enumerate(param_type.param_types):
            # Clone the type to ensure independence (MLIR-style)
            arg_type = param_tensor.clone() if hasattr(param_tensor, 'clone') else param_tensor
            # Create as OpResult owned by this Func (MLIR-style, no name)
            # Note: We don't use _create_result() to avoid adding to _results
            arg_value = OpResult(
                value_type=arg_type,
                owner_op=self,
                result_number=i
            )
            self.arg_values.append(arg_value)

    def add_entry_block(self):
        self.regions[0].blocks.append(Block())
        return self.regions[0].blocks[-1]

    def args(self, idx):
        """Get the Value for the idx-th argument."""
        return self.arg_values[idx]

    def get_body(self):
        return self.regions[0].blocks[0]

    def verify(self) -> None:
        """Verify Func operation invariants after pass transformations."""
        from AGOPS.nnrt_l.ir.passes.verifier import VerificationError

        # Check that all arg_values are properly formed
        # Note: Func args are BlockArguments (no defining_op) or Values owned by Func
        for i, arg in enumerate(self.arg_values):
            # For backward compatibility, check _defining_op if it exists
            if hasattr(arg, '_defining_op') and arg._defining_op is not None:
                if arg._defining_op is not self:
                    raise VerificationError(
                        f"Func '{self.name}' arg[{i}] has wrong defining_op"
                    )


# ============================================================================
# Control Flow Operations
# ============================================================================


class For(Operation):
    """For loop operation."""

    _iv_counter = 0  # Class-level counter for unique induction variable names

    def __init__(self, lb, ub, step, iter_args):
        super().__init__()
        self.lb = lb
        self.ub = ub
        self.step = step
        self.iter_args = iter_args
        self.body = [Region(parent_op=self)]
        # If iter_args exist, create corresponding result Values (MLIR-style)
        if iter_args:
            for arg in iter_args:
                # Clone the type to ensure independence (MLIR-style)
                res_type = arg.type.clone() if hasattr(arg.type, 'clone') else arg.type
                self._create_result(res_type)
        # Create unique induction variable name
        self._iv_name = f"iv{For._iv_counter}"
        For._iv_counter += 1
        self._iv = ty.Var(self._iv_name)

    def get_body(self):
        return self.body[0].blocks[0]

    def get_induction_var(self):
        return self._iv

    @property
    def iv_name(self):
        """Get the unique induction variable name."""
        return self._iv_name


class Parallel(Operation):
    """Parallel operation that tiles tensors along specified axes.

    This unified op supports multiple parallelism levels through the `level` attribute:
    - "tile": Tile-level parallelism (e.g., across 52 tiles)
    - "core": Core-level parallelism (e.g., across 4 cores)

    Semantic: Each parallel unit processes a tile. Inside the region,
    block arguments represent the tile view (with the tiled dimension removed/reduced).
    """

    def __init__(self, operands, parallel_axis, num, level="tile", squeeze_unit_dim=None):
        super().__init__()
        self.operands = operands
        self.parallel_axis = parallel_axis
        self.num = num
        self.level = level

        # Default: tile-level eliminates size=1 dims, core-level preserves them
        if squeeze_unit_dim is None:
            squeeze_unit_dim = (level == "tile")
        self.squeeze_unit_dim = squeeze_unit_dim

        self.body = [Region(parent_op=self)]
        self.block_args = []
        self.res = self._create_tile_views()

    def _create_tile_views(self):
        """Create block arguments representing tile views for each tensor.

        Note: These are actually OpResults owned by the Parallel operation,
        but are stored as block_args for backward compatibility with the
        printer and lowering passes.
        """
        tensors = self.get_operands() if isinstance(self._operands, list) else [self.get_operand(0)]
        axes = self.parallel_axis if isinstance(self.parallel_axis, (list, tuple)) else [self.parallel_axis]

        assert len(tensors) == len(axes), (
            f"Parallel operands count ({len(tensors)}) must match axes count ({len(axes)})"
        )

        res = []
        for tensor, axis in zip(tensors, axes):
            orig_type = tensor.type
            shape = orig_type.shape
            stride = orig_type.stride

            dim_size = shape[axis]
            if dim_size % self.num != 0:
                raise ValueError(
                    f"Parallel ({self.level}) tiling failed: dimension {axis} with size {dim_size} "
                    f"is not divisible by num {self.num}")

            tile_size = dim_size // self.num

            if tile_size == 1 and self.squeeze_unit_dim:
                tile_shape = list(shape[:axis]) + list(shape[axis + 1:])
                tile_stride = list(stride[:axis]) + list(stride[axis + 1:])
            else:
                tile_shape = list(shape[:axis]) + [tile_size] + list(shape[axis + 1:])
                tile_stride = list(stride)

            tile_type = Tensor(shape=tile_shape)
            tile_type.stride = tile_stride
            tile_type.tile_offset_stride = stride[axis]
            tile_type.addr = getattr(orig_type, 'addr', None)
            tile_type.dtype = getattr(orig_type, 'dtype', None)

            # Create as OpResult (defined by this Parallel operation)
            tile_arg = self._create_result(tile_type)
            self.block_args.append(tile_arg)
            res.append(tile_arg)

        return res if len(res) > 1 else res[0]

    def get_body(self):
        return self.body[0].blocks[0]


# Backward compatibility alias
CoreParallel = Parallel


class If(Operation):
    """If-then-else operation for conditional execution.

    Similar to scf.if in MLIR, this operation has two regions:
    - then_region: executed when condition is true
    - else_region: executed when condition is false (optional)
    """

    def __init__(self, condition, has_else=False):
        super().__init__()
        self.condition = condition
        self.then_region = Region(parent_op=self)
        self.else_region = Region(parent_op=self) if has_else else None
        self.res = []  # Empty list, result count determined by yield (MLIR-style)

    def get_then_block(self):
        """Get the entry block of the then region."""
        return self.then_region.blocks[0]

    def get_else_block(self):
        """Get the entry block of the else region."""
        if self.else_region:
            return self.else_region.blocks[0]
        return None

    def has_else(self):
        """Check if this If has an else branch."""
        return self.else_region is not None

    def get_regions(self):
        """Get all regions owned by this If operation.

        Returns:
            List of regions (then_region and optionally else_region).
        """
        regions = [self.then_region]
        if self.else_region is not None:
            regions.append(self.else_region)
        return regions

    def set_results(self, result_types):
        """Set results based on yield types.

        Args:
            result_types: List of types for the results.
        """
        # Clear existing results
        self._results = []
        for ty in result_types:
            # Clone the type to ensure independence (MLIR-style)
            res_type = ty.clone() if hasattr(ty, 'clone') else ty
            self._create_result(res_type)


class Yield(Operation):
    """Yield operation for returning values from a region."""

    def __init__(self, values):
        super().__init__()
        self.values = values


# ============================================================================
# Tensor Manipulation Operations
# ============================================================================


class UnaryOp(Operation):
    """Base class for single-input tensor operations.

    Provides common initialization for operations with one input tensor.
    """

    def __init__(self, operand, res_type):
        super().__init__()
        self.operands = [operand]
        self._create_result(res_type)


class Split(UnaryOp):
    """Split a tensor along an axis."""

    def __init__(self, operand, res_type, axis, factor):
        super().__init__(operand, res_type)
        self.axis = axis
        self.factor = factor


class Transpose(UnaryOp):
    """Transpose a tensor with given permutation."""

    def __init__(self, operand, orders, res_type):
        super().__init__(operand, res_type)
        self.orders = orders


class Reshape(UnaryOp, CoreDimAdjustable):
    """Reshape a tensor to a new shape."""

    def __init__(self, operand, new_shape, res_type):
        super().__init__(operand, res_type)
        self.new_shape = new_shape

    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Insert core dimension at correct position in new_shape.

        When reshape reduces dimensions (e.g., squeezes out size-1 dims before core_axis),
        the core_num should be inserted at an adjusted position.
        """
        new_shape = list(self.new_shape)

        # Get input shape from operand to determine how many dims were removed before core_axis
        input_shape = None
        if self.operands and self.operands[0] is not None:
            input_tensor = self.operands[0].get_tensor()
            if input_tensor:
                input_shape = list(input_tensor.shape)

        if input_shape is not None:
            input_rank = len(input_shape)
            output_rank = len(new_shape)
            dims_removed = input_rank - output_rank

            if dims_removed > 0:
                # Count how many dims before core_axis are removed (size-1 dims that disappear)
                removed_before_core = 0
                for i in range(min(core_axis, input_rank)):
                    # Check if this dim (size 1) was squeezed out
                    if i < len(input_shape) and input_shape[i] == 1:
                        # Check if this 1 is not preserved in output
                        # Simple heuristic: if input has more 1s before core_axis than output has total dims diff
                        removed_before_core += 1
                        if removed_before_core > dims_removed:
                            removed_before_core = dims_removed
                            break

                # Adjust insertion position
                adjusted_axis = core_axis - removed_before_core
                self.new_shape = new_shape[:adjusted_axis] + [core_num] + new_shape[adjusted_axis:]
                return

        # Fallback: simple insertion at core_axis
        self.new_shape = new_shape[:core_axis] + [core_num] + new_shape[core_axis:]

    def adjust_result_for_core_dim(self, core_num: int, core_axis: int):
        """Override to use the already-adjusted new_shape for result type.

        For Reshape, stride must be derived from input's stride based on the
        dimension mapping, not just inserted.
        """
        if self.res is None:
            return
        res_type = self.res.type

        if self.res.get_tensor() is None:
            return

        # Check if already adjusted
        if isinstance(res_type.core_dim_axis, int) and res_type.core_dim_axis >= 0:
            return

        # Use the adjusted new_shape directly
        res_type.shape = list(self.new_shape)

        # Find where core_num is in new_shape to determine the core_axis in output
        output_core_axis = None
        for i, dim in enumerate(self.new_shape):
            if dim == core_num:
                output_core_axis = i
                break

        if output_core_axis is None:
            output_core_axis = core_axis  # Fallback

        # For Reshape, derive stride from input's stride
        # When dims are squeezed out before core_axis, we skip those strides
        if self.operands and self.operands[0] is not None:
            input_tensor = self.operands[0].get_tensor()
            if input_tensor and input_tensor.stride:
                input_stride = list(input_tensor.stride)
                input_shape = list(input_tensor.shape)
                output_shape = list(self.new_shape)

                # Map output dims to input dims and extract corresponding strides
                new_stride = []
                input_idx = 0
                for out_idx, out_dim in enumerate(output_shape):
                    # Skip input dims that are squeezed (size 1 and not in output)
                    while input_idx < len(input_shape):
                        if input_shape[input_idx] == out_dim:
                            new_stride.append(input_stride[input_idx])
                            input_idx += 1
                            break
                        elif input_shape[input_idx] == 1:
                            # This dim is squeezed, skip it
                            input_idx += 1
                        else:
                            # Mismatch, use input stride anyway
                            new_stride.append(input_stride[input_idx])
                            input_idx += 1
                            break
                    else:
                        # Ran out of input dims, use 1 as fallback
                        new_stride.append(1)

                res_type.stride = new_stride

        res_type.core_dim_axis = output_core_axis


class Subview(UnaryOp, CoreDimAdjustable):
    """Create a subview of a tensor with given offsets and sizes."""

    def __init__(self, operand, offsets, sizes, res_type):
        super().__init__(operand, res_type)
        self.offsets = offsets
        self.sizes = sizes

    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Insert core dimension offset (0) and size (core_num) at core_axis."""
        offsets = list(self.offsets)
        sizes = list(self.sizes)
        self.offsets = offsets[:core_axis] + [0] + offsets[core_axis:]
        self.sizes = sizes[:core_axis] + [core_num] + sizes[core_axis:]


class ReinterpretCast(UnaryOp):
    """Reinterpret a tensor with new offset, shape, and stride."""

    def __init__(self, operand, offset, shape, stride, res_type):
        super().__init__(operand, res_type)
        self.offset = offset
        self.shape = shape
        self.stride = stride


class Collapse(UnaryOp):
    """Collapse contiguous dimensions of a tensor."""
    pass  # No additional attributes needed


class CoreSplit(UnaryOp):
    """Split a tensor along an axis to materialize core dimension.

    This operation converts tile view to core-level global view by splitting
    a dimension according to core parallelism.

    Example:
        Input:  tensor<(m/16)x8x16x16>  (tile view, 8 cores' data merged)
        Output: tensor<(m/16)x4x2x16x16>  (global view, core dim at original axis)
        With axis=1, num=4: splits dim 1 (size 8) into core_num (4) x local_size (2)

    The core dimension is inserted at the original parallel axis position.

    Attributes:
        axis: The axis in the input tensor to split
        num: Number of cores (split factor)
    """

    def __init__(self, operand, axis, num, res_type):
        super().__init__(operand, res_type)
        self.axis = axis
        self.num = num


# ============================================================================
# Memory Operations
# ============================================================================


class MakeTensorView(Operation):
    """Create a local L2 memory view within current tile/core scope.

    This operation creates a view bound to a local L2 memory address.
    The view's scope (tile/core) is automatically inferred from the
    parallel nesting context during codegen.

    Args:
        addr: L2 memory address (required)
        shape: Tensor shape within current view scope (required)
        dtype: Data type (optional, defaults to fp16)
        core_axis: Optional core-dimension axis hint for CoreDimMaterializePass
        split_from_axis: Logical axis (without explicit core dim) that the
            materialized core dimension is split from.

    Examples:
        # Create local view for receiving broadcast result
        l_global_sum = l.make_tensor_view(
            addr=L2_GLOBAL_SUM,
            shape=[1, 16, 1]
        )
    """

    def __init__(self, addr, shape, dtype=None, core_axis=None, split_from_axis=0):
        super().__init__()

        self.addr = addr
        self.shape = shape
        self.dtype = dtype  # None means default to fp16 in codegen
        # Optional hint for CoreDimMaterializePass to place the core dimension.
        self.core_axis = core_axis
        # Logical source axis of the core split (without explicit core dim).
        self.split_from_axis = split_from_axis

        # Create result type from shape and dtype
        from ..types.memory_space import MemorySpace
        res_type = Tensor(shape=list(shape))
        res_type.dtype = dtype
        res_type.loc = MemorySpace.L2
        res_type.addr = addr

        self._create_result(res_type)


class Load(Operation, CoreDimAdjustable):
    """Load data from external memory to L2.

    After loading to L2, the data becomes contiguous regardless of
    the source tensor's layout.
    """

    def __init__(self, operand, l2_addr, res_type):
        super().__init__()
        from ..types.memory_space import MemorySpace
        from ..types.tensor_impl import infer_stride_continuous

        # Frontend semantic checks
        assert res_type.dtype is not None, "Load: res_type.dtype must be provided"
        assert l2_addr is not None, "Load: l2_addr must be provided"

        self._add_operand(operand)
        self.l2_addr = l2_addr

        # Create a new contiguous type for the L2 result
        l2_type = Tensor(shape=list(res_type.shape))
        l2_type.loc = MemorySpace.L2
        l2_type.stride = infer_stride_continuous(l2_type.shape)
        l2_type.offset = 0
        l2_type.dtype = res_type.dtype
        l2_type.addr = l2_addr  # L2 address for the result

        self._create_result(l2_type)

    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Load has no parameters to adjust for core dimension."""
        pass

    def adjust_result_for_core_dim(self, core_num: int, core_axis: int):
        """Adjust result type for core dimension with contiguous stride.

        Load produces contiguous data in L2, so core_stride should be computed
        from the contiguous layout, not inherited from the operand.
        """
        from ..types.tensor_impl import infer_stride_continuous

        if self.res is None:
            return
        res_type = self.res.type

        if self.res.get_tensor() is None:
            return

        # Check if already adjusted
        if isinstance(res_type.core_dim_axis, int) and res_type.core_dim_axis >= 0:
            return

        # Insert core_num at core_axis position in shape
        old_shape = list(res_type.shape)
        new_shape = old_shape[:core_axis] + [core_num] + old_shape[core_axis:]
        res_type.shape = new_shape

        # Compute contiguous stride for the new shape
        res_type.stride = infer_stride_continuous(new_shape)

        res_type.core_dim_axis = core_axis

    def verify(self) -> None:
        """Verify Load operation invariants after pass transformations."""
        # Call base class verification (checks result's defining_op)
        super().verify()

        from AGOPS.nnrt_l.ir.passes.verifier import VerificationError

        # Check use-def chain: operand's defining_op should exist or be a block arg
        operand = self.get_operand(0)
        if operand is not None and operand.get_defining_op() is None and operand not in self._get_enclosing_block_args():
            raise VerificationError(
                f"Load operand has no defining_op and is not a block arg"
            )

    def _get_enclosing_block_args(self):
        """Get block arguments from enclosing Func/Parallel."""
        args = []
        parent = self.get_parent_of_type(Func)
        if parent:
            args.extend(parent.arg_values)
        parent = self.get_parent_of_type(Parallel)
        if parent:
            args.extend(parent.block_args)
        return args


class Store(Operation):
    """Store data from L2 to external memory."""

    def __init__(self, src, l2_addr, dst, res_type):
        super().__init__()
        self.operands = [src, dst]  # Auto-tracks users via property setter
        self.l2_addr = l2_addr
        self._create_result(res_type)


class NocCollectiveOp(Operation):
    """Base class for NOC collective operations (gather/broadcast).

    Subclasses should define `collective_kind` class attribute.
    """
    collective_kind: str = None  # "gather" or "broadcast"

    def __init__(self, operand, l2_addr, base_id, res_type):
        super().__init__()
        self.operands = [operand]
        self.l2_addr = l2_addr
        self.base_id = base_id
        self._create_result(res_type)


class NocGather(NocCollectiveOp):
    """NOC gather operation."""
    collective_kind = "gather"


class NocBroadcast(NocCollectiveOp):
    """NOC broadcast operation.

    Broadcasts data from one tile to all other tiles across the NOC.
    This is a tile-level operation that does NOT change core dimension state.
    Core dimension is propagated from operand to result naturally.
    """
    collective_kind = "broadcast"

    def __init__(self, l2_addr, operand, base_id, res_type):
        # Note: parameter order differs from NocGather for backward compatibility
        super().__init__(operand, l2_addr, base_id, res_type)


class NocAllToAll(Operation):
    """All-to-all broadcast: each tile sends its data to all other tiles.

    Each tile writes its tensor to all OTHER tiles at:
      dst_addr + sender_tile_id * tensor_byte_size

    After this + sync, each tile has data from all other tiles.
    The local tile's slot is empty — use copy() to fill it.

    Maps to KlWDMA with loc=NOC_L2 and inter_addr_id=6.
    """
    def __init__(self, dst_addr, operand, sb=None, wb=None, inter_sb=None, inter_wb=None):
        super().__init__()
        self.dst_addr = dst_addr
        self.sb = sb if sb is not None else []
        self.wb = wb if wb is not None else []
        self.inter_sb = inter_sb if inter_sb is not None else []
        self.inter_wb = inter_wb if inter_wb is not None else []
        self._add_operand(operand)


class Copy(Operation):
    """L2-to-L2 copy within the same core.

    Copies tensor data to a new L2 address. Used to fill the local tile's
    slot in the collection buffer after noc_all_to_all.

    Maps to KlTDMA (Transfer DMA) for L2-to-L2 transfer.
    """
    def __init__(self, dst_addr, operand, res_type):
        super().__init__()
        self.dst_addr = dst_addr
        self._add_operand(operand)
        self._create_result(res_type)


# ============================================================================
# Compute Operations
# ============================================================================


class BinaryOp(Operation):
    """Base class for element-wise binary operations.

    Subclasses should define `op_kind` class attribute to identify the operation type.
    """
    op_kind: str = None  # Subclass must define: "add", "sub", "mul", "div"

    def __init__(self, l2_addr, a, b, res_type):
        super().__init__()

        # Frontend semantic checks
        assert res_type.dtype is not None, \
            f"{type(self).__name__}: res_type.dtype must be provided"
        assert l2_addr is not None, \
            f"{type(self).__name__}: l2_addr must be provided"

        self.l2_addr = l2_addr
        self.operands = [a, b]  # Auto-tracks users via property setter
        self._create_result(res_type)

    def verify(self) -> None:
        """Verify BinaryOp invariants after pass transformations."""
        # Call base class verification (checks result's defining_op)
        super().verify()

        from AGOPS.nnrt_l.ir.passes.verifier import VerificationError

        # Check use-def chain: all operands should not be None
        for i, operand in enumerate(self.operands):
            if operand is None:
                raise VerificationError(
                    f"{type(self).__name__} operand[{i}] is None"
                )


class Add(BinaryOp):
    """Element-wise addition."""
    op_kind = "add"


class Sub(BinaryOp):
    """Element-wise subtraction."""
    op_kind = "sub"


class Mul(BinaryOp):
    """Element-wise multiplication."""
    op_kind = "mul"


class Div(BinaryOp):
    """Element-wise division."""
    op_kind = "div"


class TernaryOp(Operation):
    """Base class for element-wise ternary operations."""
    op_kind: str = None

    def __init__(self, l2_addr, a, b, c, res_type):
        super().__init__()
        self.l2_addr = l2_addr
        self.operands = [a, b, c]  # Auto-tracks users via property setter
        self._create_result(res_type)


class MulMul(TernaryOp):
    """Element-wise multiplication of three tensors."""
    op_kind = "mulmul"


class FusedOp(Operation):
    """Base class for fused operations with special semantics."""
    op_kind: str = None


class MulsAddsRsqrt(FusedOp):
    """Fused multiply-add with reciprocal square root."""
    op_kind = "muls_adds_rsqrt"

    def __init__(self, operand, l2_addr, eps, mean, res_type):
        super().__init__()
        # Wrap scalar mean as ConstantValue if not already a Value
        if not isinstance(mean, Value):
            mean = ConstantValue(mean)
        self.operands = [operand, mean]
        self.l2_addr = l2_addr
        self.eps = eps
        self._create_result(res_type)


# ============================================================================
# Reduction Operations
# ============================================================================


class ReduceOp(Operation, CoreDimAdjustable):
    """Base class for reduction operations along an axis.

    Subclasses should define `reduce_kind` class attribute.
    """
    reduce_kind: str = None  # "sum", "pow", "max", "min"

    def __init__(self, operand, l2_addr, axis, keep_axis, res_type):
        super().__init__()
        self.operands = [operand]
        self.l2_addr = l2_addr
        self.axis = axis
        self.keep_axis = keep_axis
        self._create_result(res_type)

    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Shift axis by 1 if axis >= core_axis to account for inserted core dimension."""
        if self.axis is not None:
            if isinstance(self.axis, (list, tuple)):
                self.axis = [a + 1 if a >= core_axis else a for a in self.axis]
            else:
                if self.axis >= core_axis:
                    self.axis = self.axis + 1

    def adjust_result_for_core_dim(self, core_num: int, core_axis: int):
        """Adjust result type for core dimension.

        For reduce ops where res_type was computed from operand that already had
        core dimension (e.g., after CoreMerge), we need special handling:
        - If reduce was on core_axis, the core dim is reduced (set core_dim_axis = None or keep)
        - Otherwise, just set core_dim_axis without adding to shape
        """
        if self.res is None:
            return
        res_type = self.res.type

        if self.res.get_tensor() is None:
            return

        # Check if already adjusted
        if isinstance(res_type.core_dim_axis, int) and res_type.core_dim_axis >= 0:
            return

        # Get operand info
        operand = self.operands[0] if self.operands else None
        if operand is None:
            return

        operand_tensor = operand.get_tensor()
        if operand_tensor is None:
            return

        operand_shape = list(operand_tensor.shape)
        res_shape = list(res_type.shape)

        # Check if operand already has core dimension at core_axis
        operand_core_axis = getattr(operand_tensor, 'core_dim_axis', None)

        # Check if operand is in merged mode (after CoreMerge)
        # In merged mode, don't add core dimension, just propagate merged state
        if operand_core_axis is None:
            res_type.core_dim_axis = None
            return

        if operand_core_axis is not None and operand_core_axis >= 0:
            # Operand has core dimension, res_type was computed from it
            # Check if we reduced the core dimension
            # Note: self.axis has already been adjusted by adjust_for_core_dim
            # So if user reduces axis=operand_core_axis (the core dim), that's the value to check
            axes = self.axis if isinstance(self.axis, (list, tuple)) else [self.axis]
            # Unwrap constexpr values for comparison
            def unwrap(v):
                return v.value if hasattr(v, 'value') else v
            axes = [unwrap(a) for a in axes]

            # Core dimension is at operand_core_axis. Since adjust_for_core_dim shifts
            # all axes >= core_axis by 1, the original axis values that map to
            # operand_core_axis would have been core_axis (before adjustment).
            # After adjustment, core_axis stays at core_axis (not shifted because
            # we're checking if we reduce the core dimension itself, which is new).
            # So we check if operand_core_axis is in the adjusted axes.
            if operand_core_axis in axes:
                # Reduced the core dimension
                if self.keep_axis:
                    # Core dim becomes 1, still at same position
                    res_type.core_dim_axis = operand_core_axis
                else:
                    # Core dim is removed
                    res_type.core_dim_axis = None
            else:
                # Didn't reduce the core dimension, it's still there
                # Result shape was computed before core dimension was added,
                # so we need to insert core_num at core_axis position
                core_num = operand_shape[operand_core_axis]
                old_shape = list(res_type.shape)
                # Check if core dimension already exists in result shape
                if len(old_shape) < len(operand_shape) or old_shape[operand_core_axis] != core_num:
                    # Insert core dimension
                    new_shape = old_shape[:operand_core_axis] + [core_num] + old_shape[operand_core_axis:]
                    res_type.shape = tuple(new_shape)
                    # Reduce results are contiguous in L2, so recalculate stride
                    from ..types.tensor_impl import infer_stride_continuous
                    res_type.stride = infer_stride_continuous(new_shape)
                res_type.core_dim_axis = operand_core_axis
            return

        # Operand doesn't have core dimension, use default behavior
        # Insert core_num at core_axis position
        core_stride = self._get_operand_core_stride(core_axis)
        old_shape = list(res_type.shape)
        res_type.shape = old_shape[:core_axis] + [core_num] + old_shape[core_axis:]
        if res_type.stride:
            old_stride = list(res_type.stride)
            res_type.stride = old_stride[:core_axis] + [core_stride] + old_stride[core_axis:]
        res_type.core_dim_axis = core_axis


class Reduce(ReduceOp):
    """Sum reduction operation along an axis."""
    reduce_kind = "sum"


class PowReduce(ReduceOp):
    """Power (square sum) reduction operation along an axis."""
    reduce_kind = "pow"


class MaxReduce(ReduceOp):
    """Max reduction operation along an axis."""
    reduce_kind = "max"


class MinReduce(ReduceOp):
    """Min reduction operation along an axis."""
    reduce_kind = "min"


class CoreReduce(Operation):
    """Core-level reduction operation.

    Different from ReduceOp as it has valid_len instead of l2_addr.
    """
    reduce_kind = "core"

    def __init__(self, operand, axis, keep_axis, valid_len, res_type):
        super().__init__()
        self.operands = [operand]
        self.axis = axis
        self.keep_axis = keep_axis
        self.valid_len = valid_len
        self._create_result(res_type)


# ============================================================================
# Padding Operations
# ============================================================================


class PaddingOp(Operation, CoreDimAdjustable):
    """Base class for padding/depadding operations.

    Args:
        operand: Input tensor
        axis: Axis along which to pad/depad
        dst_len: Target length after operation
        res_type: Result tensor type
        l2_addr: Optional L2 address. If provided, performs explicit operation with
                 memory allocation. If None, performs implicit operation (shape change only).
    """
    is_pad: bool = None  # True for pad, False for depad

    def __init__(self, operand, axis, dst_len, res_type, l2_addr=None):
        super().__init__()
        self.operands = [operand]
        self.l2_addr = l2_addr
        self.axis = axis
        self.dst_len = dst_len
        self.explicit = l2_addr is not None
        self._create_result(res_type)

    def adjust_for_core_dim(self, core_num: int, core_axis: int):
        """Shift axis by 1 if axis >= core_axis to account for inserted core dimension."""
        if self.axis is not None:
            if self.axis >= core_axis:
                self.axis = self.axis + 1


class Pad(PaddingOp):
    """Pad a tensor along specified axis to a target length.

    Pads tensor with zeros to align to memory boundaries (e.g., 128B for NOC).
    """
    is_pad = True


class Depad(PaddingOp):
    """Remove padding from a tensor along specified axis.

    Extracts valid data from a padded tensor.
    """
    is_pad = False


# ============================================================================
# Core-level Communication Operations
# ============================================================================


class GemmOp(Operation):
    """GEMM operation using Tensor Unit.

    Performs General Matrix Multiplication: output = A @ B (+ C if accumulate)

    Differs from BinaryOp (Vector Unit):
    - Uses Tensor Unit hardware for matrix multiplication
    - Has specific shape constraints for tiled GEMM
    - Supports optional accumulation for K-dimension tiling

    Operands:
        operands[0] = a (input activation)
        operands[1] = b (weight)

    Attributes:
        l2_addr_out: Output L2 address
        l2_addr_a: Input A L2 address (optional)
        l2_addr_b: Weight B L2 address (optional)
        trans_a, trans_b: Transpose flags
        accumulate: Accumulation mode (for K-tiling)
    """

    def __init__(self, l2_addr_out, a, b, l2_addr_a, l2_addr_b,
                 trans_a, trans_b, accumulate, res_type):
        super().__init__()

        assert l2_addr_out is not None, "GemmOp: l2_addr_out must be provided"

        self.l2_addr_out = l2_addr_out
        self.l2_addr_a = l2_addr_a
        self.l2_addr_b = l2_addr_b
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.accumulate = accumulate

        self.operands = [a, b]  # Auto-tracks users via property setter
        self._create_result(res_type)


class CoreCommOp(Operation):
    """Base class for core-level communication operations.

    Subclasses should define `comm_kind` class attribute.
    """
    comm_kind: str = None  # "merge" or "broadcast"

    def __init__(self, operand, l2_addr, res_type):
        super().__init__()
        self.operands = [operand]
        self.l2_addr = l2_addr
        self._create_result(res_type)


class CoreMerge(CoreCommOp, CoreDimStateChanger):
    """Merge data from all cores within a tile.

    Collects data from all cores and concatenates along specified axis.
    Used in reduction patterns where each core has partial results.

    The result has core dimension at the merge axis position.
    Shape transformation: input [a, b, c] -> output [core_num, a, b, c] (if axis=0)
    """
    comm_kind = "merge"

    def __init__(self, operand, l2_addr, axis, res_type):
        super().__init__(operand, l2_addr, res_type)
        self.axis = axis

    def get_result_core_dim_state(self, core_num: int, core_axis: int = None):
        """CoreMerge result is in merged mode (no core dimension).

        After CoreMerge, data from all cores is combined into a single global view.
        Operations after CoreMerge operate on merged data, not per-core data.
        """
        return None  # Merged mode


class CoreBroadcast(CoreCommOp, CoreDimStateChanger):
    """Broadcast data from one core to all cores within a tile.

    Copies data from source core to all other cores.
    Used after reduction to distribute final result.
    Result restores core dimension.
    """
    comm_kind = "broadcast"

    def __init__(self, operand, l2_addr, src_core, res_type):
        super().__init__(operand, l2_addr, res_type)
        self.src_core = src_core

    def get_result_core_dim_state(self, core_num: int, core_axis: int = None):
        """CoreBroadcast result has core dimension at original core_axis."""
        # If core_axis is provided, use it; otherwise try to get from operand
        if core_axis is not None:
            return core_axis
        # Try to get from operand type (operand is in merged mode, no core_dim_axis)
        # Return 0 as fallback
        return 0


# ============================================================================
# Synchronization Operations
# ============================================================================


class Synchronize(Operation):
    """Synchronization barrier operation.

    This operation is used for synchronization between kernels.
    It takes an optional tensor (the value to wait on) and barrier parameters.

    Barrier types:
        sb/wb: Local barriers (intra-tile synchronization)
        inter_sb/inter_wb: Inter-tile barriers (cross-tile synchronization)
    """

    def __init__(self, target, sb, wb, head_id=None, inter_sb=None, inter_wb=None):
        super().__init__()
        # Unwrap and wrap values to ensure all operands are Value type
        target = self._to_value(target)
        sb = self._to_value(sb)
        wb = self._to_value(wb)
        head_id = self._to_value(head_id)
        inter_sb = self._to_value(inter_sb)
        inter_wb = self._to_value(inter_wb)

        # Store operands as attributes for positional access
        # (since OpOperand list skips None values)
        self._target = target
        self._sb = sb
        self._wb = wb
        self._head_id = head_id
        self._inter_sb = inter_sb
        self._inter_wb = inter_wb

        # Only add non-None values to operand tracking for use-def chain
        for val in [target, sb, wb, head_id, inter_sb, inter_wb]:
            if val is not None and isinstance(val, Value):
                self._add_operand(val)

        # Set barrier values on the defining operation if target exists
        if target is not None and hasattr(target, 'get_defining_op'):
            definer = target.get_defining_op()
            if definer is not None:
                definer.sb = self._to_int_list(sb)
                definer.wb = self._to_int_list(wb)
                definer.head_id = self._get_int(head_id)
                definer.inter_sb = self._to_int_list(inter_sb)
                definer.inter_wb = self._to_int_list(inter_wb)

    def _to_value(self, val):
        """Convert value to Value type, wrapping scalars as ConstantValue."""
        if val is None:
            return None
        # Unwrap constexpr first
        if hasattr(val, 'value'):
            val = val.value
        # If already a Value, return as-is
        if isinstance(val, Value):
            return val
        # Wrap scalar as ConstantValue
        if isinstance(val, (int, float)):
            return ConstantValue(val)
        return val

    @property
    def target(self):
        """Get the synchronization target (can be None).

        Returns the first operand if it's a tensor value (not a barrier scalar).
        This properly reflects updates from replaceAllUsesWith().
        """
        # Find the target value from operands
        # Target is the first Value that's not a ConstantValue (barriers are constants)
        for operand in self._operands:
            val = operand.get()
            if val is not None and not isinstance(val, ConstantValue):
                return val
        return None

    def get_sb(self):
        """Get the local set barrier Value."""
        return self._sb

    def get_wb(self):
        """Get the local wait barrier Value."""
        return self._wb

    def get_inter_sb(self):
        """Get the inter-tile set barrier Value."""
        return self._inter_sb

    def get_head_id(self):
        """Get the head address id Value."""
        return self._head_id

    def get_inter_wb(self):
        """Get the inter-tile wait barrier Value."""
        return self._inter_wb

    def _to_int_list(self, barrier):
        """Convert barrier Value to int list for kernel use.

        Filters out None and -1 which represent unset/invalid barrier values.
        Barrier 0 is a valid barrier ID and must not be filtered.
        """
        if barrier is None:
            return []
        if isinstance(barrier, list):
            values = [self._get_int(b) for b in barrier]
        else:
            values = [self._get_int(barrier)]
        # Filter out None and -1 (unset values); 0 is a valid barrier ID
        return [v for v in values if v is not None and v != -1]

    def _get_int(self, val):
        """Extract int from Value, ConstantValue, or constexpr."""
        if isinstance(val, ConstantValue):
            return val.get_constant()
        if hasattr(val, 'value'):
            return val.value
        return val


# ============================================================================
# Module-level helper functions (defined after all classes)
# ============================================================================

def _reset_for_counter():
    """Reset the For loop induction variable counter."""
    For._iv_counter = 0
