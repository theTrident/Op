"""MLIR-style Value system for NNRT-L IR.

This module provides the Value hierarchy aligned with MLIR:
- Value: Base class for SSA values
- BlockArgument: A Value that is an argument to a Block
- OpResult: A Value that is a result of an Operation
- ConstantValue: A special Value for constants (no defining op)

According to MLIR: "An SSA value is either a BlockArgument or the result of an operation."
See: https://mlir.llvm.org/doxygen/classmlir_1_1Value.html

Use-Def Chain:
- Uses are tracked in the _uses list as OpOperand objects
- OpOperand.set() automatically maintains the _uses list
- replaceAllUsesWith() traverses _uses to replace all references
"""

from typing import TYPE_CHECKING, List, Optional

from ..types import Tensor

if TYPE_CHECKING:
    from .kl.types import KlTensorType
    from .node import Operation, Block
    from .operand import OpOperand


class Value:
    """Base class for SSA values in the IR (MLIR-style, no name storage).

    In MLIR, a Value is either a BlockArgument or an OpResult.
    This base class provides common functionality for both.

    Following MLIR design, Values do not store names. Names are dynamically
    allocated during printing by AsmState. Operations can suggest names
    via get_asm_result_names() interface.

    See: https://discourse.llvm.org/t/get-the-ssa-name-of-value/60025

    Attributes:
        type: The type of this value (Tensor, KlTensorType, etc.)
        _uses: List of OpOperand objects that use this value
        source_name: For lowering: stores High-IR name string for printer
    """

    def __init__(self, value_type):
        """Initialize a Value.

        Args:
            value_type: The type of this value
        """
        self.type = value_type
        self._uses: List['OpOperand'] = []
        self.source_name: Optional[str] = None  # For lowering printer

    def get_type(self):
        """Get the type of this value."""
        return self.type

    def get_tensor(self):
        """Get the tensor type if this value's type is a tensor.

        Supports both High IR Tensor and Kl IR KlTensorType.

        Returns:
            The tensor type (Tensor or KlTensorType) if this value is a tensor,
            None otherwise.
        """
        # Import locally to avoid circular import
        from .kl.types import KlTensorType
        if isinstance(self.type, (Tensor, KlTensorType)):
            return self.type
        return None

    # ========== Use-Def Chain API ==========

    def get_uses(self) -> List['OpOperand']:
        """Get all uses of this value.

        Returns:
            List of OpOperand objects that reference this value.
        """
        return self._uses

    def use_empty(self) -> bool:
        """Check if this value has no uses.

        Returns:
            True if _uses is empty.
        """
        return len(self._uses) == 0

    def has_one_use(self) -> bool:
        """Check if this value has exactly one use.

        Returns:
            True if _uses has exactly one element.
        """
        return len(self._uses) == 1

    def get_defining_op(self) -> Optional['Operation']:
        """Get the operation that defines this value.

        Returns the operation that produced this value as a result,
        or None if this value is a BlockArgument or ConstantValue.

        This method should be overridden by subclasses.

        Returns:
            The defining operation, or None.
        """
        # Default implementation for backward compatibility
        # Subclasses (BlockArgument, OpResult) override this
        return getattr(self, '_defining_op', None)

    def get_parent_block(self) -> Optional['Block']:
        """Get the block that contains this value's definition.

        For BlockArgument: returns the owning block
        For OpResult: returns the parent block of the defining operation

        Returns:
            The parent Block, or None.
        """
        return None  # Override in subclasses

    def replaceAllUsesWith(self, new_value: 'Value') -> None:
        """Replace all uses of this value with a new value.

        This is the MLIR-style method for updating the IR when a value
        is replaced by another (e.g., during lowering or optimization).

        Args:
            new_value: The new Value to replace this one with.
        """
        # IMPORTANT: Make a copy of the uses list before iterating!
        # OpOperand.set() modifies _uses, so we must not iterate the original.
        uses_copy = list(self._uses)

        for use in uses_copy:
            use.set(new_value)

    # ========== Deprecated API for backward compatibility ==========

    @property
    def defining_op(self):
        """Deprecated: Use get_defining_op() instead."""
        return self.get_defining_op()

    @defining_op.setter
    def defining_op(self, op):
        """Deprecated: defining_op is now managed by Value subclasses."""
        # For backward compatibility during migration
        self._defining_op = op

    @property
    def users(self) -> List:
        """Deprecated: Use get_uses() and iterate to get owner operations."""
        # Return list of operations for backward compatibility
        return [use.get_owner() for use in self._uses if use.get_owner() is not None]

    def add_user(self, op) -> None:
        """Deprecated: Use-def chain is now managed via OpOperand.

        This method is kept for backward compatibility but does nothing.
        The use-def chain is automatically maintained by OpOperand.set().
        """
        # No-op: use-def chain managed by OpOperand
        pass

    def get_users(self) -> List:
        """Deprecated: Use get_uses() instead.

        Returns:
            List of operations that use this value (for backward compatibility).
        """
        return self.users

    def __str__(self):
        return f"Value(type={self.type})"

    def __repr__(self):
        return f"Value(type={self.type})"


class BlockArgument(Value):
    """A Value that is an argument to a Block.

    BlockArguments represent entry block arguments in functions or
    block arguments passed during control flow (e.g., loop carried values).

    Attributes:
        _owner: The Block that owns this argument
        _arg_number: Index of this argument in the block's argument list
    """

    def __init__(self, value_type, owner_block: 'Block', arg_number: int):
        """Create a BlockArgument.

        Args:
            value_type: The type of this argument
            owner_block: The Block that owns this argument
            arg_number: Index of this argument in the block's argument list
        """
        super().__init__(value_type)
        self._owner = owner_block
        self._arg_number = arg_number

    def get_owner(self) -> 'Block':
        """Get the Block that owns this argument.

        Returns:
            The owning Block.
        """
        return self._owner

    def get_arg_number(self) -> int:
        """Get the index of this argument in the block's argument list.

        Returns:
            The argument index.
        """
        return self._arg_number

    def get_defining_op(self) -> None:
        """BlockArguments have no defining operation.

        Returns:
            Always None for BlockArgument.
        """
        return None

    def get_parent_block(self) -> 'Block':
        """Get the block that owns this argument.

        Returns:
            The owning Block.
        """
        return self._owner

    def __repr__(self):
        return f"BlockArgument(type={self.type}, arg_number={self._arg_number})"


class OpResult(Value):
    """A Value that is a result of an Operation.

    OpResults represent the output values produced by operations.

    Attributes:
        _owner: The Operation that produces this result
        _result_number: Index of this result in the operation's result list
    """

    def __init__(self, value_type, owner_op: 'Operation', result_number: int = 0):
        """Create an OpResult.

        Args:
            value_type: The type of this result
            owner_op: The Operation that produces this result
            result_number: Index of this result in the operation's result list
        """
        super().__init__(value_type)
        self._owner = owner_op
        self._result_number = result_number

    def get_owner(self) -> 'Operation':
        """Get the Operation that produces this result.

        Returns:
            The owning Operation.
        """
        return self._owner

    def get_result_number(self) -> int:
        """Get the index of this result in the operation's result list.

        Returns:
            The result index.
        """
        return self._result_number

    def get_defining_op(self) -> 'Operation':
        """Get the operation that defines this value.

        Returns:
            The owning Operation.
        """
        return self._owner

    def get_parent_block(self) -> Optional['Block']:
        """Get the parent block of the defining operation.

        Returns:
            The parent Block of the owning Operation, or None.
        """
        return self._owner.parent_block if self._owner else None

    def __repr__(self):
        return f"OpResult(type={self.type}, result_number={self._result_number})"


class ConstantValue(Value):
    """Represents a constant value in the IR.

    This is used to wrap scalar constants (int, float) as Value objects,
    ensuring all operands are Value type for uniform handling.

    ConstantValue has no defining operation.
    """

    # Class-level counter for unique IDs (used by AsmState for naming)
    _counter = 0

    def __init__(self, constant, value_type=None):
        """Create a constant value.

        Args:
            constant: The constant value (int, float, etc.)
            value_type: Optional type. If not provided, inferred from constant.
        """
        from .node import IntegerType

        # Track creation order for AsmState naming
        self._constant_id = ConstantValue._counter
        ConstantValue._counter += 1

        # Infer type if not provided
        if value_type is None:
            if isinstance(constant, int):
                value_type = IntegerType(width=32, signed=True)
            elif isinstance(constant, float):
                value_type = IntegerType(width=32, signed=True)  # TODO: FloatType
            else:
                value_type = IntegerType(width=32, signed=True)

        super().__init__(value_type)
        self.constant = constant

    def get_constant(self):
        """Get the constant value."""
        return self.constant

    def get_defining_op(self) -> None:
        """ConstantValue has no defining operation.

        Returns:
            Always None for ConstantValue.
        """
        return None

    def __str__(self):
        return f"{self.constant}"

    def __repr__(self):
        return f"ConstantValue({self.constant}, type={self.type})"
