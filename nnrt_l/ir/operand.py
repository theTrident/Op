"""OpOperand - MLIR-style operand wrapper for use-def chain management.

This module provides OpOperand, which wraps a Value reference as an operand
to an Operation. The OpOperand automatically maintains the use-def chain:
- When set() is called, the operand is added to the Value's uses list
- When drop() or set(new_value) is called, it is removed from the old Value's uses list

This follows MLIR's UseDefLists pattern:
https://mlir.llvm.org/doxygen/UseDefLists_8h_source.html
"""

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .value import Value
    from .node import Operation


class OpOperand:
    """Represents a use of a Value as an operand to an Operation.

    This is the MLIR-style operand wrapper that maintains the use-def chain.
    When an OpOperand is assigned a Value, it automatically:
    1. Removes itself from the old Value's uses list (if any)
    2. Adds itself to the new Value's uses list

    Attributes:
        _owner: The Operation that owns this operand
        _operand_number: Index of this operand in the owner's operand list
        _value: The Value being referenced (or None)
    """

    __slots__ = ('_owner', '_operand_number', '_value')

    def __init__(self, owner: 'Operation', operand_number: int, value: Optional['Value'] = None):
        """Create an OpOperand.

        Args:
            owner: The Operation that owns this operand
            operand_number: Index of this operand in the owner's operand list
            value: Optional initial Value to reference
        """
        self._owner = owner
        self._operand_number = operand_number
        self._value: Optional['Value'] = None
        if value is not None:
            self.set(value)

    def get(self) -> Optional['Value']:
        """Get the Value referenced by this operand.

        Returns:
            The Value being referenced, or None if not set.
        """
        return self._value

    def set(self, new_value: Optional['Value']) -> None:
        """Set the Value, automatically maintaining use-def chain.

        This method:
        1. Removes this operand from the old Value's _uses list (if any)
        2. Sets the new Value reference
        3. Adds this operand to the new Value's _uses list (if not None)

        Args:
            new_value: The new Value to reference, or None to clear
        """
        # Remove from old value's use list
        if self._value is not None:
            uses = self._value._uses
            if uses is not None and self in uses:
                uses.remove(self)

        self._value = new_value

        # Add to new value's use list
        if new_value is not None:
            uses = getattr(new_value, '_uses', None)
            if uses is not None:
                uses.append(self)

    def get_owner(self) -> 'Operation':
        """Get the Operation that owns this operand.

        Returns:
            The owning Operation.
        """
        return self._owner

    def get_operand_number(self) -> int:
        """Get the index of this operand in the owner's operand list.

        Returns:
            The operand index.
        """
        return self._operand_number

    def drop(self) -> None:
        """Remove this operand from its Value's use list and clear the reference.

        After calling drop(), get() will return None.
        """
        self.set(None)

    def __repr__(self) -> str:
        value_str = f"%{self._value.name}" if self._value and hasattr(self._value, 'name') else "None"
        owner_str = type(self._owner).__name__ if self._owner else "None"
        return f"OpOperand({value_str}, owner={owner_str}, idx={self._operand_number})"
