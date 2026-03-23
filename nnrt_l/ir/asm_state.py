"""MLIR-style AsmState for SSA name allocation during printing.

This module provides the assembly state infrastructure for printing IR.
Following MLIR's design, Values do not store names - names are dynamically
allocated during printing by AsmState/SSANameState.

See: https://discourse.llvm.org/t/get-the-ssa-name-of-value/60025
"""

from typing import Dict, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .value import Value


class SSANameState:
    """Manages SSA name allocation during printing (MLIR-style).

    Names are assigned dynamically when a Value is first encountered.
    Operations can suggest names via get_asm_result_names() interface.
    """

    def __init__(self):
        self._value_to_name: Dict[int, str] = {}  # id(value) -> name
        self._counter = 0

    def get_name(self, value: 'Value') -> str:
        """Get or allocate a name for a value.

        If the value already has a name assigned, return it.
        Otherwise, check if the defining operation suggests a name,
        and if not, allocate a numeric name.

        Args:
            value: The Value to get a name for

        Returns:
            The SSA name (without % prefix)
        """
        value_id = id(value)
        if value_id in self._value_to_name:
            return self._value_to_name[value_id]

        # Check if the defining op suggests a name
        name = self._get_suggested_name(value)
        if name is None:
            name = str(self._counter)
            self._counter += 1

        self._value_to_name[value_id] = name
        return name

    def _get_suggested_name(self, value: 'Value') -> Optional[str]:
        """Check if the defining operation suggests a name.

        Operations can implement get_asm_result_names() to provide
        meaningful names for their results (e.g., 'addr_gen_rdma_0').

        Args:
            value: The Value to check

        Returns:
            Suggested name string, or None if no suggestion
        """
        defining_op = getattr(value, 'defining_op', None)
        if defining_op is None:
            # Also check get_defining_op() method
            if hasattr(value, 'get_defining_op'):
                defining_op = value.get_defining_op()
            if defining_op is None:
                return None

        if hasattr(defining_op, 'get_asm_result_names'):
            names = {}

            def set_name_fn(v, n):
                names[id(v)] = n

            defining_op.get_asm_result_names(set_name_fn)
            return names.get(id(value))
        return None


class AsmState:
    """Assembly state for printing IR (MLIR-style).

    This class manages all state needed during IR printing, including
    SSA name allocation. Create one AsmState per print operation.

    Usage:
        asm_state = AsmState()
        name = asm_state.get_value_name(value)  # Returns "0", "1", etc.
        print(f"%{name}")  # Prints "%0", "%1", etc.
    """

    def __init__(self):
        self.ssa_name_state = SSANameState()

    def get_value_name(self, value: 'Value') -> str:
        """Get the SSA name for a value.

        Args:
            value: The Value to get a name for

        Returns:
            The SSA name (without % prefix)
        """
        return self.ssa_name_state.get_name(value)
