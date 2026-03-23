"""Type definitions for NNRT-L."""

from .dtype import (
    builtin,
    is_builtin,
    Var,
    FuncType,
    Operand,
    ExecFunc,
    constexpr,
    static_range,
    get_elem_bytes,
)
from .tensor import *
from .memory_space import MemorySpace
from .addr_generator import AddrGeneratorType
from .dynamic import (
    # Type checking
    is_dynamic_value,
    is_static_value,
    all_static,
    any_dynamic,
    # Safe comparison
    safe_eq,
    safe_ne,
    safe_lt,
    safe_le,
    safe_gt,
    safe_ge,
    # Safe arithmetic
    safe_mul,
    safe_add,
    safe_sub,
    safe_div,
    safe_prod,
    # Expr utility class
    ExprUtils,
)
