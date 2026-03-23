"""Core type definitions for NNRT-L."""

import functools

from AGOPS.utility.task.expression import Var as ExprVar


def builtin(fn):
    """Mark a function as a builtin NNRT-L operation."""
    assert callable(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    setattr(wrapper, "__db_l_builtin__", True)
    return wrapper


def is_builtin(fn):
    """Check if a function is a builtin NNRT-L function."""
    return (
        getattr(fn, "__db_l_builtin__", False)
        or getattr(fn, "__nnrtl_builtin__", False)
    )


# Global counter for auto-naming tensors
_tensor_counter = 0


def _get_next_tensor_id():
    global _tensor_counter
    _tensor_counter += 1
    return _tensor_counter


class Var(ExprVar):
    """Symbolic variable for IR dimensions.

    Inherits from expression.Var to support arithmetic operations.
    Can be used in shape dimensions and loop bounds with full expression support.

    Example:
        m = Var("m")
        n = m * 16  # Returns Expr, can be used in IR
    """

    def __init__(self, name, dtype=None):
        super().__init__(label=name, dtype=dtype)

    @property
    def name(self):
        """Alias for label to maintain compatibility."""
        return self.label

    def __str__(self):
        return f"%{self.label}"

    def __repr__(self):
        return f"var<{self.label}>"


class FuncType:
    """Function type for NNRT-L functions."""

    def __init__(self, param_types):
        self.param_types = param_types


class Operand:
    """Operand type for IR operations."""

    def __init__(self, handle, dtype):
        self.handle = handle
        self.dtype = dtype


class ExecFunc:
    """Placeholder for executable function reference in translator."""
    pass


class constexpr:
    """
    This class is used to store a value that is known at compile-time.
    """

    def __init__(self, value):
        if isinstance(value, constexpr):
            self.value = value.value
        else:
            self.value = value

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return f"constexpr[{self.value}]"

    def __index__(self):
        return self.value

    def __add__(self, other):
        return constexpr(self.value + _constexpr_to_value(other))

    def __radd__(self, other):
        return constexpr(_constexpr_to_value(other) + self.value)

    def __sub__(self, other):
        return constexpr(self.value - _constexpr_to_value(other))

    def __rsub__(self, other):
        return constexpr(_constexpr_to_value(other) - self.value)

    def __mul__(self, other):
        return constexpr(self.value * _constexpr_to_value(other))

    def __mod__(self, other):
        return constexpr(self.value % _constexpr_to_value(other))

    def __rmod__(self, other):
        return constexpr(_constexpr_to_value(other) % self.value)

    def __rmul__(self, other):
        return constexpr(_constexpr_to_value(other) * self.value)

    def __truediv__(self, other):
        return constexpr(self.value / _constexpr_to_value(other))

    def __rtruediv__(self, other):
        return constexpr(_constexpr_to_value(other) / self.value)

    def __floordiv__(self, other):
        return constexpr(self.value // _constexpr_to_value(other))

    def __rfloordiv__(self, other):
        return constexpr(_constexpr_to_value(other) // self.value)

    def __gt__(self, other):
        return constexpr(self.value > _constexpr_to_value(other))

    def __rgt__(self, other):
        return constexpr(_constexpr_to_value(other) > self.value)

    def __ge__(self, other):
        return constexpr(self.value >= _constexpr_to_value(other))

    def __rge__(self, other):
        return constexpr(_constexpr_to_value(other) >= self.value)

    def __lt__(self, other):
        return constexpr(self.value < _constexpr_to_value(other))

    def __rlt__(self, other):
        return constexpr(_constexpr_to_value(other) < self.value)

    def __le__(self, other):
        return constexpr(self.value <= _constexpr_to_value(other))

    def __rle__(self, other):
        return constexpr(_constexpr_to_value(other) <= self.value)

    def __eq__(self, other):
        return constexpr(self.value == _constexpr_to_value(other))

    def __ne__(self, other):
        return constexpr(self.value != _constexpr_to_value(other))

    def __bool__(self):
        return bool(self.value)

    def __neg__(self):
        return constexpr(-self.value)

    def __and__(self, other):
        return constexpr(self.value & _constexpr_to_value(other))

    def logical_and(self, other):
        return constexpr(self.value and _constexpr_to_value(other))

    def __or__(self, other):
        return constexpr(self.value | _constexpr_to_value(other))

    def __xor__(self, other):
        return constexpr(self.value ^ _constexpr_to_value(other))

    def logical_or(self, other):
        return constexpr(self.value or _constexpr_to_value(other))

    def __pos__(self):
        return constexpr(+self.value)

    def __invert__(self):
        return constexpr(~self.value)

    def __pow__(self, other):
        return constexpr(self.value**_constexpr_to_value(other))

    def __rpow__(self, other):
        return constexpr(_constexpr_to_value(other)**self.value)

    def __rshift__(self, other):
        return constexpr(self.value >> _constexpr_to_value(other))

    def __lshift__(self, other):
        return constexpr(self.value << _constexpr_to_value(other))

    def __not__(self):
        return constexpr(not self.value)

    def __iter__(self):
        return iter(self.value)

    def __call__(self, *args, **kwds):
        return self.value(*args, **kwds)


class static_range:
    """Compile-time unrolled loop range.

    When the translator encounters static_range, it unrolls the loop body
    during translation. The loop variable is constexpr(int), which can be
    used for compile-time conditions and address selection.
    """
    def __init__(self, *args):
        pass  # Not executed at runtime; used only for translator identity checks.

    def __iter__(self):
        """Make Pylint recognize this as iterable. Never called at runtime; the translator unrolls the loop at AST level."""
        return iter([])


def _constexpr_to_value(v):
    if isinstance(v, constexpr):
        return v.value
    return v


# =============================================================================
# Element byte width utilities
# =============================================================================

# Local fallback mapping for debug mode (when AGOPS.utility is not available)
_LOCAL_DTYPE_BYTES = {
    'fp16': 2, 'float16': 2, 'half': 2,
    'fp32': 4, 'float32': 4, 'float': 4,
    'int8': 1, 'uint8': 1,
    'int16': 2, 'uint16': 2,
    'int32': 4, 'uint32': 4,
    'int64': 8, 'uint64': 8,
    'bf16': 2, 'bfloat16': 2,
    'fp8': 1, 'int4': 0.5,
    'fp64': 8, 'float64': 8,
}


def get_elem_bytes(dtype) -> int:
    """Get element size in bytes from dtype.

    This is the unified function for getting element byte width from dtype.
    It handles multiple input types:
    - int (SHType enum value): look up in map_of_bytes_width
    - str (dtype string like 'fp16'): convert to SHType first, then look up
    - None: default to 2 (fp16)

    Args:
        dtype: Data type, can be SHType (int), string (e.g., 'fp16'), or None.

    Returns:
        Element size in bytes. Defaults to 2 (fp16) if dtype is unknown.

    Example:
        >>> get_elem_bytes('fp16')
        2
        >>> get_elem_bytes('fp32')
        4
        >>> get_elem_bytes(None)
        2
    """
    if dtype is None:
        return 2  # Default fp16

    # Try to use AGOPS.utility mappings first (for full environment)
    try:
        from AGOPS.utility import map_of_bytes_width, Str2SHType

        # If dtype is already SHType (int), look up directly
        if isinstance(dtype, int) and dtype in map_of_bytes_width:
            return int(map_of_bytes_width[dtype])

        # If dtype is string, convert to SHType first
        if isinstance(dtype, str):
            sh_type = Str2SHType.get(dtype)
            if sh_type is not None and sh_type in map_of_bytes_width:
                return int(map_of_bytes_width[sh_type])
            # Fallback to local mapping for string
            return _LOCAL_DTYPE_BYTES.get(dtype.lower(), 2)

    except ImportError:
        # Debug mode: use local fallback
        pass

    # Local fallback for string dtype
    if isinstance(dtype, str):
        return _LOCAL_DTYPE_BYTES.get(dtype.lower(), 2)

    return 2  # Default fp16
