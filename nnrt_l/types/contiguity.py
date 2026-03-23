"""Shared contiguity checks for tensor layouts."""

from typing import Any, Optional, Sequence

from .dynamic import safe_eq, safe_mul, symbolic_eq


def _unwrap_constexpr(value: Any) -> Any:
    """Unwrap constexpr-like wrappers to their inner value."""
    return value.value if hasattr(value, "value") else value


def _safe_symbolic_eq(lhs: Any, rhs: Any) -> Optional[bool]:
    """Best-effort equality check for static/symbolic values."""
    lhs = _unwrap_constexpr(lhs)
    rhs = _unwrap_constexpr(rhs)

    eq = safe_eq(lhs, rhs)
    if eq is not None:
        return bool(eq)

    sym = symbolic_eq(lhs, rhs)
    if sym is None:
        return None
    return bool(sym)


def is_row_major_contiguous(shape: Sequence[Any], stride: Sequence[Any]) -> Optional[bool]:
    """Check row-major contiguity with dynamic/symbolic awareness.

    Returns:
        True: definitely contiguous.
        False: definitely non-contiguous.
        None: cannot be proven either way with current symbolic information.
    """
    if not shape or not stride:
        return True
    if len(shape) != len(stride):
        return False

    expected = 1
    unknown = False
    for dim, actual_stride in zip(reversed(shape), reversed(stride)):
        dim = _unwrap_constexpr(dim)
        actual_stride = _unwrap_constexpr(actual_stride)

        # Unit dimensions do not constrain contiguity.
        dim_is_one = _safe_symbolic_eq(dim, 1)
        if dim_is_one is not True:
            stride_match = _safe_symbolic_eq(actual_stride, expected)
            if stride_match is False:
                return False
            if stride_match is None or dim_is_one is None:
                unknown = True

        expected = safe_mul(expected, dim)

    return None if unknown else True
