"""Tensor implementation utilities."""

from .dynamic import safe_mul

# Re-export dynamic utilities for backward compatibility
from .dynamic import (
    is_dynamic_value,
    is_static_value,
    all_static,
    any_dynamic,
    safe_eq,
    safe_mul,
)


def infer_stride_continuous(shape):
    """Infer strides for a contiguous tensor with the given shape.

    Supports both static and dynamic shape dimensions.
    """
    stride = [1]
    for i in shape[::-1]:
        stride.append(safe_mul(stride[-1], i))
    return list(reversed(stride[:-1]))
