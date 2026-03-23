"""Tensor view operations for NNRT-L."""

import math

from .tools import builtin
from ..types import nnrtl_tensor_member_fn, Tensor
from ..types.tensor_impl import infer_stride_continuous
from ..types.dynamic import (
    is_dynamic_value,
    is_static_value,
    all_static,
    any_dynamic,
    safe_eq,
    safe_ne,
    safe_lt,
    safe_mul,
    safe_prod,
    symbolic_eq,
    symbolic_lt,
    ExprUtils,
)

LOG_HEAD = "NNRT-L Tensor View:: "


def _update_meta_data(offset, shape, stride, address=None, dtype=None, loc=None):
    res = Tensor(shape)
    res.offset = offset
    res.stride = stride
    res.addr = address
    res.dtype = dtype
    if loc is not None:
        res.loc = loc
    return res


@builtin
def split(tensor, axis, factor, _builder=None):
    """Split a tensor along an axis by the given factor."""
    return _builder.create_split(tensor, axis, factor)


@nnrtl_tensor_member_fn
@builtin
def transpose(tensor, permute, _builder=None):
    """Transpose a tensor according to the given permutation."""
    if _builder is not None:
        return _builder.create_transpose(tensor, permute)
    else:
        assert permute[-1] == len(tensor.shape) - 1
        assert len(permute) == len(tensor.shape)
        ck_replace_axis = [-1 for i in range(len(permute))]
        for i in permute:
            ck_replace_axis[i] = 1

        assert math.prod(ck_replace_axis) > 0, "has repeated axis."

        return _update_meta_data(tensor.offset,
                                 [tensor.shape[i] for i in permute],
                                 [tensor.stride[i] for i in permute],
                                 getattr(tensor, 'addr', None),
                                 getattr(tensor, 'dtype', None),
                                 getattr(tensor, 'loc', None))


@nnrtl_tensor_member_fn
@builtin
def reshape(tensor, new_shape, _builder=None):
    """Reshape a tensor to a new shape.

    Supports dynamic values in shape. When shapes contain dynamic values,
    the stride computation continues with expressions, and validation
    checks are skipped for dynamic dimensions.
    """
    if _builder is not None:
        return _builder.create_reshape(tensor, new_shape)

    # Check total elements match (only if both shapes are fully static)
    if all_static(tensor.shape) and all_static(new_shape):
        assert math.prod(tensor.shape) == math.prod(new_shape), \
            f"{LOG_HEAD}Total number of elements must remain the same in reshape."

    old_shape = list(tensor.shape)
    old_stride = list(tensor.stride)
    n_stride = [0 for _ in range(len(new_shape))]

    old_i, new_i = 0, 0
    while old_i < len(old_shape) and new_i < len(new_shape):
        old_end = old_i + 1
        new_end = new_i + 1
        old_prod = old_shape[old_i]
        new_prod = new_shape[new_i]

        # Match one reshape segment where products of old/new dims are equal.
        max_iter = len(old_shape) + len(new_shape)
        iter_count = 0
        while iter_count < max_iter:
            eq_result = safe_eq(old_prod, new_prod)
            if eq_result is None:
                eq_result = symbolic_eq(old_prod, new_prod)
            if eq_result is True:
                break

            lt_result = safe_lt(old_prod, new_prod)
            if lt_result is None:
                lt_result = symbolic_lt(old_prod, new_prod)

            if lt_result is True:
                if old_end >= len(old_shape):
                    break
                old_prod = safe_mul(old_prod, old_shape[old_end])
                old_end += 1
            elif lt_result is False:
                if new_end >= len(new_shape):
                    break
                new_prod = safe_mul(new_prod, new_shape[new_end])
                new_end += 1
            else:
                # Symbolic compare is unknown; try to absorb size-1 dimensions.
                if old_end < len(old_shape) and safe_eq(old_shape[old_end], 1) is True:
                    old_prod = safe_mul(old_prod, old_shape[old_end])
                    old_end += 1
                elif new_end < len(new_shape) and safe_eq(new_shape[new_end], 1) is True:
                    new_prod = safe_mul(new_prod, new_shape[new_end])
                    new_end += 1
                else:
                    break
            iter_count += 1

        # Check whether old axes in this segment are contiguous enough to merge.
        for ok in range(old_i, old_end - 1):
            expected = safe_mul(old_shape[ok + 1], old_stride[ok + 1])
            ne_result = safe_ne(old_stride[ok], expected)
            if ne_result is True:
                raise RuntimeError(
                    f"{LOG_HEAD}Cannot reshape tensor due to non-continuous memory layout."
                )

        # Use the innermost old stride as anchor, then back-propagate in new segment.
        n_stride[new_end - 1] = old_stride[old_end - 1]
        nk = new_end - 1
        while nk > new_i:
            n_stride[nk - 1] = safe_mul(n_stride[nk], new_shape[nk])
            nk -= 1

        old_i = old_end
        new_i = new_end

    # Fill unmatched trailing new dims conservatively with last known stride.
    if new_i >= 1:
        last_stride = n_stride[new_i - 1]
    elif old_stride:
        last_stride = old_stride[0]
    else:
        last_stride = safe_prod(old_shape)

    for nk in range(new_i, len(new_shape)):
        n_stride[nk] = last_stride

    return _update_meta_data(tensor.offset, new_shape, n_stride,
                             getattr(tensor, 'addr', None),
                             getattr(tensor, 'dtype', None),
                             getattr(tensor, 'loc', None))


@nnrtl_tensor_member_fn
@builtin
def reinterpret_cast(tensor, offset, shape, stride=None, _builder=None):
    """Reinterpret a tensor with new offset, shape, and optionally stride."""
    if _builder is not None:
        return _builder.create_reinterpret_cast(tensor, offset, shape, stride)
    n_stride = []
    if stride is None:
        n_stride = infer_stride_continuous(shape)
    else:
        n_stride = stride

    return _update_meta_data(offset, shape, n_stride,
                             getattr(tensor, 'addr', None),
                             getattr(tensor, 'dtype', None),
                             getattr(tensor, 'loc', None))




@nnrtl_tensor_member_fn
@builtin
def subview(tensor, offsets, sizes, _builder=None):
    """Create a subview of a tensor with the given offsets and sizes."""
    if _builder is not None:
        return _builder.create_subview(tensor, offsets, sizes)
    rank = len(tensor.shape)
    assert len(offsets) == rank and len(sizes) == rank, \
        f"{LOG_HEAD}Offsets and sizes must have the same rank as the tensor."

    o_stride = tensor.stride
    o_shape = tensor.shape
    
    # calculate target offset (supports dynamic expressions)
    new_offset = tensor.offset if hasattr(tensor, 'offset') else 0
    for i in range(rank):
        # Only do bounds check for static values
        if all_static([offsets[i], sizes[i], o_shape[i]]):
            assert offsets[i] + sizes[i] <= o_shape[i], \
                f"{LOG_HEAD}Subview exceeds tensor dimensions."
        # offset calculation works with both static and dynamic values
        new_offset = new_offset + offsets[i] * o_stride[i]

    # Simplify offset expression using sympy (returns Expr, not string)
    new_offset = ExprUtils.simplify(new_offset)

    return _update_meta_data(new_offset, sizes, o_stride,
                             getattr(tensor, 'addr', None),
                             getattr(tensor, 'dtype', None),
                             getattr(tensor, 'loc', None))


@nnrtl_tensor_member_fn
@builtin
def collapse(tensor, _builder=None):
    """Collapse contiguous dimensions of a tensor.

    When shape or stride contain dynamic values, contiguity cannot be
    determined at compile time. In such cases, we conservatively avoid
    merging dimensions that might not be contiguous.
    """
    if _builder is not None:
        return _builder.create_collapse(tensor)
    rank = len(tensor.shape)
    if rank <= 1:
        return tensor

    n_shape = []
    n_stride = []
    oi, oj = [0, 1]
    while oi < rank:
        # Check contiguity - only merge if definitely contiguous (True)
        # If None (unknown) or False, don't merge
        while oj < rank:
            contiguous = tensor.is_axis_contiguous(oj - 1, oj)
            if contiguous is not True:
                # Not definitely contiguous - stop merging
                break
            oj += 1

        # merge from oi to oj-1
        merged_size = 1
        for k in range(oi, oj):
            merged_size = safe_mul(merged_size, tensor.shape[k])
        n_shape.append(merged_size)
        n_stride.append(tensor.stride[oj - 1])

        oi = oj
        oj += 1

    return _update_meta_data(tensor.offset, n_shape, n_stride,
                             getattr(tensor, 'addr', None),
                             getattr(tensor, 'dtype', None),
                             getattr(tensor, 'loc', None))
