"""Tensor type definitions for NNRT-L."""

import inspect
from .dtype import is_builtin
from .tensor_impl import infer_stride_continuous
from .contiguity import is_row_major_contiguous
from .dynamic import (
    is_static_value,
    any_dynamic,
)
from .memory_space import MemorySpace


# Sentinel value for unprocessed core dimension state
# -1 means "not yet processed by CoreDimMaterializePass"
# After processing: int (e.g., 0) = core view, None = merged mode
CORE_DIM_UNPROCESSED = -1


class Tensor(object):
    """Tensor type with shape, stride, and offset information.

    Attributes:
        shape: Tensor shape
        stride: Memory strides
        offset: Memory offset
        addr: Base address
        dtype: Data type
        loc: Memory space (TCM or L2)
        core_dim_axis: Core dimension info for CoreDimMaterializePass
            - CORE_DIM_UNPROCESSED (-1): Not yet processed
            - int (e.g., 0): Has core dimension at this axis (core view)
            - None: No core dimension (merged mode)
    """

    def __init__(self, shape=None, shtensor=None, loc=None):
        if shtensor is not None:
            self.__init_from_shtensor__(shtensor)
        else:
            self.shape = shape
            self.stride = infer_stride_continuous(shape)
            self.offset = 0

            self.addr = None  # Base address
            self.dtype = None  # Data type

        self.shtensor = shtensor
        self.name = None  # Optional name for MLIR-style printing
        # Memory space: TCM (func args), L2 (load results)
        self.loc = loc if loc is not None else MemorySpace.TCM
        # Core dimension axis (for CoreDimMaterializePass)
        # -1 = unprocessed, int >= 0 = core view, None = merged mode
        self.core_dim_axis = CORE_DIM_UNPROCESSED
        # Optional metadata for "which logical axis core dim is split from".
        # logical axis: index in shape without explicit core dim.
        # explicit axis: index in shape with explicit core dim.
        self.core_split_logical_axis = None
        self.core_split_explicit_axis = None

    def __init_from_shtensor__(self, shtensor):
        self.shtensor = shtensor
        self.shape = shtensor.shape
        self.stride = infer_stride_continuous(self.shape)
        self.offset = 0
        self.addr = shtensor.addr
        self.dtype = shtensor.dtype

    def __str__(self):
        shape_str = "x".join(map(str, self.shape))
        if self.name:
            return f"%{self.name}"
        return f"tensor<{shape_str}>"

    def __repr__(self):
        shape_str = "x".join(map(str, self.shape))
        stride_str = ", ".join(map(str, self.stride))
        name_part = f", name='{self.name}'" if self.name else ""
        return f"Tensor(shape=[{shape_str}], stride=[{stride_str}], offset={self.offset}{name_part})"

    def is_axis_contiguous(self, l_axis, r_axis):
        """Check if two adjacent axes are contiguous in memory.

        Args:
            l_axis: Left axis index (lower dimension)
            r_axis: Right axis index (higher dimension)

        Returns:
            True if stride[l_axis] == shape[r_axis] * stride[r_axis]
            None if the comparison involves dynamic values (unknown at compile time)
        """
        l_stride = self.stride[l_axis]
        r_shape = self.shape[r_axis]
        r_stride = self.stride[r_axis]

        # Check if any of the values are dynamic
        if any_dynamic([l_stride, r_shape, r_stride]):
            # Cannot determine contiguity at compile time
            return None

        # All values are static, perform the comparison
        return l_stride == r_shape * r_stride

    def is_contiguous(self):
        """Check if stride is contiguous (row-major/C-contiguous).

        For dimensions with size 1, the stride value doesn't affect memory
        access patterns, so we ignore those dimensions when checking contiguity.

        Returns:
            True if the tensor is contiguous.
            False if the tensor is definitely not contiguous.
            None if contiguity cannot be determined at compile time (dynamic values).
        """
        return is_row_major_contiguous(self.shape, self.stride)

    def format_full(self):
        """Format with full type info, omitting contiguous stride and zero offset."""
        shape_str = "x".join(map(str, self.shape))
        type_str = f"tensor<{shape_str}>"

        # Collect non-default attributes
        attrs = []
        contiguous = self.is_contiguous()
        # Show stride if not contiguous or if contiguity is unknown (dynamic)
        if contiguous is not True:
            stride_str = "x".join(map(str, self.stride))
            attrs.append(f"stride = [{stride_str}]")

        # Check if offset is non-zero or dynamic
        offset_is_zero = is_static_value(self.offset) and self.offset == 0
        if not offset_is_zero:
            attrs.append(f"offset = {self.offset}")

        if attrs:
            attrs_str = ", ".join(attrs)
            return f"{type_str} {{{attrs_str}}}"
        return type_str

    def clone(self):
        """Create a deep copy of this tensor type.

        Returns a new Tensor with all attributes copied. The new tensor is
        independent of the original - modifications to one won't affect the other.
        """
        new_tensor = Tensor(shape=list(self.shape))
        new_tensor.stride = list(self.stride) if self.stride else None
        new_tensor.offset = self.offset
        new_tensor.addr = self.addr
        new_tensor.dtype = self.dtype
        new_tensor.loc = self.loc
        new_tensor.name = self.name
        new_tensor.shtensor = self.shtensor
        new_tensor.core_dim_axis = self.core_dim_axis
        new_tensor.core_split_logical_axis = self.core_split_logical_axis
        new_tensor.core_split_explicit_axis = self.core_split_explicit_axis
        # Copy optional attributes if present
        if hasattr(self, 'core_num'):
            new_tensor.core_num = self.core_num
        if hasattr(self, 'in_core_view'):
            new_tensor.in_core_view = self.in_core_view
        if hasattr(self, 'tile_offset_stride'):
            new_tensor.tile_offset_stride = self.tile_offset_stride
        return new_tensor

    def reshape(self, new_shape, _builder=None):
        ...

    def transpose(self, permute, _builder=None):
        ...

    def subview(self, offsets, sizes, _builder=None):
        ...

    def reinterpret_cast(self, offset, shape, stride=None, _builder=None):
        ...

    def collapse(self, _builder=None):
        ...


def nnrtl_tensor_member_fn(fn):
    """Decorator to register a function as a tensor member function."""
    assert callable(fn)
    orig_sig = inspect.signature(fn)
    has_args = len(orig_sig.parameters.keys() - {"_builder", "_generator"}) > 1

    if not fn.__doc__:
        fn.__doc__ = ""
    fn.__doc__ += f"""
    This function can also be called as a member function on :py:class:`tensor`,
    as :code:`x.{fn.__name__}({"..." if has_args else ""})` instead of
    :code:`{fn.__name__}(x{", ..." if has_args else ""})`.
    """

    def wrapper(*arg, **kwargs):
        return fn(*arg, **kwargs)

    new_params = list(orig_sig.parameters.values())
    new_params[0] = new_params[0].replace(name='self')
    new_sig = orig_sig.replace(parameters=new_params)
    wrapper.__signature__ = new_sig
    wrapper.__doc__ = f"Forwards to :py:func:`{fn.__name__}` free function"
    # If fn is a builtin, mark the wrapper as a builtin too.
    if is_builtin(fn):
        setattr(wrapper, "__db_l_builtin__", True)
        setattr(wrapper, "__nnrtl_builtin__", True)

    setattr(Tensor, fn.__name__, wrapper)
    return fn
