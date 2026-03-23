"""Tensor type conversion utilities.

This module provides unified conversion between high-level tensor types
and KlTensorType, ensuring consistency between:
- ir/printer.py (display)
- codegen/agops_backend.py (code generation)
- codegen/numpy_backend.py (simulation)

The key principle (from CLAUDE.md): Printer IR output must match
backend's actual data handling.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

from .core_parallel import CoreParallelInfo
from .stride_utils import resolve_value, format_stride_for_printer


@dataclass
class TensorInfo:
    """Extracted tensor information for backend processing.

    This provides a unified view of tensor data that can be used by
    both the IR printer and backend code generators.
    """
    name: str
    shape: Tuple[int, ...]
    dtype: Any
    addr: Union[int, Any]  # May be symbolic
    loc: Any  # MemoryLocation enum
    stride: Optional[List[List[Any]]] = None
    core_map: Optional[Any] = None
    core_parallel_info: Optional[CoreParallelInfo] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for backend consumption."""
        return {
            'name': self.name,
            'shape': self.shape,
            'dtype': self.dtype,
            'addr': self.addr,
            'loc': self.loc,
            'stride': self.stride,
            'core_map': self.core_map,
            'core_parallel_info': self.core_parallel_info,
        }

    def format_for_printer(self) -> str:
        """Format tensor info for IR printer output."""
        parts = []

        # Shape
        shape_str = "x".join(str(d) for d in self.shape)
        parts.append(f"shape=[{shape_str}]")

        # Dtype
        if self.dtype is not None:
            dtype_str = str(self.dtype) if not isinstance(self.dtype, int) else f"dtype{self.dtype}"
            parts.append(f"dtype={dtype_str}")

        # Location
        if self.loc is not None:
            parts.append(f"loc={self.loc}")

        # Address
        if self.addr is not None:
            if isinstance(self.addr, int):
                parts.append(f"addr=0x{self.addr:x}")
            else:
                parts.append(f"addr={self.addr}")

        # Strides
        if self.stride is not None:
            parts.append(f"stride={format_stride_for_printer(self.stride)}")

        # Core map
        if self.core_map is not None:
            parts.append(f"core_map={self.core_map}")

        return ", ".join(parts)


class TensorConverter:
    """Unified tensor type converter.

    Provides conversion between various tensor representations:
    - High IR tensor types (Tensor, Value.type)
    - Kl-IR tensor types (KlTensorType)
    - Backend tensor types (SHTensor for AGOPS)
    """

    def __init__(self, default_core_num: int = 4, default_elem_bytes: int = 2):
        """Initialize converter.

        Args:
            default_core_num: Default number of cores (4)
            default_elem_bytes: Default element size in bytes (2 for fp16)
        """
        self.default_core_num = default_core_num
        self.default_elem_bytes = default_elem_bytes

    def extract_from_kl_tensor(self, kl_type: Any,
                                name: Optional[str] = None) -> TensorInfo:
        """Extract TensorInfo from KlTensorType.

        Args:
            kl_type: KlTensorType instance
            name: Optional name override

        Returns:
            TensorInfo with extracted data
        """
        if kl_type is None:
            return None

        # Extract shape
        shape = tuple(kl_type.shape) if kl_type.shape else ()

        # Extract dtype
        dtype = getattr(kl_type, 'dtype', None)

        # Extract location
        location = getattr(kl_type, 'location', None)

        # Extract address (may be symbolic)
        addr = getattr(kl_type, 'addr', 0)
        if not isinstance(addr, int):
            # Keep symbolic address as-is
            pass

        # Extract strides
        strides = getattr(kl_type, 'strides', None)

        # Extract core_map
        core_map = getattr(kl_type, 'core_map', None)

        # Create CoreParallelInfo from core_map if present
        core_parallel_info = None
        if core_map is not None:
            core_parallel_info = CoreParallelInfo(
                core_axis=getattr(core_map, 'axis', 0),
                core_num=getattr(core_map, 'core_num', self.default_core_num),
            )

        return TensorInfo(
            name=name or getattr(kl_type, 'name', 'tensor'),
            shape=shape,
            dtype=dtype,
            addr=addr,
            loc=location,
            stride=strides,
            core_map=core_map,
            core_parallel_info=core_parallel_info,
        )

    def extract_from_kl_value(self, kl_value: Any,
                               name: Optional[str] = None) -> TensorInfo:
        """Extract TensorInfo from KL Value.

        Args:
            kl_value: Value instance with type attribute (containing KlTensorType)
            name: Optional name override

        Returns:
            TensorInfo with extracted data
        """
        if kl_value is None:
            return None

        # Value uses .type attribute (not .tensor_type)
        kl_type = getattr(kl_value, 'type', None)
        if kl_type is None:
            # Fallback for backward compat
            kl_type = getattr(kl_value, 'tensor_type', None)
        if kl_type is None:
            return None

        return self.extract_from_kl_tensor(
            kl_type,
            name=name or getattr(kl_value, 'name', 'tensor')
        )

    def extract_from_high_ir_value(self, value: Any,
                                    name: Optional[str] = None) -> TensorInfo:
        """Extract TensorInfo from high-level IR Value.

        Args:
            value: High IR Value with type attribute
            name: Optional name override

        Returns:
            TensorInfo with extracted data
        """
        if value is None:
            return None

        value_type = getattr(value, 'type', None)
        if value_type is None:
            return None

        # Extract shape
        shape = tuple(getattr(value_type, 'shape', ()))

        # Extract dtype
        dtype = getattr(value_type, 'dtype', None)

        # Extract stride (high IR uses 'stride' attribute)
        stride = getattr(value_type, 'stride', None)

        # For high IR, location is determined by context (TCM for function args)
        location = None

        # Extract address
        addr = getattr(value_type, 'address', 0)
        if addr is None:
            addr = 0

        # Check for core_parallel_info from parent ops
        core_parallel_info = getattr(value, '_core_parallel_info', None)
        if core_parallel_info is not None and not isinstance(core_parallel_info, CoreParallelInfo):
            # Convert from backend-specific format
            core_parallel_info = CoreParallelInfo(
                core_axis=getattr(core_parallel_info, 'core_axis', 0),
                core_num=getattr(core_parallel_info, 'core_num', self.default_core_num),
            )

        return TensorInfo(
            name=name or getattr(value, 'name', 'value'),
            shape=shape,
            dtype=dtype,
            addr=addr,
            loc=location,
            stride=None,  # High IR doesn't have KL-format stride
            core_map=None,
            core_parallel_info=core_parallel_info,
        )

    def resolve_shape(self, shape: Tuple) -> Tuple[int, ...]:
        """Resolve shape with potential constexpr values.

        Args:
            shape: Shape tuple that may contain constexpr objects

        Returns:
            Shape tuple with resolved integer values
        """
        return tuple(resolve_value(d) for d in shape)


def extract_tensor_info(tensor: Any, name: Optional[str] = None) -> Optional[TensorInfo]:
    """Convenience function to extract TensorInfo from various tensor types.

    Automatically detects the tensor type and uses appropriate extraction method.

    Args:
        tensor: Tensor object (KlTensorType, Value, or High IR Tensor)
        name: Optional name override

    Returns:
        TensorInfo or None if extraction fails
    """
    if tensor is None:
        return None

    converter = TensorConverter()
    tensor_type_name = type(tensor).__name__

    # KlTensorType
    if tensor_type_name == 'KlTensorType':
        return converter.extract_from_kl_tensor(tensor, name)

    # Value (unified Value class used for both High IR and KL values)
    if tensor_type_name == 'Value':
        # Check if it's a KL Value (has KlTensorType as type)
        value_type = getattr(tensor, 'type', None)
        if value_type is not None and type(value_type).__name__ == 'KlTensorType':
            return converter.extract_from_kl_value(tensor, name)
        else:
            return converter.extract_from_high_ir_value(tensor, name)

    # High IR Value (has type attribute with shape)
    if hasattr(tensor, 'type') and hasattr(tensor.type, 'shape'):
        return converter.extract_from_high_ir_value(tensor, name)

    # If tensor has tensor_type attribute (backward compat)
    if hasattr(tensor, 'tensor_type'):
        return converter.extract_from_kl_tensor(tensor.tensor_type, name)

    return None


def format_tensor_for_backend(tensor_info: TensorInfo,
                               backend_type: str = 'agops') -> Dict[str, Any]:
    """Format TensorInfo for specific backend consumption.

    Args:
        tensor_info: TensorInfo to format
        backend_type: Target backend ('agops' or 'numpy')

    Returns:
        Dictionary with backend-specific tensor representation
    """
    if tensor_info is None:
        return None

    base = tensor_info.to_dict()

    if backend_type == 'agops':
        # AGOPS needs specific field names
        result = {
            'name': base['name'],
            'shape': base['shape'],
            'dtype': base['dtype'],
            'addr': base['addr'],
            'location': base['location'],
            'strides': base['strides'],
        }
        # Add core_map in AGOPS format
        if base['core_map'] is not None:
            result['core_map'] = {
                'axis': getattr(base['core_map'], 'axis', 0),
                'tile_num': getattr(base['core_map'], 'core_num', 4),
                'tile_id_list': list(getattr(base['core_map'], 'core_ids', [0, 1, 2, 3])),
            }
        return result

    elif backend_type == 'numpy':
        # NumPy backend uses simpler representation
        return {
            'name': base['name'],
            'shape': base['shape'],
            'dtype': base['dtype'],
            'core_parallel_info': base['core_parallel_info'],
        }

    return base
