"""Kl-IR (Kernel Level IR) Type System.

This module defines the type system for Kl-IR, which represents tensors
with explicit core dimensions and Kernel-ready strides.

Unlike High IR's local view (single core perspective), Kl-IR uses global view
with explicit core/tile dimensions prepended to tensor shapes.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Union, Any


def _unwrap_constexpr(value):
    """Unwrap constexpr to get the underlying value.

    Recursively handles nested structures (tuple, list).
    """
    # Check for constexpr (has .value attribute with int inside)
    if hasattr(value, 'value') and not hasattr(value, 'label'):
        # It's constexpr, unwrap it
        return _unwrap_constexpr(value.value)

    # Handle tuple
    if isinstance(value, tuple):
        return tuple(_unwrap_constexpr(v) for v in value)

    # Handle list
    if isinstance(value, list):
        return [_unwrap_constexpr(v) for v in value]

    return value


class MemoryLocation(Enum):
    """Memory location for tensors."""
    TCM = "tcm"           # Tile-local memory
    L2 = "l2"             # L2 buffer
    NOC_L2 = "noc_l2"     # NOC destination L2
    NOC_TCM = "noc_tcm"   # NOC destination TCM


@dataclass
class CoreMapping:
    """Explicit core distribution information.

    In High IR, core distribution is implicit via _core_parallel_info.
    In Kl-IR, it's explicit as part of the tensor type.

    Attributes:
        axis: Which axis represents core dimension (typically 0 after lowering)
        core_num: Number of cores (typically 4)
        core_ids: List of participating core IDs
        split_logical_axis: Logical source axis (without explicit core dim)
        split_explicit_axis: Explicit source axis (with explicit core dim)
    """
    axis: int
    core_num: int
    split_logical_axis: Optional[int] = None
    split_explicit_axis: Optional[int] = None
    core_ids: List[int] = field(default_factory=lambda: [0, 1, 2, 3])

    def __post_init__(self):
        if not self.core_ids:
            self.core_ids = list(range(self.core_num))


@dataclass
class TileMapping:
    """Explicit tile distribution information.

    Attributes:
        axis: Which axis represents tile dimension
        tile_num: Number of tiles (typically 52)
        tile_ids: List of participating tile IDs
    """
    axis: int
    tile_num: int
    tile_ids: Optional[List[int]] = None

    def __post_init__(self):
        if self.tile_ids is None:
            self.tile_ids = list(range(self.tile_num))


@dataclass
class KlTensorType:
    """Tensor type in Kl-IR with global view.

    Unlike High IR's Tensor type which uses local view (single core's perspective),
    KlTensorType includes:
    - Explicit core/tile dimensions in shape
    - Pre-computed strides in Kernel format
    - Physical addresses

    This enables direct mapping to SHTensor for Kernel construction.

    Attributes:
        shape: Full shape including core/tile dimensions.
               Example: Local [256, 256] -> Kl [4, 256, 256] with 4 cores
        dtype: SHType enum value (e.g., SHType.fp16)
        loc: Memory location (TCM/L2/NOC_L2/NOC_TCM)
        addr: Physical address or AddrGenerator for dynamic addressing
        stride: Pre-computed strides in Kernel format:
                 [[len0, len1, 1, 1], [str0, str1, 0, 0]]
                 where len0 = bytes_per_core / DMA_UNITS,
                       len1 = core_num,
                       str1 = L2_SIZE_PER_CORE / DMA_UNITS
        core_map: Explicit core mapping info
        tile_map: Explicit tile mapping info
        inter_addr_id: NOC addressing mode (5=gather, 6=broadcast, etc.)
        tile_offset_size: Per-tile data size in bytes for noc_gather address calculation.
                          When set, address = addr + tile_id * tile_offset_size
        name: Optional tensor name for debugging
    """
    shape: Tuple[int, ...]
    dtype: int  # SHType enum value
    loc: MemoryLocation
    addr: Union[int, Any] = 0  # int or AddrGenerator
    offset: Optional[Any] = None  # Element-level offset, may contain loop variables (e.g., "32768*%iv0")
    stride: Optional[List[List[int]]] = None  # DMA format strides
    element_stride: Optional[List[Any]] = None  # High-IR original element strides (row-major)
    core_map: Optional[CoreMapping] = None
    tile_map: Optional[TileMapping] = None
    inter_addr_id: Optional[int] = None  # NOC addressing: 5=gather, 6=broadcast
    tile_offset_size: Optional[int] = None  # Per-tile offset for noc_gather
    name: Optional[str] = None

    # DMA constants
    DMA_UNITS: int = 128  # DMA transfer unit in bytes
    L2_SIZE_PER_CORE: int = 256 * 1024  # 256KB per core

    def __post_init__(self):
        """Normalize fields by unwrapping constexpr values."""
        # Unwrap constexpr in shape
        if self.shape is not None:
            object.__setattr__(self, 'shape', _unwrap_constexpr(self.shape))
        # Unwrap constexpr in addr
        if self.addr is not None:
            object.__setattr__(self, 'addr', _unwrap_constexpr(self.addr))
        # Unwrap constexpr in offset
        if self.offset is not None:
            object.__setattr__(self, 'offset', _unwrap_constexpr(self.offset))
        # Unwrap constexpr in stride
        if self.stride is not None:
            object.__setattr__(self, 'stride', _unwrap_constexpr(self.stride))
        # Unwrap constexpr in element_stride
        if self.element_stride is not None:
            object.__setattr__(self, 'element_stride', _unwrap_constexpr(self.element_stride))
        # Unwrap constexpr in tile_offset_size
        if self.tile_offset_size is not None:
            object.__setattr__(self, 'tile_offset_size', _unwrap_constexpr(self.tile_offset_size))

    def element_bytes(self) -> int:
        """Get element size in bytes based on dtype."""
        from ...types import get_elem_bytes
        return get_elem_bytes(self.dtype)

    def total_elements(self) -> int:
        """Get total number of elements."""
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    def total_bytes(self) -> int:
        """Get total size in bytes."""
        return self.total_elements() * self.element_bytes()

    def clone(self, **kwargs) -> 'KlTensorType':
        """Create a copy with optional field overrides."""
        return KlTensorType(
            shape=kwargs.get('shape', self.shape),
            dtype=kwargs.get('dtype', self.dtype),
            loc=kwargs.get('loc', self.loc),
            addr=kwargs.get('addr', self.addr),
            offset=kwargs.get('offset', self.offset),
            stride=kwargs.get('stride', self.stride),
            element_stride=kwargs.get('element_stride', self.element_stride),
            core_map=kwargs.get('core_map', self.core_map),
            tile_map=kwargs.get('tile_map', self.tile_map),
            inter_addr_id=kwargs.get('inter_addr_id', self.inter_addr_id),
            tile_offset_size=kwargs.get('tile_offset_size', self.tile_offset_size),
            name=kwargs.get('name', self.name),
        )

    def __repr__(self) -> str:
        shape_str = 'x'.join(str(d) for d in self.shape)
        loc_str = self.loc.value
        name_str = f" '{self.name}'" if self.name else ""
        # Handle both int and non-int addresses (e.g., constexpr from IR)
        if isinstance(self.addr, int):
            addr_str = f"0x{self.addr:x}"
        else:
            addr_str = str(self.addr)
        inter_str = f", inter_addr_id={self.inter_addr_id}" if self.inter_addr_id is not None else ""
        tile_offset_str = f", tile_offset={self.tile_offset_size}" if self.tile_offset_size is not None else ""
        return f"KlTensor<{shape_str}>{name_str} @ {loc_str}:{addr_str}{inter_str}{tile_offset_str}"


# Convenience factory functions

def create_tcm_tensor(shape: Tuple[int, ...], dtype: int, addr: int = 0,
                      core_map: Optional[CoreMapping] = None,
                      name: Optional[str] = None) -> KlTensorType:
    """Create a TCM tensor type."""
    return KlTensorType(
        shape=shape,
        dtype=dtype,
        loc=MemoryLocation.TCM,
        addr=addr,
        core_map=core_map,
        name=name,
    )


def create_l2_tensor(shape: Tuple[int, ...], dtype: int, addr: int = 0,
                     stride: Optional[List[List[int]]] = None,
                     core_map: Optional[CoreMapping] = None,
                     name: Optional[str] = None) -> KlTensorType:
    """Create an L2 tensor type."""
    return KlTensorType(
        shape=shape,
        dtype=dtype,
        loc=MemoryLocation.L2,
        addr=addr,
        stride=stride,
        core_map=core_map,
        name=name,
    )


# ============================================================================
# Note: SSA Value for KL-IR now uses unified ir.value.Value
# ============================================================================
# KlSSANameAllocator and KlValue have been removed.
# Use ir.node._ssa_allocator and ir.value.Value instead.
# The Value class has been extended with:
#   - source_name: Optional string storing High-IR name for printer
# KL operations use Value with type=KlTensorType for SSA form.
#
# KL-IR is self-contained: it does not reference High-IR values.
# The forward mapping high_ir_value.kl_value (High→KL) is kept on the
# High-IR side for avoiding duplicate conversions.
