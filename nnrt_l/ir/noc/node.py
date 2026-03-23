"""NOC (Network-on-Chip) IR Node definitions for tile communication.

This module defines IR operations for inter-tile communication within a single chip.
These operations provide both synchronous and asynchronous communication primitives,
as well as collective communication patterns.

Key concepts:
- Tile: Processing unit, typically 52 tiles per chip
- L2: Local L2 cache for each tile
- NOC: Network-on-Chip for inter-tile data transfer
- Barrier: Synchronization mechanism (local and inter-tile)
"""

from ..node import Operation, IndexType
from ...types import dtype as ty


# ============================================================================
# Type Definitions
# ============================================================================


class NocHandleType:
    """Type for async NOC operation handles."""

    def __repr__(self):
        return "NocHandleType()"


class TileAddress:
    """Predefined tile addressing modes."""
    BROADCAST = "broadcast"    # Broadcast to all tiles (addr_id=6, 0x7f)
    RING_NEXT = "ring_next"    # Next tile in ring topology (addr_id=0)
    RING_PREV = "ring_prev"    # Previous tile in ring topology (addr_id=15)
    HUB = "hub"                # Hub tile, typically tile 0 (addr_id=5)


# ============================================================================
# Tile/Core ID Operations
# ============================================================================


class IdOp(Operation):
    """Base class for ID query operations.

    Subclasses should define `id_kind` class attribute.
    """
    id_kind: str = None  # "tile_id", "tile_num", "core_id", "core_num"

    def verify(self) -> None:
        """Override verify for ID operations.

        ID operations return Value with Var type to support symbolic
        comparisons via value.type (e.g., tid.type == 0).
        """
        # Use standard verification - now all ID ops return proper Value
        super().verify()


class GetTileId(IdOp):
    """Get current tile ID.

    Returns the logical tile ID (0 ~ tile_num-1) of the current executing tile.
    When called outside a Parallel region, returns 0.

    Returns:
        Value: An SSA Value with type=Var("lid"), supporting symbolic comparison
               via value.type (e.g., tid.type == 0).
    """
    id_kind = "tile_id"

    def __init__(self):
        super().__init__()
        # Type is Var, supporting symbolic comparison via value.type
        var_type = ty.Var("lid", dtype=IndexType())
        self._create_result(var_type)


class GetTileNum(IdOp):
    """Get total number of tiles.

    Returns the total number of tiles participating in parallel computation.
    Currently returns a constant 52 (default tile count).

    Returns:
        Value: An SSA Value with type=Var("tile_num"), supporting symbolic comparison
               via value.type.
    """
    id_kind = "tile_num"

    def __init__(self):
        super().__init__()
        # Type is Var, supporting symbolic comparison via value.type
        var_type = ty.Var("tile_num", dtype=IndexType())
        self._create_result(var_type)


class GetCoreId(IdOp):
    """Get current core ID within tile.

    Returns the core ID (0 ~ core_num-1) within the current tile.
    """
    id_kind = "core_id"

    def __init__(self):
        super().__init__()
        self._create_result(IndexType())


class GetCoreNum(IdOp):
    """Get number of cores per tile."""
    id_kind = "core_num"

    def __init__(self):
        super().__init__()
        self._create_result(IndexType())


# ============================================================================
# Barrier Operations
# ============================================================================


class BarrierOp(Operation):
    """Base class for barrier operations.

    Subclasses should define `barrier_kind` class attribute.
    """
    barrier_kind: str = None  # "global", "semaphore"

    def __init__(self, barrier_id):
        super().__init__()
        self.barrier_id = barrier_id


class NocBarrier(BarrierOp):
    """Global barrier across all tiles.

    All participating tiles must reach this barrier before any can proceed.
    Implemented using inter-tile barriers internally.

    Args:
        barrier_id: Barrier number to use (0-15).
        tile_mask: Optional mask specifying participating tiles (None=all tiles).
    """
    barrier_kind = "global"

    def __init__(self, barrier_id, tile_mask=None):
        super().__init__(barrier_id)
        self.tile_mask = tile_mask


class SetBarrierSemaphore(BarrierOp):
    """Set the semaphore count for an inter-tile barrier.

    Configures how many signals a barrier must receive before it triggers.
    This is essential for collective synchronization where multiple tiles
    need to signal before any can proceed.

    Args:
        barrier_id: Barrier number to configure (0-15).
        count: Number of signals required to trigger the barrier.
               Typically set to (tile_num - 1) for all-to-all sync.
    """
    barrier_kind = "semaphore"

    def __init__(self, barrier_id, count):
        super().__init__(barrier_id)
        self.count = count


# ============================================================================
# Point-to-Point Communication (Synchronous)
# ============================================================================


class NocP2POp(Operation):
    """Base class for NOC point-to-point operations.

    Subclasses should define `p2p_kind` class attribute.
    """
    p2p_kind: str = None  # "write" or "read"

    def __init__(self):
        super().__init__()


class NocWrite(NocP2POp):
    """Write local L2 data to remote tile via NOC (synchronous).

    Transfers data from local L2 to a remote tile's L2 or TCM.
    This is a blocking operation that completes when data is sent.

    Args:
        src: Source tensor in local L2.
        dst_addr: Destination address on remote tile.
        dst_tile: Target tile ID, or TileAddress constant ("broadcast", "ring_next", etc.)
        dst_loc: Destination memory type ("l2" or "tcm").
    """
    p2p_kind = "write"

    def __init__(self, src, dst_addr, dst_tile, dst_loc="l2"):
        super().__init__()
        self._add_operand(src)
        self.dst_addr = dst_addr
        self.dst_tile = dst_tile
        self.dst_loc = dst_loc


class NocRead(NocP2POp):
    """Read data from remote tile via NOC (synchronous).

    Transfers data from a remote tile's L2 or TCM to local L2.
    This is a blocking operation that completes when data is received.

    Args:
        l2_addr: Local L2 destination address.
        src_addr: Source address on remote tile.
        src_tile: Source tile ID, or TileAddress constant.
        src_loc: Source memory type ("l2" or "tcm").
        res_type: Result tensor type.
    """
    p2p_kind = "read"

    def __init__(self, l2_addr, src_addr, src_tile, src_loc, res_type):
        super().__init__()
        self.l2_addr = l2_addr
        self.src_addr = src_addr
        self.src_tile = src_tile
        self.src_loc = src_loc
        self._create_result(res_type)


# ============================================================================
# (Collective Communication operations removed - implement manually with
#  noc_gather/broadcast or noc_write/read primitives)
# ============================================================================

# ============================================================================
# (Address Mapping removed - advanced feature not needed for basic use)
# ============================================================================
