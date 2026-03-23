"""NOC (Network-on-Chip) IR operations for inter-tile communication.

This module provides IR operations for tile-to-tile communication within a single chip.

Due to nnrt-l's programming model requiring manual address and synchronization
specification, only basic primitive operations are provided. Complex multi-step
operations (like AllReduce) should be implemented manually using these primitives.

Tile ID Operations:
    GetTileId       - Get current tile ID
    GetTileNum      - Get total number of tiles
    GetCoreId       - Get current core ID within tile
    GetCoreNum      - Get number of cores per tile

Barrier Operations:
    NocBarrier          - Global barrier across all tiles
    SetBarrierSemaphore - Configure barrier semaphore count
    (Inter-tile barriers are handled via synchronize(inter_sb=, inter_wb=))

Point-to-Point (Sync):
    NocWrite        - Write to remote tile
    NocRead         - Read from remote tile

Types:
    TileAddress     - Predefined tile addressing modes (broadcast, ring_next, etc.)
"""

from .node import (
    # Types
    TileAddress,

    # Base classes
    IdOp,
    BarrierOp,
    NocP2POp,

    # Tile/Core ID
    GetTileId,
    GetTileNum,
    GetCoreId,
    GetCoreNum,

    # Barrier
    NocBarrier,
    SetBarrierSemaphore,

    # Point-to-Point (Sync only)
    NocWrite,
    NocRead,
)

__all__ = [
    # Types
    'TileAddress',

    # Base classes
    'IdOp',
    'BarrierOp',
    'NocP2POp',

    # Tile/Core ID
    'GetTileId',
    'GetTileNum',
    'GetCoreId',
    'GetCoreNum',

    # Barrier
    'NocBarrier',
    'SetBarrierSemaphore',

    # Point-to-Point (Sync only)
    'NocWrite',
    'NocRead',
]
