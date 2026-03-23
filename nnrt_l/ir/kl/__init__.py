"""Kl-IR (Kernel Level IR) Module.

Kl-IR is an intermediate representation that bridges High IR and AGOPS Kernels.
It provides:
1. Global view with explicit core/tile dimensions
2. Pre-computed strides in Kernel format
3. Physical address resolution
4. 1:1 mapping to AGOPS Kernels

Usage:
    from nnrt_l.ir.kl import (
        # Types
        KlTensorType, CoreMapping, TileMapping, MemoryLocation,
        # Nodes
        KlOperation, KlRDMA, KlWDMA, KlBinaryOp, KlReduce,
    )

Note on SSA (MLIR-style):
    KL operations use the unified Value class from ir.value.
    Values do not store names - names are dynamically allocated during
    printing by AsmState. Operations can suggest names via get_asm_result_names().
"""

from .types import (
    MemoryLocation,
    CoreMapping,
    TileMapping,
    KlTensorType,
    create_tcm_tensor,
    create_l2_tensor,
)

from .node import (
    # Base
    KlOperation,
    # Enums
    TDMATransferMode,
    # Address Generator
    KlAddrGenerator,
    # DMA
    KlRDMA,
    KlWDMA,
    KlNocDMA,
    KlTDMA,
    # Compute
    KlBinaryOp,
    KlReduce,
    KlTernaryOp,
    KlFusedOp,
    # Tensor Unit (GEMM)
    KlGemmOp,
    # Synchronization
    KlScalarSet,
    KlScalarWait,
    KlScalarSetInterBarrier,
    KlScalarWaitInter,
    KlSetBarrierSemaphore,
)

# Import unified Value from ir module
from ..value import Value
from ..asm_state import AsmState

__all__ = [
    # Types
    'MemoryLocation',
    'CoreMapping',
    'TileMapping',
    'KlTensorType',
    'create_tcm_tensor',
    'create_l2_tensor',
    # SSA support (unified)
    'Value',
    'AsmState',
    # Base
    'KlOperation',
    # Enums
    'TDMATransferMode',
    # Address Generator
    'KlAddrGenerator',
    # DMA
    'KlRDMA',
    'KlWDMA',
    'KlNocDMA',
    'KlTDMA',
    # Compute
    'KlBinaryOp',
    'KlReduce',
    'KlTernaryOp',
    'KlFusedOp',
    # Tensor Unit (GEMM)
    'KlGemmOp',
    # Synchronization
    'KlScalarSet',
    'KlScalarWait',
    'KlScalarSetInterBarrier',
    'KlScalarWaitInter',
    'KlSetBarrierSemaphore',
]
