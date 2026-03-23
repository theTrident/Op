"""
NNRT-L: A DSL for generating NNRT IR from Python code.

This module provides a domain-specific language for defining neural network
runtime operations and compiling them to NNRT IR (MLIR-based).

Submodules:
    - codegen: Code generation backends (AGOPS, NumPy)
    - ir: IR node definitions and builder
    - ops: Operator definitions
    - types: Type system
    - view: View operations (parallel, split, etc.)
"""

from .function import function
from .types import *
from .view import *
from .ops import *

# Lazy import for codegen to avoid circular dependencies
def __getattr__(name):
    if name == "codegen":
        from . import codegen
        return codegen
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__version__ = "0.1.0"
__all__ = [
    "function",
    # Submodules
    "codegen",
    # Types
    "Var",
    "Tensor",
    "constexpr",
    "static_range",
    # View operations
    "parallel",
    "core_parallel",
    "split",
    "transpose",
    "reshape",
    "subview",
    "collapse",
    "reinterpret_cast",
    # Operators
    "load",
    "store",
    "add",
    "synchronize",
    "reduce",
    "pow_reduce",
    "noc_gather",
    "noc_broadcast",
    # NOC Collective
    "noc_all_to_all",
    # Memory Operations
    "copy",
    "muls_adds_rsqrt",
    "mul_mul_op",
    # Padding operations
    "pad",
    "depad",
    # Core-level communication
    "core_merge",
    "core_broadcast",
    # NOC Tile/Core ID
    "get_tile_id",
    "get_tile_num",
    "get_core_id",
    "get_core_num",
    "get_ring_neighbor",
    # NOC Barrier
    "noc_barrier",
    "set_barrier_semaphore",
    # NOC Point-to-Point (Sync)
    "noc_write",
    "noc_read",
    # Tensor Unit Operations
    "gemm",
    # NOC Point-to-Point (Async)
    "noc_write_async",
    "noc_read_async",
    "noc_wait",
    # NOC Ring
    "noc_ring_send_recv",
    "noc_ring_send_recv_async",
    # NOC Collective (Sync)
    "noc_allreduce",
    "noc_reduce_scatter",
    "noc_allgather",
    # NOC Collective (Async)
    "noc_allreduce_async",
    "noc_allgather_async",
    "noc_reduce_scatter_async",
    # NOC Address
    "set_addr_mapping",
]
