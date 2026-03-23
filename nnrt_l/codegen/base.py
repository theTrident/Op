"""Base classes for NNRT-L code generation.

Defines the abstract backend interface and the main CodeGenerator driver.

This module provides:
- CodeGenContext: Base context for tracking state during code generation
- CodeGenBackend: Abstract base class for backend implementations
- CodeGenerator: Driver that traverses IR and dispatches to backends

Common patterns extracted from agops_backend.py and numpy_backend.py:
- Parallel context handling
- Block argument to tensor mapping
- Core parallel info processing
- Tensor info extraction
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..ir.node import (
    Module, Func, Parallel, For, If, Load, Store, Add,
    Reduce, PowReduce, NocGather, NocBroadcast, Reshape, Subview, Transpose,
    MulsAddsRsqrt, MulMul, Synchronize, Yield, Pad, Depad,
    CoreMerge, CoreBroadcast, MakeTensorView, CoreSplit
)
from ..ir.noc import GetTileId, GetTileNum, GetCoreId, GetCoreNum, NocRead, NocWrite

# Import KL IR types for dispatching
from ..ir.kl import (
    KlRDMA, KlWDMA, KlTDMA, KlBinaryOp, KlReduce, KlTernaryOp, KlFusedOp,
    KlGemmOp,
    KlAddrGenerator, KlScalarSet, KlScalarWait, KlScalarSetInterBarrier,
    KlScalarWaitInter, KlSetBarrierSemaphore,
)

# Import common utilities
from ..common import CoreParallelInfo
from ..types import get_elem_bytes as _get_elem_bytes


class CodeGenContext:
    """Context for code generation, tracks state during traversal.

    This base class provides common state tracking used by all backends:
    - Parallel level tracking (tile/core)
    - Value mapping (SSA name -> backend representation)
    - Parallel context stack
    - Tensor metadata
    """

    def __init__(self):
        self.parallel_level = 0  # 0: tile, 1: core
        self.current_tile_id = None
        self.current_core_id = None
        self.value_map: Dict[str, Any] = {}  # SSA name -> backend representation
        self.tensor_info: Dict[str, Any] = {}  # Tensor metadata
        self.l2_allocations: Dict[int, Any] = {}  # L2 address -> allocation info
        # Parallel context stack
        self.parallel_stack: List[Dict[str, Any]] = []
        # Default configuration
        self.tile_num = 1
        self.core_num = 4

    def enter_parallel(self, level: str, num: int):
        """Enter a parallel region."""
        if level == "tile":
            self.parallel_level = 0
            self.tile_num = num
        elif level == "core":
            self.parallel_level = 1
            self.core_num = num

    def exit_parallel(self):
        """Exit a parallel region."""
        pass

    def map_value(self, ssa_name: str, value: Any):
        """Map an SSA value to its backend representation."""
        self.value_map[ssa_name] = value

    def get_value(self, ssa_name: str) -> Any:
        """Get backend representation for an SSA value."""
        return self.value_map.get(ssa_name)

    def push_parallel_context(self, level: str, num: int, axes: List[int],
                               block_args: List = None, operands: List = None):
        """Push a parallel context onto the stack.

        Args:
            level: "tile" or "core"
            num: Number of parallel units
            axes: Parallel axes
            block_args: Block arguments
            operands: Operands to the parallel
        """
        ctx = {
            'level': level,
            'num': num,
            'axes': axes,
            'block_args': block_args or [],
            'operands': operands or [],
        }
        self.parallel_stack.append(ctx)

    def pop_parallel_context(self) -> Optional[Dict[str, Any]]:
        """Pop the current parallel context."""
        if self.parallel_stack:
            return self.parallel_stack.pop()
        return None

    @property
    def current_parallel_context(self) -> Optional[Dict[str, Any]]:
        """Get the current parallel context (top of stack)."""
        return self.parallel_stack[-1] if self.parallel_stack else None

    def is_in_core_parallel(self) -> bool:
        """Check if currently inside a core-level parallel region."""
        for ctx in self.parallel_stack:
            if ctx.get('level') == 'core':
                return True
        return False

    def get_core_parallel_info(self) -> Optional[CoreParallelInfo]:
        """Get CoreParallelInfo from current parallel context."""
        for ctx in reversed(self.parallel_stack):
            if ctx.get('level') == 'core':
                return CoreParallelInfo(
                    core_axis=ctx.get('axes', [0])[0],
                    core_num=ctx.get('num', 4)
                )
        return None


class CodeGenBackend(ABC):
    """Abstract base class for code generation backends.
    
    Subclasses must implement visit methods for each IR node type.
    """
    
    def __init__(self):
        self.ctx = CodeGenContext()
        
    @abstractmethod
    def visit_module(self, node: Module) -> Any:
        """Visit a module node."""
        pass
    
    @abstractmethod
    def visit_func(self, node: Func) -> Any:
        """Visit a function node."""
        pass
    
    @abstractmethod
    def visit_parallel(self, node: Parallel) -> Any:
        """Visit a parallel node."""
        pass
    
    @abstractmethod
    def visit_load(self, node: Load) -> Any:
        """Visit a load node."""
        pass
    
    @abstractmethod
    def visit_store(self, node: Store) -> Any:
        """Visit a store node."""
        pass
    
    @abstractmethod
    def visit_add(self, node: Add) -> Any:
        """Visit an add node."""
        pass
    
    def visit_for(self, node: For) -> Any:
        """Visit a for node (optional, for tiling loops)."""
        pass
    
    def visit_reduce(self, node: Reduce) -> Any:
        """Visit a reduce node (optional)."""
        pass
    
    def visit_yield(self, node: Yield) -> Any:
        """Visit a yield node (optional)."""
        pass

    def visit_synchronize(self, node: Synchronize) -> Any:
        """Visit a synchronize node (optional)."""
        pass

    def visit_reshape(self, node: Reshape) -> Any:
        """Visit a reshape node (optional, for tensor reshaping)."""
        pass

    def visit_subview(self, node: Subview) -> Any:
        """Visit a subview node (optional, for tensor slicing in tilling)."""
        pass

    def visit_if(self, node: If) -> Any:
        """Visit an if node (optional, for conditional execution)."""
        pass

    def visit_noc_read(self, node: NocRead) -> Any:
        """Visit a NocRead node (optional, for NOC read operations)."""
        pass

    def visit_noc_write(self, node: NocWrite) -> Any:
        """Visit a NocWrite node (optional, for NOC write operations)."""
        pass

    def visit_transpose(self, node: Transpose) -> Any:
        """Visit a transpose node (optional, for tensor transposition)."""
        pass

    def visit_pow_reduce(self, node: PowReduce) -> Any:
        """Visit a pow_reduce node (optional, for power reduction)."""
        pass

    def visit_pad(self, node: Pad) -> Any:
        """Visit a pad node (optional, for tensor padding)."""
        pass

    def visit_depad(self, node: Depad) -> Any:
        """Visit a depad node (optional, for removing padding)."""
        pass

    def visit_core_merge(self, node: CoreMerge) -> Any:
        """Visit a core_merge node (optional, for merging data from all cores)."""
        pass

    def visit_core_broadcast(self, node: CoreBroadcast) -> Any:
        """Visit a core_broadcast node (optional, for broadcasting to all cores)."""
        pass

    def visit_noc_gather(self, node: NocGather) -> Any:
        """Visit a noc_gather node (optional, for NOC gather operations)."""
        pass

    def visit_noc_broadcast(self, node: NocBroadcast) -> Any:
        """Visit a noc_broadcast node (optional, for NOC broadcast operations)."""
        pass

    def visit_muls_adds_rsqrt(self, node: MulsAddsRsqrt) -> Any:
        """Visit a muls_adds_rsqrt node (optional, for RMS norm computation)."""
        pass

    def visit_mul_mul(self, node: MulMul) -> Any:
        """Visit a mul_mul node (optional, for element-wise triple multiplication)."""
        pass

    def visit_make_tensor_view(self, node: MakeTensorView) -> Any:
        """Visit a make_tensor_view node (optional, for creating tensor views)."""
        pass

    def visit_core_split(self, node: CoreSplit) -> Any:
        """Visit a core_split node (optional, for materializing core dimension)."""
        pass

    def visit_get_tile_id(self, node: GetTileId) -> Any:
        """Visit a get_tile_id node (optional, returns tile ID)."""
        pass

    def visit_get_core_id(self, node: GetCoreId) -> Any:
        """Visit a get_core_id node (optional, returns core ID)."""
        pass

    # ========================================================================
    # KL IR Visitors (for lowered operations)
    # ========================================================================

    def visit_KlAddrGenerator(self, node: KlAddrGenerator) -> Any:
        """Visit a KlAddrGenerator node (optional, for address generator)."""
        pass

    def visit_KlRDMANode(self, node: KlRDMA) -> Any:
        """Visit a KlRDMA node (optional, for read DMA)."""
        pass

    def visit_KlWDMANode(self, node: KlWDMA) -> Any:
        """Visit a KlWDMA node (optional, for write DMA)."""
        pass

    def visit_KlTDMANode(self, node: KlTDMA) -> Any:
        """Visit a KlTDMA node (optional, for tile DMA)."""
        pass

    def visit_KlBinaryOp(self, node: KlBinaryOp) -> Any:
        """Visit a KlBinaryOp node (optional, for binary operations)."""
        pass

    def visit_KlReduce(self, node: KlReduce) -> Any:
        """Visit a KlReduce node (optional, for reduction operations)."""
        pass

    def visit_KlTernaryOp(self, node: KlTernaryOp) -> Any:
        """Visit a KlTernaryOp node (optional, for ternary operations)."""
        pass

    def visit_KlFusedOp(self, node: KlFusedOp) -> Any:
        """Visit a KlFusedOp node (optional, for fused operations)."""
        pass

    def visit_KlGemmOp(self, node: KlGemmOp) -> Any:
        """Visit a KlGemmOp node (optional, for GEMM tensor-unit operations)."""
        pass

    def visit_KlScalarSet(self, node: KlScalarSet) -> Any:
        """Visit a KlScalarSet node (optional, for local barrier set)."""
        pass

    def visit_KlScalarWait(self, node: KlScalarWait) -> Any:
        """Visit a KlScalarWait node (optional, for local barrier wait)."""
        pass

    def visit_KlScalarSetInterBarrier(self, node: KlScalarSetInterBarrier) -> Any:
        """Visit a KlScalarSetInterBarrier node (optional, for inter-tile barrier set)."""
        pass

    def visit_KlScalarWaitInter(self, node: KlScalarWaitInter) -> Any:
        """Visit a KlScalarWaitInter node (optional, for inter-tile barrier wait)."""
        pass

    def visit_KlSetBarrierSemaphore(self, node: KlSetBarrierSemaphore) -> Any:
        """Visit a KlSetBarrierSemaphore node (optional, for barrier semaphore config)."""
        pass

    def get_elem_bytes(self, dtype) -> int:
        """Get element size in bytes from dtype.

        This is a common utility used by both backends.
        Delegates to types.get_elem_bytes for unified implementation.

        Args:
            dtype: Data type (string or enum)

        Returns:
            Size in bytes
        """
        return _get_elem_bytes(dtype)

    def dispatch(self, node) -> Any:
        """Dispatch to appropriate visit method based on node type."""
        if isinstance(node, Module):
            return self.visit_module(node)
        elif isinstance(node, Func):
            return self.visit_func(node)
        elif isinstance(node, Parallel):
            return self.visit_parallel(node)
        elif isinstance(node, Load):
            return self.visit_load(node)
        elif isinstance(node, Store):
            return self.visit_store(node)
        elif isinstance(node, Add):
            return self.visit_add(node)
        elif isinstance(node, For):
            return self.visit_for(node)
        elif isinstance(node, Reduce):
            return self.visit_reduce(node)
        elif isinstance(node, Yield):
            return self.visit_yield(node)
        elif isinstance(node, Synchronize):
            return self.visit_synchronize(node)
        elif isinstance(node, Reshape):
            return self.visit_reshape(node)
        elif isinstance(node, Subview):
            return self.visit_subview(node)
        elif isinstance(node, If):
            return self.visit_if(node)
        elif isinstance(node, NocRead):
            return self.visit_noc_read(node)
        elif isinstance(node, NocWrite):
            return self.visit_noc_write(node)
        elif isinstance(node, Transpose):
            return self.visit_transpose(node)
        elif isinstance(node, PowReduce):
            return self.visit_pow_reduce(node)
        elif isinstance(node, Pad):
            return self.visit_pad(node)
        elif isinstance(node, Depad):
            return self.visit_depad(node)
        elif isinstance(node, CoreMerge):
            return self.visit_core_merge(node)
        elif isinstance(node, CoreBroadcast):
            return self.visit_core_broadcast(node)
        elif isinstance(node, NocGather):
            return self.visit_noc_gather(node)
        elif isinstance(node, NocBroadcast):
            return self.visit_noc_broadcast(node)
        elif isinstance(node, MulsAddsRsqrt):
            return self.visit_muls_adds_rsqrt(node)
        elif isinstance(node, MulMul):
            return self.visit_mul_mul(node)
        elif isinstance(node, MakeTensorView):
            return self.visit_make_tensor_view(node)
        elif isinstance(node, CoreSplit):
            return self.visit_core_split(node)
        elif isinstance(node, GetTileId):
            return self.visit_get_tile_id(node)
        elif isinstance(node, GetTileNum):
            # GetTileNum is a pure symbolic operation, bypass in codegen
            return None
        elif isinstance(node, GetCoreId):
            return self.visit_get_core_id(node)
        elif isinstance(node, GetCoreNum):
            # GetCoreNum is a pure symbolic operation, bypass in codegen
            return None
        # KL IR operations (lowered from High IR)
        elif isinstance(node, KlAddrGenerator):
            return self.visit_KlAddrGenerator(node)
        elif isinstance(node, KlRDMA):
            return self.visit_KlRDMANode(node)
        elif isinstance(node, KlWDMA):
            return self.visit_KlWDMANode(node)
        elif isinstance(node, KlTDMA):
            return self.visit_KlTDMANode(node)
        elif isinstance(node, KlBinaryOp):
            return self.visit_KlBinaryOp(node)
        elif isinstance(node, KlReduce):
            return self.visit_KlReduce(node)
        elif isinstance(node, KlTernaryOp):
            return self.visit_KlTernaryOp(node)
        elif isinstance(node, KlFusedOp):
            return self.visit_KlFusedOp(node)
        elif isinstance(node, KlGemmOp):
            return self.visit_KlGemmOp(node)
        # KL IR synchronization operations
        elif isinstance(node, KlScalarSet):
            return self.visit_KlScalarSet(node)
        elif isinstance(node, KlScalarWait):
            return self.visit_KlScalarWait(node)
        elif isinstance(node, KlScalarSetInterBarrier):
            return self.visit_KlScalarSetInterBarrier(node)
        elif isinstance(node, KlScalarWaitInter):
            return self.visit_KlScalarWaitInter(node)
        elif isinstance(node, KlSetBarrierSemaphore):
            return self.visit_KlSetBarrierSemaphore(node)
        else:
            raise NotImplementedError(f"Unsupported node type: {type(node)}")


class CodeGenerator:
    """Main code generator driver.
    
    Traverses the IR and dispatches to the backend for code generation.
    """
    
    def __init__(self, backend: CodeGenBackend):
        self.backend = backend
        
    def generate(self, module: Module) -> Any:
        """Generate code from an IR module.
        
        Args:
            module: The IR module to generate code from.
            
        Returns:
            Backend-specific result (e.g., compiled job for AGOPS,
            NumPy code string for NumPy backend).
        """
        return self.backend.dispatch(module)
