"""Kl-IR (Kernel Level IR) Node Definitions.

This module defines the IR nodes for Kl-IR, which is designed to:
1. Have 1:1 mapping to AGOPS Kernels
2. Use global view with explicit core dimensions
3. Have pre-computed strides and addresses

Kl-IR nodes are the output of the transform from High IR and serve as
direct input to KlBackend for SHJob generation.

Note: Control flow (For, If) is shared with High IR (SCF reuse).

Architecture: KlOperation inherits from Operation for unified IR handling.

Semantic Requirements:
- All tensor-producing operations require dst (output type) at construction
- All operations must have operands set before use (codegen/printing)
- Types must be KlTensorType with clone() method
"""

from abc import abstractmethod
from enum import Enum
from typing import List, Dict, Any, Optional

from ..node import Operation
from ..value import Value
from .types import KlTensorType, MemoryLocation
from ...types.addr_generator import AddrGeneratorType


class TDMATransferMode(Enum):
    """Transfer mode for KlTDMA operations."""
    NORMAL = "normal"        # Normal point-to-point transfer
    MERGE = "merge"          # Gather data from multiple cores to one core
    BROADCAST = "broadcast"  # Broadcast data from one core to all cores


class KlOperation(Operation):
    """Base class for all Kl-IR operations.

    Inherits from Operation to share common functionality:
    - parent_block tracking
    - sb/wb barrier attributes (local)
    - inter_sb/inter_wb (inter-tile barriers)
    - operands and res for SSA form
    - _create_result for SSA value creation
    - walk methods

    Kl-IR operations are:
    1. Global view: shapes include all core/tile dimensions
    2. Kernel-ready: fields directly map to Kernel.construct() parameters
    3. Address-resolved: physical addresses, not symbolic
    4. SSA form: operations have operands (inputs) and res (output)

    Each KlOperation maps directly to one AGOPS Kernel.
    """

    def __init__(self, name: str = ""):
        super().__init__()
        self.name = name

    @abstractmethod
    def get_kernel_name(self) -> str:
        """Return the Kernel class name (e.g., 'KlRDMA', 'AddKernel')."""
        pass

    @abstractmethod
    def get_input_tensors(self) -> List[KlTensorType]:
        """Return input tensors for Kernel.construct()."""
        pass

    @abstractmethod
    def get_output_tensors(self) -> List[KlTensorType]:
        """Return output tensors for Kernel.construct()."""
        pass

    def get_attrs(self) -> Dict[str, Any]:
        """Return additional attributes for Kernel.construct()."""
        return {}

    def verify(self) -> None:
        """Verify Kl-IR operation invariants.

        Base implementation calls parent's verify().
        Subclasses can override to add specific verification logic.
        """
        super().verify()

    def set_barriers(self, sb: List[int] = None, wb: List[int] = None,
                     inter_sb: List[int] = None, inter_wb: List[int] = None):
        """Set barrier configuration."""
        if sb is not None:
            self.sb = sb
        if wb is not None:
            self.wb = wb
        if inter_sb is not None:
            self.inter_sb = inter_sb
        if inter_wb is not None:
            self.inter_wb = inter_wb
        return self


# ============================================================================
# Address Generator
# ============================================================================

class KlAddrGenerator(KlOperation):
    """Dynamic address generator operation.

    Placed at the beginning of a function to provide address calculation
    for Load/Store operations inside For loops.
    Produces an output Value (OpResult) for use by subsequent KlRDMA/KlWDMA.

    Hardware automatically manages internal state, incrementing address
    on each DMA call.

    SSA Form:
        - Creates an OpResult via _create_result() with AddrGeneratorType
        - No orphan Value creation - follows MLIR SSA invariants

    Attributes:
        dma_id: Unique identifier
        engine_type: Engine type, 'rdma' or 'wdma'
        base_addr: Base address (can be int or symbolic expression)
        length: Number of iterations (can be int or symbolic expression)
        stride: Address increment per iteration (can be int or symbolic expression)
        tile_size: Number of elements per operation (can be int or symbolic expression)
        elem_bytes: Bytes per element
    """

    def __init__(self, dma_id: int = 0, engine_type: str = "rdma",
                 base_addr: Any = 0, length: Any = 1, stride: Any = 0,
                 tile_size: Any = 1, elem_bytes: int = 2,
                 name: str = None):
        super().__init__(name or f"addr_gen_{dma_id}")
        self.dma_id = dma_id
        self.engine_type = engine_type
        self.base_addr = base_addr
        self.length = length
        self.stride = stride
        self.tile_size = tile_size
        self.elem_bytes = elem_bytes

        # MLIR-style: Create OpResult via _create_result() (no orphan Values)
        res_type = AddrGeneratorType(
            dma_id=self.dma_id,
            engine_type=self.engine_type
        )
        self._create_result(res_type)

    def get_kernel_name(self) -> str:
        return "AddrGenerator"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {
            'dma_id': self.dma_id,
            'engine_type': self.engine_type,
            'base_addr': self.base_addr,
            'length': self.length,
            'stride': self.stride,
            'tile_size': self.tile_size,
            'elem_bytes': self.elem_bytes,
        }

    def get_asm_result_names(self, set_name_fn) -> None:
        """Suggest SSA name for the address generator result.

        Provides meaningful names like 'addr_gen_rdma_0' instead of numeric names.
        """
        if self.res is not None:
            set_name_fn(self.res, f"addr_gen_{self.engine_type}_{self.dma_id}")

    def __repr__(self) -> str:
        return (f"KlAddrGenerator(id={self.dma_id}, {self.engine_type}, "
                f"base={self.base_addr}, len={self.length}, stride={self.stride})")


# ============================================================================
# DMA Operations (Memory Transfer)
# ============================================================================

class KlRDMA(KlOperation):
    """Read DMA: TCM -> L2.

    Maps directly to KlRDMA kernel.

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type (TCM tensor)
    - dst_type: from res.type (L2 tensor)

    SSA form:
        operands[0] = src Value (TCM tensor)
        res = dst Value (L2 tensor)

    Attributes:
        addr_gen: Optional address generator for dynamic addressing in For loops
        src_strides: TCM side stride pattern (set by DMAStrideComputePass)
        dst_strides: L2 side stride pattern (set by DMAStrideComputePass)
    """

    def __init__(self, dst_type: KlTensorType,
                 addr_gen: Optional[Any] = None, name: str = "rdma"):
        super().__init__(name)
        assert dst_type is not None, "dst_type is required for KlRDMA"

        self.addr_gen = addr_gen
        self.src_strides = None  # TCM side, set by DMAStrideComputePass
        self.dst_strides = None  # L2 side, set by DMAStrideComputePass
        self.noc_op_kind = None  # None for normal RDMA, or "noc_read" etc.

        self._create_result(dst_type.clone(stride=None))

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand (TCM tensor)."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result (L2 tensor)."""
        return self.res.type if self.res else None

    @property
    def src_value(self) -> Value:
        """SSA input value (TCM tensor)."""
        return self.operands[0] if self.operands else None

    @property
    def dst_value(self) -> Value:
        """SSA output value (L2 tensor)."""
        return self.res

    def get_kernel_name(self) -> str:
        return "KlRDMA"

    def get_input_tensors(self) -> List[KlTensorType]:
        return [self.operands[0].type] if self.operands else []

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type] if self.res else []

    def get_attrs(self) -> Dict[str, Any]:
        attrs = {}
        if self.src_strides is not None:
            attrs['src_strides'] = self.src_strides
        if self.dst_strides is not None:
            attrs['dst_strides'] = self.dst_strides
        if self.addr_gen is not None:
            attrs['addr_gen'] = self.addr_gen
        if self.noc_op_kind is not None:
            attrs['noc_op_kind'] = self.noc_op_kind
        return attrs

    def __repr__(self) -> str:
        addr_gen_str = f", addr_gen={self.addr_gen.name}" if self.addr_gen else ""
        src_str = str(self.operands[0]) if self.operands else "none"
        return f"KlRDMA({src_str} -> {self.res}{addr_gen_str})"


class KlWDMA(KlOperation):
    """Write DMA: L2 -> TCM.

    Maps directly to KlWDMA kernel.

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type (L2 tensor)
    - dst_type: from res.type (TCM tensor)

    SSA form:
        operands[0] = src Value (L2 tensor)
        res = dst Value (TCM tensor)

    Attributes:
        addr_gen: Optional address generator for dynamic addressing in For loops
        src_strides: L2 side stride pattern (set by DMAStrideComputePass)
        dst_strides: TCM side stride pattern (set by DMAStrideComputePass)
    """

    def __init__(self, dst_type: KlTensorType,
                 addr_gen: Optional[Any] = None, name: str = "wdma"):
        super().__init__(name)
        assert dst_type is not None, "dst_type is required for KlWDMA"

        self.addr_gen = addr_gen
        self.src_strides = None  # L2 side, set by DMAStrideComputePass
        self.dst_strides = None  # TCM side, set by DMAStrideComputePass
        self.noc_op_kind = None  # None for normal WDMA, or "noc_gather"/"noc_broadcast"

        self._create_result(dst_type.clone())

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand (L2 tensor)."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result (TCM tensor)."""
        return self.res.type if self.res else None

    @property
    def src_value(self) -> Value:
        """SSA input value (L2 tensor)."""
        return self.operands[0] if self.operands else None

    @property
    def dst_value(self) -> Value:
        """SSA output value (TCM tensor)."""
        return self.res

    def get_kernel_name(self) -> str:
        return "KlWDMA"

    def get_input_tensors(self) -> List[KlTensorType]:
        return [self.operands[0].type] if self.operands else []

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type] if self.res else []

    def get_attrs(self) -> Dict[str, Any]:
        attrs = {}
        if self.src_strides is not None:
            attrs['src_strides'] = self.src_strides
        if self.dst_strides is not None:
            attrs['dst_strides'] = self.dst_strides
        if self.addr_gen is not None:
            attrs['addr_gen'] = self.addr_gen
        if self.noc_op_kind is not None:
            attrs['noc_op_kind'] = self.noc_op_kind
        return attrs

    def __repr__(self) -> str:
        addr_gen_str = f", addr_gen={self.addr_gen.name}" if self.addr_gen else ""
        src_str = str(self.operands[0]) if self.operands else "none"
        return f"KlWDMA({src_str} -> {self.res}{addr_gen_str})"


class KlNocDMA(KlOperation):
    """NOC DMA for inter-tile communication.

    NOC operations (Gather, Broadcast) are implemented via DMA with
    NOC_L2/NOC_TCM memory locations.

    Maps to KlRDMA or KlWDMA kernel with NOC memory locations.

    SSA form:
        operands[0] = src Value
        res = dst Value

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type
    - dst_type: from res.type

    Attributes:
        src: Source tensor (deprecated, use src_type property)
        dst: Destination tensor (deprecated, use dst_type property)
        noc_type: Type of NOC operation ('gather', 'broadcast', 'scatter')
        base_tile_id: Base tile ID for gather/broadcast
    """

    def __init__(self, src: KlTensorType, dst: KlTensorType,
                 noc_type: str = "gather", base_tile_id: int = 0, name: str = None):
        super().__init__(name or f"noc_{noc_type}")
        assert dst is not None, "dst is required for KlNocDMA"
        self.src = src
        self.dst = dst
        self.noc_type = noc_type
        self.base_tile_id = base_tile_id

        self._create_result(dst.clone())

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def src_value(self) -> Value:
        """SSA input value."""
        return self.operands[0]

    def get_kernel_name(self) -> str:
        src_loc = self.operands[0].type.loc
        if src_loc in (MemoryLocation.TCM, MemoryLocation.L2):
            return "KlRDMA"
        else:
            return "KlWDMA"

    def get_input_tensors(self) -> List[KlTensorType]:
        return [self.operands[0].type]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def get_attrs(self) -> Dict[str, Any]:
        return {
            'noc_type': self.noc_type,
            'base_tile_id': self.base_tile_id,
        }

    def __repr__(self) -> str:
        return f"KlNocDMA[{self.noc_type}]({self.operands[0]} -> {self.res})"


class KlTDMA(KlOperation):
    """Tile DMA for inter-core communication within a tile.

    Maps directly to KlTDMA kernel for L2 to L2 transfer between cores.

    This is used for:
    - CoreMerge: Gather data from multiple cores to one core
    - CoreBroadcast: Broadcast data from one core to all cores

    SSA form:
        operands[0] = src Value (L2 tensor from source core)
        res = dst Value (L2 tensor at destination core)

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type (L2 tensor)
    - dst_type: from res.type (L2 tensor)

    Attributes:
        src: Source tensor type in L2 (deprecated, use src_type property)
        dst: Destination tensor type in L2 (deprecated, use dst_type property)
        src_core: Source core ID
        dst_core: Destination core ID
        core_axis: Axis that represents core dimension
        transfer_mode: Transfer mode (NORMAL, MERGE, BROADCAST)
        src_strides: Source stride configuration [[lens], [strides]] for gather
        dst_strides: Destination stride configuration [[lens], [strides]] for broadcast
    """

    def __init__(self, src: KlTensorType, dst: KlTensorType,
                 src_core: int = 0, dst_core: int = 0, core_axis: int = 0,
                 transfer_mode: TDMATransferMode = TDMATransferMode.NORMAL,
                 src_strides: Optional[List[List[int]]] = None,
                 dst_strides: Optional[List[List[int]]] = None, name: str = "tdma"):
        super().__init__(name)
        assert dst is not None, "dst is required for KlTDMA"
        self.src = src
        self.dst = dst
        self.src_core = src_core
        self.dst_core = dst_core
        self.core_axis = core_axis
        self.transfer_mode = transfer_mode
        self.src_strides = src_strides
        self.dst_strides = dst_strides

        self._create_result(dst.clone())

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand (L2 tensor)."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result (L2 tensor)."""
        return self.res.type if self.res else None

    @property
    def src_value(self) -> Value:
        """SSA input value."""
        return self.operands[0]

    def get_kernel_name(self) -> str:
        return "KlTDMA"

    def get_input_tensors(self) -> List[KlTensorType]:
        return [self.operands[0].type]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def get_attrs(self) -> Dict[str, Any]:
        attrs = {
            'src_core': self.src_core,
            'dst_core': self.dst_core,
            'core_axis': self.core_axis,
        }
        if self.src_strides is not None:
            attrs['src_strides'] = self.src_strides
        if self.dst_strides is not None:
            attrs['dst_strides'] = self.dst_strides
        return attrs

    def __repr__(self) -> str:
        return f"KlTDMA(core{self.src_core}->{self.dst_core}, {self.operands[0]} -> {self.res})"


# ============================================================================
# Compute Operations
# ============================================================================

class KlBinaryOp(KlOperation):
    """Binary element-wise operation.

    Maps to AddKernel, SubKernel, MulKernel, DivKernel, etc.

    SSA form:
        operands[0] = lhs Value
        operands[1] = rhs Value
        res = dst Value

    Type information is derived from SSA operand/result:
    - lhs_type: from operands[0].type
    - rhs_type: from operands[1].type
    - dst_type: from res.type

    Attributes:
        op_kind: Operation type ('add', 'sub', 'mul', 'div')
        dst: Output KlTensorType (deprecated, use dst_type property)
    """

    def __init__(self, op_kind: str, dst: KlTensorType, name: str = None):
        super().__init__(name or op_kind)
        assert dst is not None, "dst is required for KlBinaryOp"
        self.op_kind = op_kind
        self.dst = dst

        self._create_result(dst.clone())

    @property
    def lhs_type(self) -> Optional[KlTensorType]:
        """Get left operand type from operand."""
        return self.operands[0].type if len(self.operands) > 0 else None

    @property
    def rhs_type(self) -> Optional[KlTensorType]:
        """Get right operand type from operand."""
        return self.operands[1].type if len(self.operands) > 1 else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def lhs(self) -> Value:
        """SSA left operand."""
        return self.operands[0]

    @property
    def rhs(self) -> Value:
        """SSA right operand."""
        return self.operands[1]

    @property
    def lhs_value(self) -> Value:
        """Alias for lhs (backward compat)."""
        return self.lhs

    @property
    def rhs_value(self) -> Value:
        """Alias for rhs (backward compat)."""
        return self.rhs

    def get_kernel_name(self) -> str:
        kernel_map = {
            "add": "AddKernel",
            "sub": "SubKernel",
            "mul": "MulKernel",
            "div": "DivKernel",
        }
        return kernel_map.get(self.op_kind, "AddKernel")

    def get_input_tensors(self) -> List[KlTensorType]:
        return [op.type for op in self.operands]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def __repr__(self) -> str:
        return f"Kl{self.op_kind.capitalize()}({self.operands[0]}, {self.operands[1]} -> {self.res})"


class KlReduce(KlOperation):
    """Reduction operation.

    Maps to ReduceSumKernel, RMSPowReduceKernel, etc.

    SSA form:
        operands[0] = src Value
        res = dst Value (reduced shape)

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type
    - dst_type: from res.type

    Attributes:
        reduce_kind: Reduction type ('sum', 'pow', 'max', 'min')
        dst: Output KlTensorType (deprecated, use dst_type property)
        axis: Axes to reduce
        keep_axis: Whether to keep reduced dimensions
    """

    def __init__(self, reduce_kind: str, dst: KlTensorType,
                 axis: List[int] = None, keep_axis: bool = False, name: str = None):
        super().__init__(name or f"reduce_{reduce_kind}")
        assert dst is not None, "dst is required for KlReduce"
        self.reduce_kind = reduce_kind
        self.dst = dst
        self.axis = axis if axis is not None else []
        self.keep_axis = keep_axis

        self._create_result(dst.clone())

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def src(self) -> Value:
        """SSA input value."""
        return self.operands[0]

    @property
    def src_value(self) -> Value:
        """Alias for src (backward compat)."""
        return self.src

    def get_kernel_name(self) -> str:
        kernel_map = {
            "sum": "ReduceSumKernel",
            "pow": "RMSPowReduceKernel",
            "max": "ReduceMaxKernel",
            "min": "ReduceMinKernel",
        }
        return kernel_map.get(self.reduce_kind, "ReduceSumKernel")

    def get_input_tensors(self) -> List[KlTensorType]:
        return [self.operands[0].type]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def get_attrs(self) -> Dict[str, Any]:
        return {
            'axis': self.axis,
            'keep_axis': self.keep_axis,
        }

    def __repr__(self) -> str:
        return f"KlReduce[{self.reduce_kind}]({self.operands[0]} -> {self.res}, axis={self.axis})"


class KlTernaryOp(KlOperation):
    """Ternary element-wise operation.

    Maps to RMSMulMul, etc.

    SSA form:
        operands[0] = a Value
        operands[1] = b Value
        operands[2] = c Value
        res = dst Value

    Type information is derived from SSA operand/result:
    - a_type: from operands[0].type
    - b_type: from operands[1].type
    - c_type: from operands[2].type
    - dst_type: from res.type

    Attributes:
        op_kind: Operation type ('mulmul')
        dst: Output KlTensorType (deprecated, use dst_type property)
    """

    def __init__(self, op_kind: str, dst: KlTensorType, name: str = None):
        super().__init__(name or op_kind)
        assert dst is not None, "dst is required for KlTernaryOp"
        self.op_kind = op_kind
        self.dst = dst

        self._create_result(dst.clone())

    @property
    def a_type(self) -> Optional[KlTensorType]:
        """Get first operand type from operand."""
        return self.operands[0].type if len(self.operands) > 0 else None

    @property
    def b_type(self) -> Optional[KlTensorType]:
        """Get second operand type from operand."""
        return self.operands[1].type if len(self.operands) > 1 else None

    @property
    def c_type(self) -> Optional[KlTensorType]:
        """Get third operand type from operand."""
        return self.operands[2].type if len(self.operands) > 2 else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def a(self) -> Value:
        """SSA first operand."""
        return self.operands[0]

    @property
    def b(self) -> Value:
        """SSA second operand."""
        return self.operands[1]

    @property
    def c(self) -> Value:
        """SSA third operand."""
        return self.operands[2]

    @property
    def a_value(self) -> Value:
        """Alias for a (backward compat)."""
        return self.a

    @property
    def b_value(self) -> Value:
        """Alias for b (backward compat)."""
        return self.b

    @property
    def c_value(self) -> Value:
        """Alias for c (backward compat)."""
        return self.c

    def get_kernel_name(self) -> str:
        return "RMSMulMul"

    def get_input_tensors(self) -> List[KlTensorType]:
        assert len(self.operands) >= 3, "operands not set for KlTernaryOp"
        return [op.type for op in self.operands]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def __repr__(self) -> str:
        return f"KlTernary[{self.op_kind}]({self.operands[0]}, {self.operands[1]}, {self.operands[2]} -> {self.res})"


class KlFusedOp(KlOperation):
    """Fused operation with special semantics.

    Maps to RMSMulsAddsRsqrtKernel, etc.

    SSA form:
        operands[0] = src Value
        res = dst Value

    Type information is derived from SSA operand/result:
    - src_type: from operands[0].type
    - dst_type: from res.type

    Attributes:
        op_kind: Fused operation type ('muls_adds_rsqrt')
        dst: Output KlTensorType (deprecated, use dst_type property)
        scalar_inputs: List of scalar inputs (eps, mean, etc.)
    """

    def __init__(self, op_kind: str, dst: KlTensorType,
                 scalar_inputs: List[Any] = None, name: str = None):
        super().__init__(name or op_kind)
        assert dst is not None, "dst is required for KlFusedOp"
        self.op_kind = op_kind
        self.dst = dst
        self.scalar_inputs = scalar_inputs if scalar_inputs is not None else []

        self._create_result(dst.clone())

    @property
    def src_type(self) -> Optional[KlTensorType]:
        """Get source type from operand."""
        return self.operands[0].type if self.operands else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def src(self) -> Value:
        """SSA input value."""
        return self.operands[0]

    @property
    def src_value(self) -> Value:
        """Alias for src (backward compat)."""
        return self.src

    def get_kernel_name(self) -> str:
        kernel_map = {
            "muls_adds_rsqrt": "RMSMulsAddsRsqrtKernel",
        }
        return kernel_map.get(self.op_kind, "RMSMulsAddsRsqrtKernel")

    def get_input_tensors(self) -> List[KlTensorType]:
        assert len(self.operands) > 0, "operands not set for KlFusedOp"
        return [self.operands[0].type]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type]

    def get_attrs(self) -> Dict[str, Any]:
        return {
            'scalar_inputs': self.scalar_inputs,
        }

    def __repr__(self) -> str:
        return f"KlFused[{self.op_kind}]({self.operands[0]} -> {self.res})"


# ============================================================================
# Synchronization Operations
# ============================================================================

class KlScalarSet(KlOperation):
    """Local scalar set barrier - SCALAR_SET instruction.

    Sets local barriers within a tile to signal completion.
    Used for intra-tile synchronization between kernels.

    Attributes:
        barriers: List of barrier IDs to set (0-15)
    """

    def __init__(self, barriers: List[int] = None, name: str = "scalar_set"):
        super().__init__(name)
        self.barriers = barriers if barriers is not None else []

    def get_kernel_name(self) -> str:
        return "ScalarSet"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {'barriers': self.barriers}

    def __repr__(self) -> str:
        return f"KlScalarSet({self.barriers})"


class KlScalarWait(KlOperation):
    """Local scalar wait barrier - SCALAR_WAIT instruction.

    Waits for local barriers within a tile before proceeding.
    Used for intra-tile synchronization between kernels.

    Attributes:
        barriers: List of barrier IDs to wait on (0-15)
    """

    def __init__(self, barriers: List[int] = None, name: str = "scalar_wait"):
        super().__init__(name)
        self.barriers = barriers if barriers is not None else []

    def get_kernel_name(self) -> str:
        return "ScalarWait"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {'barriers': self.barriers}

    def __repr__(self) -> str:
        return f"KlScalarWait({self.barriers})"


class KlScalarSetInterBarrier(KlOperation):
    """Inter-tile scalar set barrier - SCALAR_SET_INTER_BARRIER instruction.

    Signals inter-tile barriers to other tiles.
    Used for cross-tile synchronization in NOC operations.

    Attributes:
        barriers: List of inter-tile barrier IDs to set (0-15)
    """

    def __init__(self, barriers: List[int] = None, name: str = "scalar_set_inter"):
        super().__init__(name)
        self.barriers = barriers if barriers is not None else []

    def get_kernel_name(self) -> str:
        return "ScalarSetInterBarrier"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {'barriers': self.barriers}

    def __repr__(self) -> str:
        return f"KlScalarSetInterBarrier({self.barriers})"


class KlScalarWaitInter(KlOperation):
    """Inter-tile scalar wait barrier - SCALAR_WAIT with is_inter=true.

    Waits for inter-tile barriers from other tiles before proceeding.
    Used for cross-tile synchronization in NOC operations.

    Attributes:
        barriers: List of inter-tile barrier IDs to wait on (0-15)
    """

    def __init__(self, barriers: List[int] = None, name: str = "scalar_wait_inter"):
        super().__init__(name)
        self.barriers = barriers if barriers is not None else []

    def get_kernel_name(self) -> str:
        return "ScalarWaitInter"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {'barriers': self.barriers}

    def __repr__(self) -> str:
        return f"KlScalarWaitInter({self.barriers})"


class KlSetBarrierSemaphore(KlOperation):
    """Set barrier semaphore count for inter-tile synchronization.

    Configures how many signals a barrier must receive before it triggers.
    Must be called before using the barrier for collective synchronization.
    Typically set to (tile_num - 1) for all-to-all sync.

    Attributes:
        barrier_id: Barrier number to configure (0-15)
        count: Number of signals required to trigger the barrier
    """

    def __init__(self, barrier_id: int = 0, count: int = 0, name: str = "set_barrier_semaphore"):
        super().__init__(name)
        self.barrier_id = barrier_id
        self.count = count

    def get_kernel_name(self) -> str:
        return "SetBarrierSemaphore"

    def get_input_tensors(self) -> List[KlTensorType]:
        return []

    def get_output_tensors(self) -> List[KlTensorType]:
        return []

    def get_attrs(self) -> Dict[str, Any]:
        return {
            'barrier_id': self.barrier_id,
            'count': self.count,
        }

    def __repr__(self) -> str:
        return f"KlSetBarrierSemaphore(barrier={self.barrier_id}, count={self.count})"


# ============================================================================
# Tensor Unit Operations (GEMM)
# ============================================================================

class KlGemmOp(KlOperation):
    """GEMM operation for Tensor Unit.

    Maps to GemmKernel for matrix multiplication hardware execution.

    SSA form:
        operands[0] = a Value (input activation in L2)
        operands[1] = b Value (weight)
        res = output Value (result in L2)

    Type information is derived from SSA operand/result:
    - a_type: from operands[0].type (L2 tensor)
    - b_type: from operands[1].type (weight tensor)
    - dst_type: from res.type (L2 tensor)

    Attributes:
        dst: Output KlTensorType (deprecated, use dst_type property)
        l2_addr_out: Output L2 address
        l2_addr_a: Input A L2 address (optional)
        l2_addr_b: Weight B L2 address (optional)
        trans_a, trans_b: Transpose flags
        accumulate: Accumulation mode for K-tiling
    """

    def __init__(self, dst: KlTensorType,
                 l2_addr_out: int = 0,
                 l2_addr_a: Optional[int] = None,
                 l2_addr_b: Optional[int] = None,
                 trans_a: bool = False,
                 trans_b: bool = False,
                 accumulate: bool = False,
                 name: str = "gemm"):
        super().__init__(name)
        assert dst is not None, "dst is required for KlGemmOp"

        self.dst = dst
        self.l2_addr_out = l2_addr_out
        self.l2_addr_a = l2_addr_a
        self.l2_addr_b = l2_addr_b
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.accumulate = accumulate

        self._create_result(dst.clone())

    @property
    def a_type(self) -> Optional[KlTensorType]:
        """Get input A type from operand."""
        return self.operands[0].type if len(self.operands) > 0 else None

    @property
    def b_type(self) -> Optional[KlTensorType]:
        """Get weight B type from operand."""
        return self.operands[1].type if len(self.operands) > 1 else None

    @property
    def dst_type(self) -> Optional[KlTensorType]:
        """Get destination type from result."""
        return self.res.type if self.res else None

    @property
    def a(self) -> Value:
        """SSA input A operand."""
        return self.operands[0] if len(self.operands) > 0 else None

    @property
    def b(self) -> Value:
        """SSA weight B operand."""
        return self.operands[1] if len(self.operands) > 1 else None

    def get_kernel_name(self) -> str:
        return "GemmKernel"

    def get_input_tensors(self) -> List[KlTensorType]:
        return [op.type for op in self.operands]

    def get_output_tensors(self) -> List[KlTensorType]:
        return [self.res.type] if self.res else []

    def get_attrs(self) -> Dict[str, Any]:
        attrs = {}
        if self.l2_addr_out is not None:
            attrs['l2_addr_out'] = self.l2_addr_out
        if self.l2_addr_a is not None:
            attrs['l2_addr_a'] = self.l2_addr_a
        if self.l2_addr_b is not None:
            attrs['l2_addr_b'] = self.l2_addr_b
        if self.trans_a:
            attrs['trans_a'] = self.trans_a
        if self.trans_b:
            attrs['trans_b'] = self.trans_b
        if self.accumulate:
            attrs['accumulate'] = self.accumulate
        return attrs

    def __repr__(self) -> str:
        a_str = str(self.operands[0]) if len(self.operands) > 0 else "none"
        b_str = str(self.operands[1]) if len(self.operands) > 1 else "none"
        acc_str = ", acc" if self.accumulate else ""
        return f"KlGemm({a_str}, {b_str} -> {self.res}{acc_str})"
