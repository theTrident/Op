"""NOC Communication Lowering Pass - MLIR-style dialect conversion.

This pass converts High IR NOC and Core communication operations to Kl-IR operations.

The transformation includes:
1. NocGather -> KlWDMA with NOC_L2 destination (inter_addr_id=5)
2. NocBroadcast -> KlWDMA with NOC_L2 destination (inter_addr_id=6)
3. NocAllToAll -> KlWDMA with NOC_L2 destination (inter_addr_id=6, no broadcast offset)
4. Copy -> KlTDMA(NORMAL) for L2-to-L2 intra-tile copy with optional remap strides
5. CoreMerge -> Multiple KlTDMA operations (gather to core 0)
6. CoreBroadcast -> Multiple KlTDMA operations (from source core to all)

MLIR Dialect Conversion:
This pass uses MLIR-style dialect conversion patterns:
- Uses ConversionPattern with OperandAdaptor for type-converted operands
- Uses ConversionPatternRewriter for value mapping
- Uses runOnOperation() instead of run_on_function()
- Uses applyConversionPatterns() instead of manual walk+replace

This pass should be run after VectorOpLoweringPass.
"""

from typing import Optional, List, Any
from ..ir.pass_manager import FunctionPass, RewritePatternSet, ValueMapping
from ..ir.passes.dialect_conversion import (
    TypeConverter,
    ConversionPattern,
    ConversionPatternRewriter,
    OperandAdaptor,
    applyConversionPatterns,
)
from ..ir.node import (
    Operation,
    # NOC operations
    NocGather, NocBroadcast, NocAllToAll,
    # Core operations
    CoreMerge, CoreBroadcast,
    # L2 intra-tile copy
    Copy,
)
from ..ir.kl import (
    KlWDMA, KlTDMA, KlOperation, TDMATransferMode,
    KlTensorType, MemoryLocation, CoreMapping,
    Value,
)


def _copy_barriers(src_op: Operation, dst_op: KlOperation) -> None:
    """Copy barrier attributes from High-IR op to KL op."""
    dst_op.sb = getattr(src_op, 'sb', [])
    dst_op.wb = getattr(src_op, 'wb', [])
    dst_op.head_id = getattr(src_op, 'head_id', None)
    dst_op.inter_sb = getattr(src_op, 'inter_sb', [])
    dst_op.inter_wb = getattr(src_op, 'inter_wb', [])


# NOC addressing mode constants (from AGOPS)
NOC_GATHER_ADDR_ID = 5
NOC_BROADCAST_ADDR_ID = 6

# Hardware constants
L2_SIZE = 256 * 1024  # 0x40000
L2_STRIDE_UNIT = L2_SIZE // 128  # 2048


def _get_kl_type(value, mapping: ValueMapping) -> KlTensorType:
    """Get KlTensorType from value, checking mapping first."""
    if isinstance(value.type, KlTensorType):
        return value.type
    mapped = mapping.lookup(value)
    return mapped.type if mapped else value.type


def _make_cross_core_remap_strides(per_core_data_size: int, num_cores: int) -> List[List[int]]:
    """Create AGOPS remap stride pattern for cross-core L2 layout.

    Pattern matches noc_gather/all-to-all/copy use-cases where each core owns a
    contiguous local chunk and chunks are separated by one L2 bank stride.
    """
    assert per_core_data_size % 128 == 0, \
        f"DMA remap data size must be multiple of 128 bytes, got {per_core_data_size}"
    per_core_data_128b_units = per_core_data_size // 128
    return [
        [per_core_data_128b_units, num_cores, 1, 1],
        [1, L2_STRIDE_UNIT, 0, 0],
    ]


# ============================================================================
# Section 1: ConversionPatterns
# ============================================================================

class NocGatherToKlWDMAPattern(ConversionPattern):
    """Convert NocGather to KlWDMA with NOC_L2 destination.

    NocGather sends local L2 data to the hub tile (base_id).
    Maps to KlWDMA with:
    - src: L2 tensor
    - dst: NOC_L2 tensor with inter_addr_id=5 (gather)

    For noc_gather, each core independently sends its data to the hub tile:
    - Each core sends: per_core_data_size bytes
    - Tile i's core writes to: base_addr + tile_id * per_core_data_size
    - dst_strides configures cross-core addressing at hub tile
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, NocGather):
            return False

        # Get source KlTensorType from adaptor (already converted)
        src_kl_value = adaptor.getOperand(0)
        src_kl = src_kl_value.type

        # Compute per-core data size for address offset calculation
        per_core_data_size = self._pass._compute_per_core_tensor_bytes(src_kl)

        # Configure strides
        assert per_core_data_size % 128 == 0, \
            f"noc_gather data size must be multiple of 128 bytes, got {per_core_data_size}"
        per_core_data_128b_units = per_core_data_size // 128

        # src_strides: L2 side (local), based on core distribution
        src_strides = [[per_core_data_128b_units, self._pass.num_cores, 1, 1],
                       [1, L2_STRIDE_UNIT, 0, 0]]

        # dst_strides: NOC_L2 side (remote hub tile), also has 4 cores
        # Each core's data goes to corresponding core's L2 at hub tile
        dst_strides = [[per_core_data_128b_units, self._pass.num_cores, 1, 1],
                       [1, L2_STRIDE_UNIT, 0, 0]]

        # Get result KlTensorType (addr already set by frontend builder)
        result_kl = _get_kl_type(op.res, self._pass._mapping)
        result_kl = result_kl.clone(
            loc=MemoryLocation.NOC_L2,  # NOC write to remote tile's L2
            inter_addr_id=NOC_GATHER_ADDR_ID,
            tile_offset_size=per_core_data_size,
        )

        kl_op = KlWDMA(dst_type=result_kl, name="noc_gather")

        # Set strides directly as op attributes
        kl_op.src_strides = src_strides
        kl_op.dst_strides = dst_strides
        kl_op.noc_op_kind = "noc_gather"  # Mark NOC operation type

        # Set SSA operands using remapped value
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class NocBroadcastToKlWDMAPattern(ConversionPattern):
    """Convert NocBroadcast to KlWDMA with NOC_L2 destination.

    NocBroadcast sends local L2 data to all tiles.
    Maps to KlWDMA with:
    - src: L2 tensor
    - dst: NOC_L2 tensor with inter_addr_id=6 (broadcast)

    Hardware mechanism (from AGOPS/operator_compiler/task/vector/rms_norm.py line 781):
    - When dst_addr has 0x200000 offset, hardware automatically broadcasts
      data from single core to all cores at destination tiles
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, NocBroadcast):
            return False

        # Hardware broadcast offset
        NOC_BROADCAST_ADDR_OFFSET = 0x200000

        # Get source KlTensorType from adaptor (already converted)
        src_kl_value = adaptor.getOperand(0)

        # Get result KlTensorType
        # addr needs +0x200000 offset for hardware auto-broadcast
        result_kl = _get_kl_type(op.res, self._pass._mapping)
        result_kl = result_kl.clone(
            loc=MemoryLocation.NOC_L2,  # NOC write to remote tiles' L2
            addr=op.l2_addr + NOC_BROADCAST_ADDR_OFFSET,
            inter_addr_id=NOC_BROADCAST_ADDR_ID,
        )

        kl_op = KlWDMA(dst_type=result_kl, name="noc_broadcast")

        # noc_broadcast: hardware handles distribution via address offset (0x200000)
        # No src_strides or dst_strides needed
        kl_op.noc_op_kind = "noc_broadcast"  # Mark NOC operation type

        # Set SSA operands using remapped value
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class NocAllToAllToKlWDMAPattern(ConversionPattern):
    """Convert NocAllToAll to KlWDMA with NOC_L2 destination.

    Each tile writes its local tensor to all remote tiles' L2, with destination
    address resolved as: dst_addr + lid * per_core_data_size (handled in backend
    via tile_offset_size). Unlike noc_broadcast, this path does NOT use the
    0x200000 hardware broadcast offset and must preserve multi-core shape/core_map.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, NocAllToAll):
            return False

        src_kl_value = adaptor.getOperand(0)
        src_kl = src_kl_value.type

        per_core_data_size = self._pass._compute_per_core_tensor_bytes(src_kl)
        num_cores = src_kl.core_map.core_num if src_kl.core_map is not None else self._pass.num_cores
        src_strides = _make_cross_core_remap_strides(per_core_data_size, num_cores)
        dst_strides = _make_cross_core_remap_strides(per_core_data_size, num_cores)

        dst_kl = src_kl.clone(
            loc=MemoryLocation.NOC_L2,
            addr=op.dst_addr,
            inter_addr_id=NOC_BROADCAST_ADDR_ID,  # inter_addr_id=6 for all-to-all routing
            tile_offset_size=per_core_data_size,
        )

        kl_op = KlWDMA(dst_type=dst_kl, name="noc_all_to_all")
        kl_op.src_strides = src_strides
        kl_op.dst_strides = dst_strides
        kl_op.noc_op_kind = "noc_all_to_all"
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class CopyToKlTDMAPattern(ConversionPattern):
    """Convert L2-to-L2 Copy to KlTDMA in NORMAL mode.

    Used by full-collect GEMM to fill the local tile's slot after noc_all_to_all.
    When source carries core_map, preserve cross-core remap semantics via
    src/dst_strides so codegen can emit correct TDMA remap.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, Copy):
            return False

        src_kl_value = adaptor.getOperand(0)
        src_kl = src_kl_value.type
        dst_kl = _get_kl_type(op.res, self._pass._mapping)

        src_strides = None
        dst_strides = None
        core_axis = 0
        if src_kl.core_map is not None:
            core_axis = src_kl.core_map.axis
            num_cores = src_kl.core_map.core_num
            per_core_data_size = self._pass._compute_per_core_tensor_bytes(src_kl)
            src_strides = _make_cross_core_remap_strides(per_core_data_size, num_cores)
            dst_strides = _make_cross_core_remap_strides(per_core_data_size, num_cores)

        kl_op = KlTDMA(
            src=src_kl,
            dst=dst_kl,
            src_core=0,
            dst_core=0,
            core_axis=core_axis,
            transfer_mode=TDMATransferMode.NORMAL,
            src_strides=src_strides,
            dst_strides=dst_strides,
            name="copy"
        )
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class CoreMergeToKlTDMAPattern(ConversionPattern):
    """Convert CoreMerge to KlTDMA with stride configuration.

    CoreMerge gathers data from cores 1,2,3 to core 0 using a single TDMA.
    Uses src_strides similar to WDMA's gather pattern.

    Hardware model:
    - Each core has 256KB L2 (L2_SIZE = 0x40000)
    - L2_SIZE / 128 = 2048 (stride unit for DMA)
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, CoreMerge):
            return False

        axis = op.axis

        # Get source KlTensorType from adaptor (already converted)
        src_kl_value = adaptor.getOperand(0)
        src_kl = src_kl_value.type

        # Compute data size per core
        src_shape = list(src_kl.shape) if src_kl.shape else [1]
        data_elements = 1
        for s in src_shape[1:]:  # Skip core dimension
            try:
                data_elements *= int(s)
            except (TypeError, ValueError):
                pass

        element_bytes = src_kl.element_bytes()
        data_size_bytes = data_elements * element_bytes
        assert data_size_bytes % 128 == 0, \
            f"core_merge data size must be multiple of 128 bytes, got {data_size_bytes}"
        data_size_128b_units = data_size_bytes // 128

        # Source type with gather strides
        src_strides = [[data_size_128b_units, self._pass.num_cores - 1, 1, 1],
                       [1, L2_STRIDE_UNIT, 0, 0]]
        src_kl = src_kl.clone(stride=src_strides)

        # Get result KlTensorType: merged data at core 0
        # Keep addr as op.l2_addr (the logical start of merged data)
        # The actual write offset (+data_size_bytes to skip core 0's data)
        # is handled in the backend during code generation
        result_kl = _get_kl_type(op.res, self._pass._mapping)
        result_kl = result_kl.clone(
            addr=op.l2_addr,
            core_map=CoreMapping(axis=0, core_num=1, core_ids=[0])
        )

        # Create KlTDMA with MERGE mode
        kl_op = KlTDMA(
            src=src_kl,
            dst=result_kl,
            src_core=1,  # Starting from core 1
            dst_core=0,  # Writing to core 0
            core_axis=axis,
            transfer_mode=TDMATransferMode.MERGE,
            src_strides=src_strides,
            name="core_merge"
        )

        # Set SSA operands using remapped value
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class CoreBroadcastToKlTDMAPattern(ConversionPattern):
    """Convert CoreBroadcast to KlTDMA with stride configuration.

    CoreBroadcast sends data from src_core (typically core 0) to all other cores
    using a single TDMA. Uses dst_strides similar to RDMA's distribution pattern.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'NocCommLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, CoreBroadcast):
            return False

        src_value = op.operands[0]
        src_core = op.src_core

        # Get source KlTensorType from adaptor (already converted)
        src_kl_value = adaptor.getOperand(0)
        src_kl = src_kl_value.type

        # Detect core axis from source tensor's core_parallel_info
        core_axis = 0
        if hasattr(src_value, 'type') and hasattr(src_value.type, '_core_parallel_info'):
            info = src_value.type._core_parallel_info
            if info:
                core_axis = info.get('axis', 0)

        # Compute strides for broadcasting
        src_shape = list(src_kl.shape) if src_kl.shape else [1]
        data_elements = 1
        for s in src_shape:
            try:
                data_elements *= int(s)
            except (TypeError, ValueError):
                pass

        element_bytes = src_kl.element_bytes()
        data_size_bytes = data_elements * element_bytes
        assert data_size_bytes % 128 == 0, \
            f"core_broadcast data size must be multiple of 128 bytes, got {data_size_bytes}"
        data_size_128b_units = data_size_bytes // 128

        # Source type with broadcast read strides (stride2=0 means reading same data repeatedly)
        src_strides = [[data_size_128b_units, self._pass.num_cores - 1, 1, 1],
                       [1, 0, 0, 0]]
        src_kl = src_kl.clone(stride=src_strides)

        # Get destination KlTensorType with broadcast write strides (write to multiple cores)
        # addr already set by frontend builder
        dst_strides = [[data_size_128b_units, self._pass.num_cores - 1, 1, 1],
                       [1, L2_STRIDE_UNIT, 0, 0]]
        dst_kl = _get_kl_type(op.res, self._pass._mapping)
        dst_kl = dst_kl.clone(stride=dst_strides)

        # Create KlTDMA with BROADCAST mode
        kl_op = KlTDMA(
            src=src_kl,
            dst=dst_kl,
            src_core=src_core,
            dst_core=1,  # Starting destination core
            core_axis=core_axis,
            transfer_mode=TDMATransferMode.BROADCAST,
            src_strides=src_strides,
            dst_strides=dst_strides,
            name="core_broadcast"
        )

        # Set SSA operands using remapped value
        kl_op.set_operands(src_kl_value)
        _copy_barriers(op, kl_op)

        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


# ============================================================================
# Section 2: Populate Function
# ============================================================================

def populateNocCommLoweringPatterns(
    patterns: RewritePatternSet,
    type_converter: TypeConverter,
    pass_instance: 'NocCommLoweringPass'
) -> None:
    """Populate patterns for NOC/Core communication lowering."""
    patterns.add(NocGatherToKlWDMAPattern(type_converter, pass_instance))
    patterns.add(NocBroadcastToKlWDMAPattern(type_converter, pass_instance))
    patterns.add(NocAllToAllToKlWDMAPattern(type_converter, pass_instance))
    patterns.add(CopyToKlTDMAPattern(type_converter, pass_instance))
    patterns.add(CoreMergeToKlTDMAPattern(type_converter, pass_instance))
    patterns.add(CoreBroadcastToKlTDMAPattern(type_converter, pass_instance))


# ============================================================================
# Section 3: Main Pass
# ============================================================================

class NocCommLoweringPass(FunctionPass):
    """Pass that converts High IR NOC/Core communication operations to Kl-IR.

    NOC operations (NocGather, NocBroadcast, NocAllToAll) are converted to KlWDMA with
    NOC_L2 destination and appropriate inter_addr_id.

    Copy/Core operations (Copy, CoreMerge, CoreBroadcast) are converted to
    KlTDMA operations for intra-tile inter-core data transfer.

    Uses MLIR-style dialect conversion patterns:
    - NocGatherToKlWDMAPattern
    - NocBroadcastToKlWDMAPattern
    - NocAllToAllToKlWDMAPattern
    - CopyToKlTDMAPattern
    - CoreMergeToKlTDMAPattern
    - CoreBroadcastToKlTDMAPattern

    Uses runOnOperation() instead of run_on_function().
    Uses applyConversionPatterns() instead of manual walk+replace.
    """

    def __init__(self, num_cores: int = 4):
        super().__init__("NocCommLoweringPass")
        self.num_cores = num_cores
        self._mapping: Optional[ValueMapping] = None
        self._type_converter: Optional[TypeConverter] = None

    def runOnOperation(self) -> None:
        """Execute pass using dialect conversion patterns."""
        func = self.getOperation()
        self._mapping = self.getValueMapping()

        # 1. Create TypeConverter
        self._type_converter = TypeConverter()
        self._type_converter.addConversion(self._convert_type)

        # 2. Apply ConversionPatterns
        patterns = RewritePatternSet()
        populateNocCommLoweringPatterns(patterns, self._type_converter, self)
        applyConversionPatterns(func, patterns, self._type_converter, self._mapping)

    # ========================================================================
    # Type Conversion
    # ========================================================================

    def _convert_type(self, type_) -> Optional[KlTensorType]:
        """Convert High IR type to KL type.

        Returns None if the type doesn't need conversion (pass through).
        """
        if isinstance(type_, KlTensorType):
            return type_
        return None

    # ========================================================================
    # Helper Methods
    # ========================================================================

    def _compute_per_core_tensor_bytes(self, kl_tensor: KlTensorType) -> int:
        """Compute bytes per core for a tensor with core dimension.

        For noc_gather, each core independently sends its portion of data.
        If the tensor has core_map, divide the core dimension by core_num.
        Example: shape=(1,2,3,8,5), core_map={axis=3, core_num=4} -> per_core=(1,2,3,2,5)
        """
        shape = list(kl_tensor.shape)

        # Divide core dimension by core_num
        if kl_tensor.core_map is not None:
            axis = kl_tensor.core_map.axis
            core_num = kl_tensor.core_map.core_num
            if axis < len(shape) and core_num > 0:
                shape[axis] = shape[axis] // core_num

        num_elements = 1
        for dim in shape:
            try:
                num_elements *= int(dim)
            except (TypeError, ValueError):
                pass

        return num_elements * kl_tensor.element_bytes()
