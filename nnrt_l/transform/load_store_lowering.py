"""Load/Store Lowering Pass - Convert Load/Store to KlRDMA/KlWDMA

This pass converts High IR Load/Store operations to Kl-IR KlRDMA/KlWDMA operations.

The transformation:
- Load (TCM -> L2) -> KlRDMA
- Store (L2 -> TCM) -> KlWDMA

This pass also creates KlAddrGenerator operations based on AddrGeneratorAnalysis.
It uses getAnalysis(AddrGeneratorAnalysis) to get analysis results and creates
the necessary KlAddrGenerator operations before converting Load/Store.

MLIR Dialect Conversion:
This pass uses MLIR-style dialect conversion patterns to ensure proper SSA form:
- Uses ConversionPattern with OperandAdaptor for type-converted operands
- Uses ConversionPatternRewriter for value mapping
- KlAddrGenerator creates OpResult via _create_result() (no orphan Values)
- All Values are either BlockArguments or OpResults

Prerequisites:
- TensorTypeLoweringPass must run before this pass

Usage:
    from AGOPS.nnrt_l.ir.pass_manager import PassManager
    from AGOPS.nnrt_l.transform import (
        CoreDimMaterializePass,
        TensorTypeLoweringPass,
        LoadStoreLoweringPass,
    )

    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.add_pass(LoadStoreLoweringPass())
    pm.run(module)
"""

from typing import Dict, List, Optional
from ..ir.pass_manager import FunctionPass, RewritePatternSet, ValueMapping
from ..ir.passes.dialect_conversion import (
    TypeConverter,
    ConversionPattern,
    ConversionPatternRewriter,
    OperandAdaptor,
    applyConversionPatterns,
)
from ..ir.node import Func, Load, Store, Operation
from ..ir.value import Value
from ..ir.kl import (
    KlAddrGenerator, KlRDMA, KlWDMA, KlTensorType, MemoryLocation,
)
from ..types import AddrGeneratorType
from .addr_generator_analysis import AddrGeneratorAnalysis, AddrGeneratorInfo


# ============================================================================
# Section 1: ConversionPatterns
# ============================================================================

class LoadToKlRDMAPattern(ConversionPattern):
    """Convert Load operation to KlRDMA using MLIR-style dialect conversion.

    This pattern:
    1. Gets type-converted operands via OperandAdaptor
    2. Creates KlRDMA with proper SSA form (OpResult via _create_result)
    3. Uses replaceOpWithNewOp to establish value mappings
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'LoadStoreLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, Load):
            return False

        addr_gen = self._pass._get_addr_gen_for_op(op)
        l2_addr = getattr(op, 'l2_addr', 0) or 0

        # Get remapped operand via adaptor (already type-converted)
        src_kl_value = adaptor.getOperand(0)

        # dst_type is used to create result (L2, contiguous storage)
        # src_type is derived from operand.type after set_operands()
        dst_kl_type = op.res.type.clone(loc=MemoryLocation.L2, addr=l2_addr, stride=None)

        # Create KlRDMA with new constructor (dst_type only)
        # Type info: src_type from operand, dst_type from result
        kl_rdma = KlRDMA(dst_type=dst_kl_type, addr_gen=addr_gen)
        kl_rdma.set_operands(src_kl_value)
        kl_rdma.sb = getattr(op, 'sb', [])
        kl_rdma.wb = getattr(op, 'wb', [])
        kl_rdma.head_id = getattr(op, 'head_id', None)
        kl_rdma.inter_sb = getattr(op, 'inter_sb', [])
        kl_rdma.inter_wb = getattr(op, 'inter_wb', [])

        rewriter.replaceOpWithNewOp(op, kl_rdma)
        return True


class StoreToKlWDMAPattern(ConversionPattern):
    """Convert Store operation to KlWDMA using MLIR-style dialect conversion.

    This pattern:
    1. Gets type-converted operands via OperandAdaptor
    2. Creates KlWDMA with proper SSA form (OpResult via _create_result)
    3. Uses replaceOpWithNewOp to establish value mappings
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'LoadStoreLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, Store):
            return False

        addr_gen = self._pass._get_addr_gen_for_op(op)
        has_addr_gen = addr_gen is not None

        # Get remapped operands via adaptor
        src_kl_value = adaptor.getOperand(0)  # L2 (compute result)
        dst_kl_value = adaptor.getOperand(1)  # TCM destination

        # dst_type is used to create result (TCM)
        # src_type is derived from operand.type after set_operands()
        dst_type = dst_kl_value.type
        dst_kl_type = dst_type.clone(
            loc=MemoryLocation.TCM,
            addr=0 if has_addr_gen else (dst_type.addr + dst_type.offset)
        )

        # Create KlWDMA with new constructor (dst_type only)
        # Type info: src_type from operand, dst_type from result
        kl_wdma = KlWDMA(dst_type=dst_kl_type, addr_gen=addr_gen)
        kl_wdma.set_operands(src_kl_value)
        kl_wdma.sb = getattr(op, 'sb', [])
        kl_wdma.wb = getattr(op, 'wb', [])
        kl_wdma.head_id = getattr(op, 'head_id', None)
        kl_wdma.inter_sb = getattr(op, 'inter_sb', [])
        kl_wdma.inter_wb = getattr(op, 'inter_wb', [])

        rewriter.replaceOpWithNewOp(op, kl_wdma)
        return True


def populateLoadStoreLoweringPatterns(
    patterns: RewritePatternSet,
    type_converter: TypeConverter,
    pass_instance: 'LoadStoreLoweringPass'
) -> None:
    """Populate patterns for Load/Store lowering."""
    patterns.add(LoadToKlRDMAPattern(type_converter, pass_instance))
    patterns.add(StoreToKlWDMAPattern(type_converter, pass_instance))


# ============================================================================
# Section 2: Main Pass
# ============================================================================

class LoadStoreLoweringPass(FunctionPass):
    """Load/Store Lowering Pass using MLIR-style Dialect Conversion.

    Pass workflow:
    1. getAnalysis(AddrGeneratorAnalysis) to obtain analysis results
    2. Create all KlAddrGenerator operations (using _create_result, no orphan Values)
    3. Convert function arguments to BlockArguments with type mapping
    4. Apply ConversionPatterns to convert Load/Store to KlRDMA/KlWDMA

    Key MLIR concepts used:
    - TypeConverter: Defines High IR type -> KL type conversion
    - ConversionPatternRewriter: Maintains value mappings during conversion
    - ConversionPattern: Patterns that use OperandAdaptor for converted operands
    - No orphan Values: All Values are BlockArguments or OpResults
    """

    def __init__(self):
        super().__init__("LoadStoreLoweringPass")
        self._analysis: Optional[AddrGeneratorAnalysis] = None
        self._addr_gen_values: Dict[int, Value] = {}  # dma_id -> OpResult Value
        self._mapping: Optional[ValueMapping] = None
        self._type_converter: Optional[TypeConverter] = None

    # ------------------------------------------------------------------------
    # Pass Entry Point
    # ------------------------------------------------------------------------

    def runOnOperation(self) -> None:
        func = self.getOperation()
        self._analysis = self.getAnalysis(AddrGeneratorAnalysis)
        self._mapping = self.getValueMapping()

        # 1. Create TypeConverter
        self._type_converter = TypeConverter()
        self._type_converter.addConversion(self._convert_tensor_type)

        # 2. Create all KlAddrGenerator operations (proper SSA form)
        self._create_all_addr_generators()

        # 3. Convert function arguments (establish initial value mappings)
        self._convert_func_arguments(func)

        # 4. Apply ConversionPatterns
        patterns = RewritePatternSet()
        populateLoadStoreLoweringPatterns(patterns, self._type_converter, self)
        applyConversionPatterns(func, patterns, self._type_converter, self._mapping)

        self.markAnalysesPreserved(AddrGeneratorAnalysis)

    # ------------------------------------------------------------------------
    # Type Conversion
    # ------------------------------------------------------------------------

    def _convert_tensor_type(self, type_) -> Optional[KlTensorType]:
        """Convert High IR type to KL type.

        Returns None if the type doesn't need conversion (pass through).
        """
        if isinstance(type_, KlTensorType):
            # Already a KL type
            return type_
        # For other types, return None to indicate no conversion needed
        # The original type will be preserved
        return None

    # ------------------------------------------------------------------------
    # Function Argument Conversion
    # ------------------------------------------------------------------------

    def _convert_func_arguments(self, func: Func) -> None:
        """Convert function arguments and establish value mappings.

        For each function argument (OpResult owned by Func), we prefer
        reusing existing BlockArguments if they already exist in the entry block.
        This keeps IR stable and avoids introducing synthetic block arguments
        solely for mapping purposes.

        This ensures that subsequent pattern matching can find the
        converted (KL-typed) values via adaptor.getOperand().
        """
        entry_block = func.get_body()

        for i, high_ir_arg in enumerate(func.arg_values):
            # Convert type (if needed)
            kl_type = self._type_converter.convertType(high_ir_arg.type)

            # In strict SSA, Value type should be immutable. TensorTypeLoweringPass
            # must have converted function args before this pass.
            if kl_type is not high_ir_arg.type:
                raise TypeError(
                    "LoadStoreLoweringPass expects function args to be pre-converted "
                    "by TensorTypeLoweringPass; mutating Value.type is not allowed."
                )

            # Reuse existing entry block arguments only when present.
            if entry_block.get_num_arguments() > i:
                existing_arg = entry_block.get_argument(i)
                # Map High-IR arg to existing BlockArgument
                self._mapping.map(high_ir_arg, existing_arg)

    # ------------------------------------------------------------------------
    # AddrGenerator Creation
    # ------------------------------------------------------------------------

    def _create_all_addr_generators(self) -> None:
        """Create all KlAddrGenerator operations and insert into block.

        Uses proper SSA form: KlAddrGenerator uses _create_result() internally
        to create its result Value as an OpResult. No orphan Values!
        """
        func = self.getOperation()
        block = func.regions[0].blocks[0]

        addr_gen_ops = []
        for info in self._analysis.get_all_info():
            kl_addr_gen = self._create_addr_generator(info)
            addr_gen_ops.append(kl_addr_gen)
            # Store the OpResult (created by _create_result in KlAddrGenerator)
            self._addr_gen_values[info.dma_id] = kl_addr_gen.res

        # Insert all addr generators at the beginning of the block
        for i, addr_gen in enumerate(addr_gen_ops):
            block.stmts.insert(i, addr_gen)
            addr_gen.parent_block = block

    def _create_addr_generator(self, info: AddrGeneratorInfo) -> KlAddrGenerator:
        """Create a single KlAddrGenerator operation.

        Returns the KlAddrGenerator operation. Its result Value (kl_addr_gen.res)
        is an OpResult created by _create_result() - proper SSA form!
        """
        # KlAddrGenerator uses _create_result() internally - proper SSA form
        kl_addr_gen = KlAddrGenerator(
            dma_id=info.dma_id,
            engine_type=info.engine_type,
            base_addr=info.base_addr,
            length=info.length,
            stride=info.stride,
            tile_size=info.tile_size,
            elem_bytes=info.elem_bytes,
        )
        return kl_addr_gen

    def _get_addr_gen_for_op(self, op: Operation) -> Optional[Value]:
        """Query if operation needs AddrGenerator."""
        info = self._analysis.get_info_for_op(op)
        return self._addr_gen_values.get(info.dma_id) if info else None
