"""GEMM Op Lowering Pass - MLIR-style dialect conversion.

This pass converts High IR GEMM operation to Kl-IR GemmOp.

The transformation includes:
- GemmOp -> KlGemmOp

MLIR Dialect Conversion:
This pass uses MLIR-style dialect conversion patterns:
- Uses ConversionPattern with OperandAdaptor for type-converted operands
- Uses ConversionPatternRewriter for value mapping
- Uses runOnOperation() instead of run_on_function()
- Uses applyConversionPatterns() instead of manual walk+replace

This pass should be run after VectorOpLoweringPass.
"""

from typing import Optional
from ..ir.pass_manager import FunctionPass, RewritePatternSet, ValueMapping
from ..ir.passes.dialect_conversion import (
    TypeConverter,
    ConversionPattern,
    ConversionPatternRewriter,
    OperandAdaptor,
    applyConversionPatterns,
)
from ..ir.node import Operation, GemmOp
from ..ir.kl import KlGemmOp, KlTensorType


# ============================================================================
# Section 1: ConversionPatterns
# ============================================================================

class GemmOpToKlPattern(ConversionPattern):
    """Convert GemmOp to KlGemmOp.

    Uses MLIR-style dialect conversion:
    1. Gets type-converted operands via OperandAdaptor
    2. Creates KlGemmOp with proper SSA form
    3. Uses replaceOpWithNewOp to establish value mappings
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'GemmOpLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, GemmOp):
            return False

        # Get remapped operands via adaptor (already type-converted)
        a_kl_value = adaptor.getOperand(0)
        b_kl_value = adaptor.getOperand(1)

        # Get KlTensorType for result
        dst_kl = self._pass._get_kl_tensor_type(op.res)

        # Extract L2 addresses
        l2_addr_out = op.l2_addr_out
        l2_addr_a = op.l2_addr_a
        l2_addr_b = op.l2_addr_b

        # Handle constexpr values
        if hasattr(l2_addr_out, 'value'):
            l2_addr_out = l2_addr_out.value
        if hasattr(l2_addr_a, 'value'):
            l2_addr_a = l2_addr_a.value
        if hasattr(l2_addr_b, 'value'):
            l2_addr_b = l2_addr_b.value

        # Create KlGemmOp
        kl_op = KlGemmOp(
            dst=dst_kl,
            l2_addr_out=l2_addr_out,
            l2_addr_a=l2_addr_a,
            l2_addr_b=l2_addr_b,
            trans_a=op.trans_a,
            trans_b=op.trans_b,
            accumulate=op.accumulate,
        )

        # Set SSA operands
        kl_op.set_operands(a_kl_value, b_kl_value)

        # Copy barriers (including inter-tile barriers)
        kl_op.sb = getattr(op, 'sb', [])
        kl_op.wb = getattr(op, 'wb', [])
        kl_op.head_id = getattr(op, 'head_id', None)
        kl_op.inter_sb = getattr(op, 'inter_sb', [])
        kl_op.inter_wb = getattr(op, 'inter_wb', [])

        # Replace op and establish result mapping
        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


# ============================================================================
# Section 2: Populate Function
# ============================================================================

def populateGemmOpLoweringPatterns(
    patterns: RewritePatternSet,
    type_converter: TypeConverter,
    pass_instance: 'GemmOpLoweringPass'
) -> None:
    """Populate patterns for GEMM op lowering."""
    patterns.add(GemmOpToKlPattern(type_converter, pass_instance))


# ============================================================================
# Section 3: Main Pass
# ============================================================================

class GemmOpLoweringPass(FunctionPass):
    """Pass that converts High IR GEMM operation to Kl-IR KlGemmOp.

    Uses MLIR-style dialect conversion patterns:
    - GemmOpToKlPattern for GemmOp -> KlGemmOp

    Uses runOnOperation() instead of run_on_function().
    Uses applyConversionPatterns() instead of manual walk+replace.
    """

    def __init__(self):
        super().__init__("GemmOpLoweringPass")
        self._mapping: Optional[ValueMapping] = None
        self._type_converter: Optional[TypeConverter] = None

    def runOnOperation(self) -> None:
        """Execute pass on a single function using dialect conversion patterns."""
        func = self.getOperation()
        self._mapping = self.getValueMapping()

        # 1. Create TypeConverter
        self._type_converter = TypeConverter()
        self._type_converter.addConversion(self._convert_type)

        # 2. Apply ConversionPatterns
        patterns = RewritePatternSet()
        populateGemmOpLoweringPatterns(patterns, self._type_converter, self)
        applyConversionPatterns(func, patterns, self._type_converter, self._mapping)

    # ========================================================================
    # Type Conversion
    # ========================================================================

    def _convert_type(self, type_) -> Optional[KlTensorType]:
        """Convert High IR type to KL type.

        Returns None if the type doesn't need conversion (pass through).
        """
        if isinstance(type_, KlTensorType):
            # Already a KL type
            return type_
        # For other types, return None to indicate no conversion needed
        return None

    # ========================================================================
    # Helper Methods
    # ========================================================================

    def _get_kl_tensor_type(self, value) -> KlTensorType:
        """Get KlTensorType for GEMM operation result.

        Prerequisites: TensorTypeLoweringPass must run before this pass,
        ensuring all value.type are KlTensorType.

        Args:
            value: The Value to get type from (value.type must be KlTensorType)

        Returns:
            KlTensorType with:
            - addr: from base type
            - stride: None (L2 data is contiguous for GEMM output)
            - core_map: Preserved from base type
        """
        # Get base type (prefer mapped value, fallback to value.type)
        kl_value = self._mapping.lookup(value)
        base_type = kl_value.type if kl_value else value.type

        # Just clear stride (L2 data is contiguous)
        return base_type.clone(stride=None)
