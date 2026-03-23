"""Vector Op Lowering Pass - MLIR-style dialect conversion.

This pass converts High IR vector compute operations to Kl-IR operations.

The transformation includes:
1. Binary operations: Add, Sub, Mul, Div -> KlBinaryOp
2. Ternary operations: MulMul -> KlTernaryOp
3. Reduction operations: Reduce, PowReduce, MaxReduce, MinReduce -> KlReduce
4. Fused operations: MulsAddsRsqrt -> KlFusedOp

MLIR Dialect Conversion:
This pass uses MLIR-style dialect conversion patterns:
- Uses ConversionPattern with OperandAdaptor for type-converted operands
- Uses ConversionPatternRewriter for value mapping
- Uses runOnOperation() instead of run_on_function()
- Uses applyConversionPatterns() instead of manual walk+replace

This pass should be run after LoadStoreLoweringPass.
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
from ..ir.node import (
    Operation,
    # Binary operations
    Add, Sub, Mul, Div, BinaryOp,
    # Ternary operations
    MulMul, TernaryOp,
    # Reduce operations
    Reduce, PowReduce, MaxReduce, MinReduce, ReduceOp,
    # Fused operations
    MulsAddsRsqrt, FusedOp,
)
from ..ir.value import ConstantValue
from ..ir.kl import (
    KlBinaryOp, KlTernaryOp, KlReduce, KlFusedOp,
    KlTensorType,
)


# ============================================================================
# Section 1: ConversionPatterns
# ============================================================================

class BinaryOpToKlPattern(ConversionPattern):
    """Convert Add/Sub/Mul/Div to KlBinaryOp.

    Uses MLIR-style dialect conversion:
    1. Gets type-converted operands via OperandAdaptor
    2. Creates KlBinaryOp with proper SSA form
    3. Uses replaceOpWithNewOp to establish value mappings
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'VectorOpLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, BinaryOp):
            return False

        # Get op_kind from class attribute
        op_kind = op.op_kind

        # Get remapped operands via adaptor (already type-converted)
        lhs_kl_value = adaptor.getOperand(0)
        rhs_kl_value = adaptor.getOperand(1)

        # Get KlTensorType for result
        dst_kl = self._pass._get_kl_tensor_type(op.res)

        # Create KlBinaryOp
        kl_op = KlBinaryOp(op_kind=op_kind, dst=dst_kl)

        # Set SSA operands
        kl_op.set_operands(lhs_kl_value, rhs_kl_value)

        # Copy barriers (including inter-tile barriers)
        kl_op.sb = getattr(op, 'sb', [])
        kl_op.wb = getattr(op, 'wb', [])
        kl_op.head_id = getattr(op, 'head_id', None)
        kl_op.inter_sb = getattr(op, 'inter_sb', [])
        kl_op.inter_wb = getattr(op, 'inter_wb', [])

        # Replace op and establish result mapping
        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class TernaryOpToKlPattern(ConversionPattern):
    """Convert MulMul to KlTernaryOp.

    Uses MLIR-style dialect conversion.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'VectorOpLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, TernaryOp):
            return False

        # Get op_kind from class attribute
        op_kind = op.op_kind

        # Get remapped operands via adaptor
        a_kl_value = adaptor.getOperand(0)
        b_kl_value = adaptor.getOperand(1)
        c_kl_value = adaptor.getOperand(2)

        # Get KlTensorType for result
        dst_kl = self._pass._get_kl_tensor_type(op.res)

        # Create KlTernaryOp
        kl_op = KlTernaryOp(op_kind=op_kind, dst=dst_kl)

        # Set SSA operands
        kl_op.set_operands(a_kl_value, b_kl_value, c_kl_value)

        # Copy barriers (including inter-tile barriers)
        kl_op.sb = getattr(op, 'sb', [])
        kl_op.wb = getattr(op, 'wb', [])
        kl_op.head_id = getattr(op, 'head_id', None)
        kl_op.inter_sb = getattr(op, 'inter_sb', [])
        kl_op.inter_wb = getattr(op, 'inter_wb', [])

        # Replace op and establish result mapping
        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class ReduceOpToKlPattern(ConversionPattern):
    """Convert Reduce/PowReduce/MaxReduce/MinReduce to KlReduce.

    Uses MLIR-style dialect conversion.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'VectorOpLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, ReduceOp):
            return False

        # Get reduce_kind from class attribute
        reduce_kind = op.reduce_kind

        # Get remapped operand via adaptor
        src_kl_value = adaptor.getOperand(0)

        # Get KlTensorType for result
        dst_kl = self._pass._get_kl_tensor_type(op.res)

        # Get axis (convert to list if necessary)
        axis = op.axis
        if not isinstance(axis, list):
            axis = [axis]

        # Create KlReduce
        kl_op = KlReduce(
            reduce_kind=reduce_kind,
            dst=dst_kl,
            axis=axis,
            keep_axis=op.keep_axis,
        )

        # Set SSA operands
        kl_op.set_operands(src_kl_value)

        # Copy barriers (including inter-tile barriers)
        kl_op.sb = getattr(op, 'sb', [])
        kl_op.wb = getattr(op, 'wb', [])
        kl_op.head_id = getattr(op, 'head_id', None)
        kl_op.inter_sb = getattr(op, 'inter_sb', [])
        kl_op.inter_wb = getattr(op, 'inter_wb', [])

        # Replace op and establish result mapping
        rewriter.replaceOpWithNewOp(op, kl_op)
        return True


class FusedOpToKlPattern(ConversionPattern):
    """Convert MulsAddsRsqrt to KlFusedOp.

    Uses MLIR-style dialect conversion.
    """

    def __init__(self, type_converter: TypeConverter, pass_instance: 'VectorOpLoweringPass'):
        super().__init__(type_converter)
        self._pass = pass_instance

    def match_and_rewrite_with_adaptor(
        self,
        op: Operation,
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        if not isinstance(op, FusedOp):
            return False

        # Get op_kind from class attribute
        op_kind = op.op_kind

        # Get remapped operand via adaptor
        src_kl_value = adaptor.getOperand(0)

        # Get KlTensorType for result
        dst_kl = self._pass._get_kl_tensor_type(op.res)

        # Collect scalar inputs - unwrap ConstantValue to raw values
        scalar_inputs = []
        if hasattr(op, 'eps'):
            scalar_inputs.append(('eps', op.eps))
        if len(op.operands) > 1:
            # mean is the second operand, may be wrapped in ConstantValue
            mean_value = op.operands[1]
            if isinstance(mean_value, ConstantValue):
                mean_value = mean_value.get_constant()
            scalar_inputs.append(('mean', mean_value))

        # Create KlFusedOp
        kl_op = KlFusedOp(
            op_kind=op_kind,
            dst=dst_kl,
            scalar_inputs=scalar_inputs,
        )

        # Set SSA operands
        kl_op.set_operands(src_kl_value)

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

def populateVectorOpLoweringPatterns(
    patterns: RewritePatternSet,
    type_converter: TypeConverter,
    pass_instance: 'VectorOpLoweringPass'
) -> None:
    """Populate patterns for vector op lowering."""
    patterns.add(BinaryOpToKlPattern(type_converter, pass_instance))
    patterns.add(TernaryOpToKlPattern(type_converter, pass_instance))
    patterns.add(ReduceOpToKlPattern(type_converter, pass_instance))
    patterns.add(FusedOpToKlPattern(type_converter, pass_instance))


# ============================================================================
# Section 3: Main Pass
# ============================================================================

class VectorOpLoweringPass(FunctionPass):
    """Pass that converts High IR vector compute operations to Kl-IR operations.

    Uses MLIR-style dialect conversion patterns:
    - BinaryOpToKlPattern for Add/Sub/Mul/Div
    - TernaryOpToKlPattern for MulMul
    - ReduceOpToKlPattern for Reduce/PowReduce/MaxReduce/MinReduce
    - FusedOpToKlPattern for MulsAddsRsqrt

    Uses runOnOperation() instead of run_on_function().
    Uses applyConversionPatterns() instead of manual walk+replace.
    """

    def __init__(self):
        super().__init__("VectorOpLoweringPass")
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
        populateVectorOpLoweringPatterns(patterns, self._type_converter, self)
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
        """Get KlTensorType for vector operation result.

        Prerequisites: TensorTypeLoweringPass must run before this pass,
        ensuring all value.type are KlTensorType.

        After builder fix, value.type.addr already contains correct L2 address.

        Args:
            value: The Value to get type from (value.type must be KlTensorType)

        Returns:
            KlTensorType with:
            - addr: from base type (builder sets this correctly now)
            - stride: None (L2 data is contiguous for vector compute)
            - core_map: Preserved from base type
        """
        # Get base type (prefer mapped value, fallback to value.type)
        kl_value = self._mapping.lookup(value)
        base_type = kl_value.type if kl_value else value.type

        # Just clear stride (L2 data is contiguous)
        return base_type.clone(stride=None)
