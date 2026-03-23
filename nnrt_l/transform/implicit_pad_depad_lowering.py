"""Implicit Pad/Depad Lowering Pass.

This pass fixes the loc and addr for implicit Pad/Depad operations.

For implicit Pad/Depad (l2_addr=None, explicit=False), the result should
inherit loc and addr from the input operand, since no actual memory
operation is performed.

This pass should run BEFORE TensorTypeLoweringPass, operating on High IR
Tensor types directly.

Usage:
    from AGOPS.nnrt_l.ir.pass_manager import PassManager
    from AGOPS.nnrt_l.transform import ImplicitPadDepadLoweringPass, TensorTypeLoweringPass

    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(ImplicitPadDepadLoweringPass())  # Before TensorTypeLoweringPass
    pm.add_pass(TensorTypeLoweringPass())
    pm.run(module)
"""

from ..ir.pass_manager import (
    FunctionPass, PatternRewriter, RewritePattern,
    RewritePatternSet, applyOpPatternsGreedily
)
from ..ir.node import Func, Pad, Depad, PaddingOp
from ..types import Tensor


class ImplicitPadDepadPattern(RewritePattern):
    """Pattern to fix loc/addr for implicit Pad/Depad operations.

    For implicit Pad/Depad, the result should inherit loc and addr from
    the input operand, since no actual memory operation is performed.

    This pattern operates on High IR Tensor types (before TensorTypeLoweringPass).
    """

    def match_and_rewrite(self, op, rewriter: PatternRewriter) -> bool:
        # Only match implicit Pad/Depad
        if not isinstance(op, (Pad, Depad, PaddingOp)):
            return False
        if op.explicit:
            return False

        # Get input and result types (must be Tensor)
        input_value = op.operands[0]
        input_type = input_value.type
        current_type = op.res.type

        # Validate types are Tensor
        if not isinstance(input_type, Tensor) or not isinstance(current_type, Tensor):
            return False

        # Check if already has correct loc/addr (skip if already processed)
        if current_type.loc == input_type.loc and current_type.addr == input_type.addr:
            return False

        # Update loc and addr in-place
        current_type.loc = input_type.loc
        current_type.addr = input_type.addr

        return True


def populateImplicitPadDepadPatterns(patterns: RewritePatternSet) -> None:
    """Populate patterns for implicit Pad/Depad lowering.

    Args:
        patterns: RewritePatternSet to populate
    """
    patterns.add(ImplicitPadDepadPattern())


class ImplicitPadDepadLoweringPass(FunctionPass):
    """Pass that fixes loc/addr for implicit Pad/Depad operations.

    For implicit Pad/Depad (l2_addr=None, explicit=False), the result should
    inherit loc and addr from the input operand.

    This pass must run BEFORE TensorTypeLoweringPass, operating on High IR
    Tensor types directly.
    """

    def __init__(self):
        """Initialize pass."""
        super().__init__("ImplicitPadDepadLoweringPass")

    def run_on_function(self, func: Func) -> bool:
        """Execute pass using MLIR-style pattern rewriting."""
        patterns = RewritePatternSet()
        populateImplicitPadDepadPatterns(patterns)
        return applyOpPatternsGreedily(func, patterns)
