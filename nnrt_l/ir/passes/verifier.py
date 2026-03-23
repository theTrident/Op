"""IR verification utilities.

This module provides MLIR-style IR verification after each pass execution.
The verifier checks IR invariants to catch issues early and identify
which pass introduced a problem.
"""

from ..node import (
    Module, Func, Block,
    Parallel, For, If,
    Operation,
)


class VerificationError(Exception):
    """Raised when IR verification fails.

    This exception indicates that the IR violates an invariant,
    typically after a pass has made invalid transformations.
    """
    pass


class IRVerifier:
    """Verifies IR invariants.

    The verifier traverses the IR and calls each Operation's verify() method.
    Operations are responsible for validating their own invariants.

    Usage:
        verifier = IRVerifier()
        verifier.verify_module(module, "TensorTypeLoweringPass")
    """

    def verify_module(self, module: Module, pass_name: str) -> None:
        """Verify module after pass execution.

        Args:
            module: The IR module to verify.
            pass_name: Name of the pass that just ran (for error messages).

        Raises:
            VerificationError: If verification fails.
        """
        for region in module.get_regions():
            for block in region.blocks:
                self._verify_block(block, pass_name)

    def _verify_block(self, block: Block, pass_name: str) -> None:
        """Verify all operations in a block."""
        for op in block.stmts:
            self._verify_operation(op, pass_name)

    def _verify_operation(self, op: Operation, pass_name: str) -> None:
        """Verify a single operation and its nested regions."""
        # Call operation-specific verification
        try:
            op.verify()
        except VerificationError:
            raise
        except Exception as e:
            raise VerificationError(
                f"after {pass_name}: {type(op).__name__}.verify() failed: {e}"
            )

        # Recursively verify nested regions
        if isinstance(op, Func):
            for region in op.regions:
                for block in region.blocks:
                    self._verify_block(block, pass_name)

        elif isinstance(op, (Parallel, For)):
            for region in op.body:
                for block in region.blocks:
                    self._verify_block(block, pass_name)

        elif isinstance(op, If):
            for block in op.then_region.blocks:
                self._verify_block(block, pass_name)
            if op.has_else():
                for block in op.else_region.blocks:
                    self._verify_block(block, pass_name)
