"""Built-in passes for debugging and analysis.

This module provides:
- PrintIRPass: Prints IR for debugging
- CountOperationsPass: Counts operations in the IR
"""

from .base import ModulePass
from ..node import Module, Func, Block, Parallel, For


class PrintIRPass(ModulePass):
    """A simple pass that prints the IR using IRPrinter."""

    def __init__(self, label: str = "IR", options=None):
        super().__init__("PrintIRPass")
        self.label = label
        self.options = options

    def run_on_module(self, module: Module) -> bool:
        from ..printer import IRPrinter
        print(f"\n=== {self.label} ===")
        printer = IRPrinter(self.options)
        print(printer.print(module))
        return False  # Does not modify IR


class CountOperationsPass(ModulePass):
    """A pass that counts operations in the IR."""

    def __init__(self):
        super().__init__("CountOperationsPass")

    def run_on_module(self, module: Module) -> bool:
        counts = {}

        def count_block(block: Block):
            for stmt in block.stmts:
                op_type = type(stmt).__name__
                counts[op_type] = counts.get(op_type, 0) + 1

                if isinstance(stmt, Func):
                    for region in stmt.regions:
                        for blk in region.blocks:
                            count_block(blk)
                elif isinstance(stmt, (Parallel, For)):
                    for region in stmt.body:
                        for blk in region.blocks:
                            count_block(blk)

        for region in module.get_regions():
            for block in region.blocks:
                count_block(block)

        for op_type, count in sorted(counts.items()):
            self.set_statistic(op_type, count)

        return False  # Does not modify IR
