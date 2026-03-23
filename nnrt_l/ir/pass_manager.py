"""MLIR-style Pass infrastructure for NNRT-L IR.

This module provides a pass management framework similar to MLIR's pass infrastructure,
allowing for modular IR transformations and analyses.

NOTE: This file is a re-export for backward compatibility.
The actual implementation has been moved to ir/passes/ directory.
New code should import from nnrt_l.ir.passes directly.

For IR traversal, use the walk() and walk_ops() methods on Operation/Func/Block
instead of visitor classes. See ir/walk.py for WalkResult and WalkOrder.

Usage:
    from nnrt_l.ir.pass_manager import PassManager, ModulePass, FunctionPass

    class MyOptimizationPass(FunctionPass):
        def run_on_function(self, func):
            # Transform the function
            return True  # Return True if IR was modified

    pm = PassManager()
    pm.add_pass(MyOptimizationPass())
    pm.run(module)
"""

# Re-export all components from the passes module for backward compatibility
from .passes import (
    # Base classes
    PassResult,
    Pass,
    ModulePass,
    FunctionPass,
    OperationPass,
    # Manager
    PassManager,
    AnalysisManager,
    # Value Mapping
    ValueMapping,
    # Pattern rewriting
    PatternRewriter,
    RewritePattern,
    RewritePatternSet,
    PatternApplicator,
    applyPatternsGreedily,
    applyOpPatternsGreedily,
    # Built-in passes
    PrintIRPass,
    CountOperationsPass,
)

__all__ = [
    # Base classes
    'PassResult',
    'Pass',
    'ModulePass',
    'FunctionPass',
    'OperationPass',
    # Manager
    'PassManager',
    'AnalysisManager',
    # Value Mapping
    'ValueMapping',
    # Pattern rewriting
    'PatternRewriter',
    'RewritePattern',
    'RewritePatternSet',
    'PatternApplicator',
    'applyPatternsGreedily',
    'applyOpPatternsGreedily',
    # Built-in passes
    'PrintIRPass',
    'CountOperationsPass',
]
