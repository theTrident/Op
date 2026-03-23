"""NNRT-L IR Passes.

This module contains analysis and transformation passes for the NNRT-L IR.

The pass infrastructure follows MLIR's design:
- Pass base classes (Pass, ModulePass, FunctionPass, OperationPass)
- Pass management (PassManager, AnalysisManager)
- Analysis framework (Analysis, PreservedAnalyses, AddrGeneratorAnalysis)
- MLIR-style pattern rewriting (PatternRewriter, RewritePattern, etc.)
- MLIR-style dialect conversion (TypeConverter, ConversionPattern, etc.)

For IR traversal, use the walk() and walk_ops() methods on Operation/Func/Block
instead of visitor classes. See ir/walk.py for WalkResult and WalkOrder.

See: https://mlir.llvm.org/docs/PassManagement/
See: https://mlir.llvm.org/docs/DialectConversion/
"""

# Base classes
from .base import (
    PassResult,
    Pass,
    ModulePass,
    FunctionPass,
    OperationPass,
    LegacyOperationPass,
)

# Analysis framework
from .analysis import (
    PreservedAnalyses,
    Analysis,
)

# Manager
from .manager import (
    PassManager,
    AnalysisManager,
)

# Value Mapping (MLIR IRMapping pattern)
from .value_mapping import ValueMapping

# Verifier
from .verifier import (
    VerificationError,
    IRVerifier,
)

# Pattern rewriting
from .pattern_rewrite import (
    PatternRewriter,
    RewritePattern,
    RewritePatternSet,
    PatternApplicator,
    applyPatternsGreedily,
    applyOpPatternsGreedily,
)

# Dialect conversion (MLIR-style)
from .dialect_conversion import (
    TypeConverter,
    SignatureConversion,
    OperandAdaptor,
    ConversionPatternRewriter,
    ConversionPattern,
    applyConversionPatterns,
    convertFuncSignature,
)

# Built-in passes
from .builtin_passes import (
    PrintIRPass,
    CountOperationsPass,
)

# Analysis passes
from .addr_generator_analysis import AddrGeneratorAnalysisPass

__all__ = [
    # Base classes
    'PassResult',
    'Pass',
    'ModulePass',
    'FunctionPass',
    'OperationPass',
    'LegacyOperationPass',
    # Analysis framework
    'PreservedAnalyses',
    'Analysis',
    # Manager
    'PassManager',
    'AnalysisManager',
    # Value Mapping
    'ValueMapping',
    # Verifier
    'VerificationError',
    'IRVerifier',
    # Pattern rewriting
    'PatternRewriter',
    'RewritePattern',
    'RewritePatternSet',
    'PatternApplicator',
    'applyPatternsGreedily',
    'applyOpPatternsGreedily',
    # Dialect conversion
    'TypeConverter',
    'SignatureConversion',
    'OperandAdaptor',
    'ConversionPatternRewriter',
    'ConversionPattern',
    'applyConversionPatterns',
    'convertFuncSignature',
    # Built-in passes
    'PrintIRPass',
    'CountOperationsPass',
    # Analysis passes
    'AddrGeneratorAnalysisPass',
]
