"""IR module for NNRT-L."""

from .builder import IRBuilder
from .walk import WalkResult, WalkOrder
from .node import (
    # Type system
    Type, IndexType, reset_ssa_names,
    # Base classes
    Operation, Block, Region, Module, Func,
    # Control flow
    For, Parallel, CoreParallel, If, Yield,
    # Tensor manipulation base
    UnaryOp,
    Split, Transpose, Reshape, Subview, ReinterpretCast, Collapse,
    # Memory operations
    MakeTensorView, Load, Store,
    NocCollectiveOp, NocGather, NocBroadcast,
    # Compute operations
    BinaryOp, Add, Sub, Mul, Div,
    TernaryOp, MulMul,
    FusedOp, MulsAddsRsqrt,
    # Reduction operations
    ReduceOp, Reduce, PowReduce, MaxReduce, MinReduce,
    CoreReduce,
    # Padding operations
    PaddingOp, Pad, Depad,
    # Core communication
    CoreCommOp, CoreMerge, CoreBroadcast,
    # Synchronization
    Synchronize,
)
from .value import Value, BlockArgument, OpResult, ConstantValue
from .operand import OpOperand
from .passes import (
    Pass, ModulePass, FunctionPass, OperationPass,
    PassManager, PassResult,
    AnalysisManager,
    PrintIRPass, CountOperationsPass,
    # MLIR-style pattern rewriting infrastructure
    PatternRewriter, RewritePattern, RewritePatternSet,
    PatternApplicator, applyPatternsGreedily,
)
from .printer import IRPrinter, PrinterOptions, print_ir, dump_ir
from .asm_state import AsmState, SSANameState


def builder():
    """Create a new IR builder instance."""
    return IRBuilder()
