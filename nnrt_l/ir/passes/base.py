"""Pass base infrastructure for NNRT-L IR.

This module provides the base classes for all IR passes, following MLIR's
pass infrastructure design:

- PassResult: Enum for pass execution results
- Pass: Abstract base class for all passes
- OperationPass[OpT]: Generic pass that runs on specific operation types
- FunctionPass: Alias for OperationPass[Func]
- ModulePass: Alias for OperationPass[Module]

See: https://mlir.llvm.org/docs/PassManagement/

Usage:
    class MyFunctionPass(FunctionPass):
        def runOnOperation(self):
            func = self.getOperation()
            func.walk(lambda op: ...)

    class MyModulePass(ModulePass):
        def runOnOperation(self):
            module = self.getOperation()
            ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import TypeVar, Generic, Optional, Any, List, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from ..node import Module, Func, Operation
    from .analysis import Analysis, PreservedAnalyses
    from .manager import AnalysisManager
    from .value_mapping import ValueMapping


class PassResult(Enum):
    """Result of running a pass."""
    SUCCESS = "success"          # Pass completed successfully, IR may be modified
    FAILURE = "failure"          # Pass failed
    NO_CHANGE = "no_change"      # Pass completed but made no changes


class Pass(ABC):
    """Base class for all IR passes.

    A pass represents a transformation or analysis over the IR.
    Subclasses should implement the appropriate run method.

    Attributes:
        name: The name of this pass (defaults to class name).
    """

    def __init__(self, name: Optional[str] = None):
        self._name = name or self.__class__.__name__
        self._statistics = {}

    @property
    def name(self) -> str:
        """Get the name of this pass."""
        return self._name

    def get_statistic(self, key: str) -> Any:
        """Get a statistic value."""
        return self._statistics.get(key, 0)

    def set_statistic(self, key: str, value: Any):
        """Set a statistic value."""
        self._statistics[key] = value

    def increment_statistic(self, key: str, amount: int = 1):
        """Increment a statistic counter."""
        self._statistics[key] = self._statistics.get(key, 0) + amount


# Type variable for operation type
OpT = TypeVar('OpT')


class OperationPass(Pass, Generic[OpT]):
    """Pass that runs on a specific operation type.

    Matches MLIR's mlir::OperationPass<OpT>.
    See: https://mlir.llvm.org/docs/PassManagement/

    This is the main base class for passes. Subclasses should:
    1. Inherit from OperationPass[TargetOpType] (e.g., OperationPass[Func])
    2. Implement runOnOperation() to perform the transformation

    The getOperation() method returns the current operation being processed.

    MLIR-style Analysis API:
    - getAnalysis(AnalysisType): Get or construct an analysis
    - getCachedAnalysis(AnalysisType): Get cached analysis only
    - markAllAnalysesPreserved(): Mark all analyses as preserved
    - markAnalysesPreserved(*types): Mark specific analyses as preserved

    Usage:
        class MyFunctionPass(OperationPass[Func]):
            def runOnOperation(self):
                func = self.getOperation()

                # Get analysis (constructed on demand, cached)
                analysis = self.getAnalysis(AddrGeneratorAnalysis)

                # Use func.walk() to traverse operations
                func.walk(lambda op: ...)

                # Mark analyses as preserved if IR structure unchanged
                self.markAnalysesPreserved(AddrGeneratorAnalysis)

    Attributes:
        _current_op: The operation currently being processed.
        _analysis_manager: The AnalysisManager injected by PassManager.
        _preserved_analyses: Tracks which analyses are preserved after this pass.
    """

    def __init__(self, name: Optional[str] = None):
        super().__init__(name)
        self._current_op: Optional[OpT] = None
        self._analysis_manager: Optional['AnalysisManager'] = None
        self._preserved_analyses: Optional['PreservedAnalyses'] = None

    def getOperation(self) -> OpT:
        """Get the current operation being processed.

        Matches MLIR's OperationPass::getOperation().

        Returns:
            The operation this pass is currently running on.

        Raises:
            RuntimeError: If called outside of runOnOperation().
        """
        if self._current_op is None:
            raise RuntimeError(
                f"getOperation() called outside of runOnOperation() in {self.name}"
            )
        return self._current_op

    @abstractmethod
    def runOnOperation(self) -> None:
        """Run the pass on the current operation.

        Matches MLIR's OperationPass::runOnOperation().
        This is the main entry point for the pass logic.

        The current operation can be accessed via getOperation().
        """
        pass

    def run(self, op: OpT) -> bool:
        """Internal: run pass on an operation.

        This method is called by the PassManager for each target operation.

        Args:
            op: The operation to process.

        Returns:
            True if the pass modified the IR (currently always True).
        """
        self._current_op = op
        # Reset preserved analyses for this run
        from .analysis import PreservedAnalyses
        self._preserved_analyses = PreservedAnalyses()
        try:
            self.runOnOperation()
        finally:
            self._current_op = None
        return True

    # ========================================================================
    # MLIR-style Analysis API
    # ========================================================================

    def _set_analysis_manager(self, manager: 'AnalysisManager') -> None:
        """Set the AnalysisManager (called by PassManager)."""
        self._analysis_manager = manager

    def _get_preserved_analyses(self) -> 'PreservedAnalyses':
        """Get the PreservedAnalyses (called by PassManager)."""
        from .analysis import PreservedAnalyses
        if self._preserved_analyses is None:
            self._preserved_analyses = PreservedAnalyses()
        return self._preserved_analyses

    def getAnalysis(self, analysis_type: Type['Analysis']) -> 'Analysis':
        """Get or construct an analysis for the current operation.

        Matches MLIR's Pass::getAnalysis<AnalysisT>().

        Args:
            analysis_type: The Analysis subclass to get

        Returns:
            The analysis instance

        Raises:
            RuntimeError: If called outside of runOnOperation() or without
                          an AnalysisManager
        """
        if self._current_op is None:
            raise RuntimeError(
                f"getAnalysis() called outside of runOnOperation() in {self.name}"
            )
        if self._analysis_manager is None:
            raise RuntimeError(
                f"getAnalysis() called without AnalysisManager in {self.name}. "
                "Ensure the pass is run through PassManager."
            )
        return self._analysis_manager.getAnalysis(analysis_type, self._current_op)

    def getCachedAnalysis(self, analysis_type: Type['Analysis']) -> Optional['Analysis']:
        """Get a cached analysis if available.

        Matches MLIR's Pass::getCachedAnalysis<AnalysisT>().

        Unlike getAnalysis(), this does not construct the analysis if not cached.

        Args:
            analysis_type: The Analysis subclass to get

        Returns:
            The cached analysis instance, or None if not cached

        Raises:
            RuntimeError: If called outside of runOnOperation()
        """
        if self._current_op is None:
            raise RuntimeError(
                f"getCachedAnalysis() called outside of runOnOperation() in {self.name}"
            )
        if self._analysis_manager is None:
            return None
        return self._analysis_manager.getCachedAnalysis(analysis_type, self._current_op)

    def markAllAnalysesPreserved(self) -> None:
        """Mark all analyses as preserved.

        Call this when the pass does not modify the IR in a way that
        would invalidate any analyses.
        """
        self._get_preserved_analyses().preserveAll()

    def markAnalysesPreserved(self, *analysis_types: Type['Analysis']) -> None:
        """Mark specific analyses as preserved.

        Call this to indicate that specific analyses are still valid
        after this pass runs.

        Args:
            *analysis_types: Analysis types to mark as preserved
        """
        preserved = self._get_preserved_analyses()
        for analysis_type in analysis_types:
            preserved.preserve(analysis_type)

    def getValueMapping(self) -> 'ValueMapping':
        """Get the shared ValueMapping for lowering passes.

        This provides access to the MLIR-style IRMapping for tracking
        High-IR to KL Value correspondences during lowering.

        Multiple lowering passes can share the same ValueMapping,
        allowing later passes to reuse KL Values created by earlier passes.

        Returns:
            The shared ValueMapping instance

        Raises:
            RuntimeError: If called without an AnalysisManager
        """
        if self._analysis_manager is None:
            raise RuntimeError(
                f"getValueMapping() called without AnalysisManager in {self.name}. "
                "Ensure the pass is run through PassManager."
            )
        return self._analysis_manager.getValueMapping()


# ============================================================================
# Backward-compatible Pass Classes
# ============================================================================

# Import here to avoid circular imports
from ..node import Module, Func


class ModulePass(OperationPass[Module]):
    """A pass that operates on an entire Module.

    Equivalent to MLIR's OperationPass<ModuleOp>.

    Module passes have access to the complete IR and can perform
    cross-function analyses and transformations.

    Usage:
        class MyModulePass(ModulePass):
            def runOnOperation(self):
                module = self.getOperation()
                # Process the entire module
    """

    def run_on_module(self, module: Module) -> bool:
        """Run the pass on a module (backward-compatible interface).

        New code should override runOnOperation() instead.

        Args:
            module: The module to transform/analyze.

        Returns:
            True if the IR was modified, False otherwise.
        """
        return self.run(module)

    def runOnOperation(self) -> None:
        """Default implementation for backward compatibility.

        Override this method in subclasses to implement the pass logic.
        """
        # Default: no-op for backward compatibility
        pass


class FunctionPass(OperationPass[Func]):
    """A pass that operates on individual functions.

    Equivalent to MLIR's OperationPass<func::FuncOp>.

    Function passes are run on each function in the module independently.
    They cannot add or remove functions from the module.

    Usage:
        class MyFunctionPass(FunctionPass):
            def runOnOperation(self):
                func = self.getOperation()
                # Use walk to traverse operations
                func.walk(lambda op: ...)
    """

    def run_on_function(self, func: Func) -> bool:
        """Run the pass on a function (backward-compatible interface).

        New code should override runOnOperation() instead.

        Args:
            func: The function to transform/analyze.

        Returns:
            True if the IR was modified, False otherwise.
        """
        return self.run(func)

    def runOnOperation(self) -> None:
        """Default implementation for backward compatibility.

        Override this method in subclasses to implement the pass logic.
        """
        # Default: no-op for backward compatibility
        pass


# ============================================================================
# Legacy OperationPass (for backward compatibility)
# ============================================================================

class LegacyOperationPass(Pass):
    """Legacy operation pass that operates on specific operation types.

    This is the old-style operation pass for backward compatibility.
    New code should use OperationPass[OpType] instead.
    """

    def __init__(self, op_types: List[type], name: Optional[str] = None):
        """Initialize the operation pass.

        Args:
            op_types: List of operation types this pass should run on.
            name: Optional name for the pass.
        """
        super().__init__(name)
        self.op_types = op_types

    @abstractmethod
    def run_on_operation(self, op: Any) -> bool:
        """Run the pass on an operation.

        Args:
            op: The operation to transform/analyze.

        Returns:
            True if the IR was modified, False otherwise.
        """
        pass
