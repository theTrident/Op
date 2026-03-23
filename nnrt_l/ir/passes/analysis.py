"""MLIR-style Analysis Framework for NNRT-L IR.

This module provides the analysis infrastructure following MLIR's design:
- PreservedAnalyses: Tracks which analyses remain valid after a pass runs
- Analysis: Base class for all analyses

See: https://mlir.llvm.org/docs/PassManagement/#analysis-management

Concrete analyses are defined in their respective modules:
- AddrGeneratorAnalysis: See transform/addr_generator_analysis.py

Usage:
    class MyPass(FunctionPass):
        def runOnOperation(self):
            func = self.getOperation()

            # Get analysis (constructed on demand, cached)
            from ..transform import AddrGeneratorAnalysis
            analysis = self.getAnalysis(AddrGeneratorAnalysis)

            # Use analysis results
            for info in analysis.get_all_info():
                ...

            # Mark analyses as preserved if IR structure unchanged
            self.markAnalysesPreserved(AddrGeneratorAnalysis)
"""

from __future__ import annotations

from abc import ABC
from typing import Optional, Set, Any, Type, TypeVar


# Type variable for Analysis subclasses
T = TypeVar('T', bound='Analysis')


class PreservedAnalyses:
    """Tracks which analyses remain valid after a pass executes.

    When a pass runs, it may invalidate cached analyses by modifying the IR.
    PreservedAnalyses allows passes to declare which analyses are still valid,
    avoiding unnecessary recomputation.

    Example:
        # In a pass that doesn't modify IR structure:
        self.markAllAnalysesPreserved()

        # In a pass that only modifies specific things:
        self.markAnalysesPreserved(AddrGeneratorAnalysis)
    """

    def __init__(self):
        self._preserved: Set[Type['Analysis']] = set()
        self._all_preserved: bool = False

    def preserve(self, analysis_type: Type['Analysis']) -> None:
        """Mark a specific analysis type as preserved."""
        self._preserved.add(analysis_type)

    def preserveAll(self) -> None:
        """Mark all analyses as preserved."""
        self._all_preserved = True

    def isPreserved(self, analysis_type: Type['Analysis']) -> bool:
        """Check if an analysis type is preserved."""
        if self._all_preserved:
            return True
        return analysis_type in self._preserved

    def none(self) -> bool:
        """Check if no analyses are preserved."""
        return not self._all_preserved and len(self._preserved) == 0


class Analysis(ABC):
    """Base class for all analyses.

    An Analysis computes information about the IR without modifying it.
    Analyses are cached by the AnalysisManager and can be shared between passes.

    Subclasses must implement:
    - __init__(operation, analysis_manager): Constructor that performs the analysis

    Optionally override:
    - isInvalidated(preserved_analyses): Custom invalidation logic
    """

    def __init__(self, operation: Any, analysis_manager: Optional['AnalysisManager'] = None):
        """Initialize the analysis on an operation.

        Args:
            operation: The operation to analyze (e.g., Func, Module)
            analysis_manager: Optional manager for accessing other analyses
        """
        self._operation = operation
        self._analysis_manager = analysis_manager

    def isInvalidated(self, preserved_analyses: PreservedAnalyses) -> bool:
        """Check if this analysis is invalidated.

        Args:
            preserved_analyses: The set of preserved analyses from a pass

        Returns:
            True if this analysis should be invalidated, False otherwise
        """
        return not preserved_analyses.isPreserved(type(self))

    def getOperation(self) -> Any:
        """Get the operation this analysis was computed on."""
        return self._operation
