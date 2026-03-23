"""Pass manager for orchestrating IR transformations.

This module provides:
- PassManager: Manages and executes a pipeline of passes
- AnalysisManager: Caches analysis results between passes (MLIR-style)

See: https://mlir.llvm.org/docs/PassManagement/
"""

from typing import List, Callable, Any, Type as TypingType, Optional, Dict, Tuple, Set

from .base import Pass, ModulePass, FunctionPass, OperationPass, LegacyOperationPass, PassResult
from .analysis import Analysis, PreservedAnalyses
from .verifier import IRVerifier, VerificationError
from .value_mapping import ValueMapping
from ..node import Module, Func, Block, Parallel, For, If


class PassManager:
    """Manages and executes a pipeline of passes.

    The PassManager orchestrates the execution of multiple passes
    on IR modules, handling pass ordering and providing hooks for
    instrumentation.

    MLIR-style features:
    - Integrated AnalysisManager for caching and sharing analyses between passes
    - Automatic analysis invalidation based on PreservedAnalyses

    Example:
        pm = PassManager()
        pm.add_pass(ConstantFoldingPass())
        pm.add_pass(DeadCodeEliminationPass())
        pm.run(module)
    """

    def __init__(self, enable_ir_printing: bool = False,
                 enable_timing: bool = False,
                 enable_verification: bool = True):
        """Initialize the PassManager.

        Args:
            enable_ir_printing: If True, print IR after each pass.
            enable_timing: If True, measure and report pass execution time.
            enable_verification: If True, verify IR after each pass (MLIR-style).
        """
        self._passes: List[Pass] = []
        self._enable_ir_printing = enable_ir_printing
        self._enable_timing = enable_timing
        self._enable_verification = enable_verification
        self._pass_timing: dict = {}
        self._before_pass_callbacks: List[Callable] = []
        self._after_pass_callbacks: List[Callable] = []
        self._verifier = IRVerifier() if enable_verification else None
        self._analysis_manager = AnalysisManager()
        # MLIR-style IR snapshot storage for enableIRPrinting()
        self._ir_snapshots: Dict[str, str] = {}  # pass_name -> IR string
        self._capture_passes: Optional[Set[str]] = None  # None = don't capture, set() = capture specified passes

    def add_pass(self, pass_instance: Pass) -> 'PassManager':
        """Add a pass to the pipeline.

        Args:
            pass_instance: The pass to add.

        Returns:
            Self for method chaining.
        """
        self._passes.append(pass_instance)
        return self

    def add_passes(self, passes: List[Pass]) -> 'PassManager':
        """Add multiple passes to the pipeline.

        Args:
            passes: List of passes to add.

        Returns:
            Self for method chaining.
        """
        self._passes.extend(passes)
        return self

    def clear(self):
        """Clear all passes from the pipeline."""
        self._passes.clear()
        self._pass_timing.clear()

    def add_before_pass_callback(self, callback: Callable[[Pass, Module], None]):
        """Add a callback to run before each pass.

        Args:
            callback: Function taking (pass, module) arguments.
        """
        self._before_pass_callbacks.append(callback)

    def add_after_pass_callback(self, callback: Callable[[Pass, Module, bool], None]):
        """Add a callback to run after each pass.

        Args:
            callback: Function taking (pass, module, modified) arguments.
        """
        self._after_pass_callbacks.append(callback)

    # ========================================================================
    # MLIR-style IR Printing / Snapshot API
    # ========================================================================

    def enable_ir_capture(self, after_passes: Optional[List[str]] = None) -> 'PassManager':
        """Enable IR snapshot capture after passes (MLIR-style enableIRPrinting).

        This method enables capturing IR snapshots after specified passes.
        Unlike enable_ir_printing which prints to stdout, this stores snapshots
        internally for later retrieval via get_ir_snapshot().

        The Pass Pipeline always runs to completion - this only controls which
        intermediate states are captured, following MLIR's PassInstrumentation
        pattern.

        Args:
            after_passes: List of pass names to capture IR after.
                         Supports both short names ('TensorTypeLowering') and
                         full names ('TensorTypeLoweringPass').
                         If None, captures after ALL passes.

        Returns:
            Self for method chaining.

        Example:
            pm = PassManager()
            pm.enable_ir_capture(['CoreDimMaterialize', 'TensorTypeLowering'])
            pm.add_pass(CoreDimMaterializePass())
            pm.add_pass(TensorTypeLoweringPass())
            pm.run(module)

            # Later: retrieve snapshots
            ir_after_core = pm.get_ir_snapshot('CoreDimMaterialize')
            ir_after_tensor = pm.get_ir_snapshot('TensorTypeLowering')
        """
        if after_passes is None:
            # Capture all passes - use empty set as sentinel
            self._capture_passes = set()
        else:
            # Normalize names: remove 'Pass' suffix for matching
            self._capture_passes = set()
            for name in after_passes:
                short_name = name.replace('Pass', '')
                self._capture_passes.add(short_name)
        return self

    def get_ir_snapshot(self, pass_name: str) -> Optional[str]:
        """Get the IR snapshot captured after a specific pass.

        Args:
            pass_name: The pass name (short or full form).
                      E.g., 'TensorTypeLowering' or 'TensorTypeLoweringPass'.

        Returns:
            The IR string captured after that pass, or None if not captured.
        """
        # Normalize name
        short_name = pass_name.replace('Pass', '')
        return self._ir_snapshots.get(short_name)

    def get_all_ir_snapshots(self) -> Dict[str, str]:
        """Get all captured IR snapshots.

        Returns:
            Dictionary mapping pass short names to IR strings.
        """
        return self._ir_snapshots.copy()

    def _should_capture_ir(self, pass_name: str) -> bool:
        """Check if IR should be captured after this pass.

        Args:
            pass_name: The full pass name (e.g., 'TensorTypeLoweringPass').

        Returns:
            True if IR should be captured.
        """
        if self._capture_passes is None:
            return False  # IR capture not enabled
        if len(self._capture_passes) == 0:
            return True  # Empty set = capture all
        # Check if this pass is in the capture list
        short_name = pass_name.replace('Pass', '')
        return short_name in self._capture_passes

    def _capture_ir_snapshot(self, pass_name: str, module: Module) -> None:
        """Capture IR snapshot after a pass.

        Args:
            pass_name: The full pass name.
            module: The module to snapshot.
        """
        from ..printer import IRPrinter
        printer = IRPrinter()
        short_name = pass_name.replace('Pass', '')
        self._ir_snapshots[short_name] = printer.print(module)

    def run(self, module: Module) -> PassResult:
        """Run all passes on the module.

        Args:
            module: The IR module to transform.

        Returns:
            PassResult indicating the overall result.
        """
        import time

        any_modified = False

        for pass_instance in self._passes:
            # Run before-pass callbacks
            for callback in self._before_pass_callbacks:
                callback(pass_instance, module)

            # Execute the pass with optional timing
            start_time = time.time() if self._enable_timing else 0

            try:
                modified = self._run_pass(pass_instance, module)
                any_modified = any_modified or modified

                # MLIR-style: verify after each pass
                if self._enable_verification and self._verifier is not None:
                    self._verifier.verify_module(module, pass_instance.name)

            except VerificationError as e:
                print(f"Verification failed after '{pass_instance.name}': {e}")
                raise
            except Exception as e:
                print(f"Pass '{pass_instance.name}' failed with error: {e}")
                return PassResult.FAILURE

            if self._enable_timing:
                elapsed = time.time() - start_time
                self._pass_timing[pass_instance.name] = elapsed

            # Run after-pass callbacks
            for callback in self._after_pass_callbacks:
                callback(pass_instance, module, modified)

            # Print IR if enabled
            if self._enable_ir_printing and modified:
                print(f"\n=== After {pass_instance.name} ===")
                print(module)

            # MLIR-style: capture IR snapshot if enabled
            if self._should_capture_ir(pass_instance.name):
                self._capture_ir_snapshot(pass_instance.name, module)

        return PassResult.SUCCESS if any_modified else PassResult.NO_CHANGE

    def _run_pass(self, pass_instance: Pass, module: Module) -> bool:
        """Run a single pass on the module.

        Args:
            pass_instance: The pass to run.
            module: The module to transform.

        Returns:
            True if the pass modified the IR.
        """
        # Inject AnalysisManager for OperationPass subclasses
        if isinstance(pass_instance, OperationPass):
            pass_instance._set_analysis_manager(self._analysis_manager)

        try:
            # Check for legacy OperationPass first (has op_types attribute)
            if isinstance(pass_instance, LegacyOperationPass):
                return self._run_legacy_operation_pass(pass_instance, module)

            # FunctionPass: runs on each function
            elif isinstance(pass_instance, FunctionPass):
                modified = False
                for region in module.get_regions():
                    for block in region.blocks:
                        for stmt in block.stmts:
                            if isinstance(stmt, Func):
                                modified = pass_instance.run_on_function(stmt) or modified
                return modified

            # ModulePass: runs on the entire module
            elif isinstance(pass_instance, ModulePass):
                return pass_instance.run_on_module(module)

            else:
                raise TypeError(f"Unknown pass type: {type(pass_instance)}")
        finally:
            # Process analysis invalidation based on PreservedAnalyses
            if isinstance(pass_instance, OperationPass):
                preserved = pass_instance._get_preserved_analyses()
                self._analysis_manager.invalidate(preserved)

    def _run_legacy_operation_pass(self, pass_instance: LegacyOperationPass, module: Module) -> bool:
        """Run a legacy operation pass on all matching operations.

        Args:
            pass_instance: The legacy operation pass to run.
            module: The module to traverse.

        Returns:
            True if any operation was modified.
        """
        modified = False

        def visit_block(block: Block):
            nonlocal modified
            for stmt in block.stmts:
                # Check if this operation matches the pass's target types
                if any(isinstance(stmt, op_type) for op_type in pass_instance.op_types):
                    modified = pass_instance.run_on_operation(stmt) or modified

                # Visit nested regions
                if isinstance(stmt, Func):
                    for region in stmt.regions:
                        for blk in region.blocks:
                            visit_block(blk)
                elif isinstance(stmt, (Parallel, For)):
                    for region in stmt.body:
                        for blk in region.blocks:
                            visit_block(blk)
                elif isinstance(stmt, If):
                    for blk in stmt.then_region.blocks:
                        visit_block(blk)
                    if stmt.has_else():
                        for blk in stmt.else_region.blocks:
                            visit_block(blk)

        for region in module.get_regions():
            for block in region.blocks:
                visit_block(block)

        return modified

    def get_timing(self) -> dict:
        """Get pass timing information.

        Returns:
            Dictionary mapping pass names to execution times in seconds.
        """
        return self._pass_timing.copy()

    def print_timing(self):
        """Print pass timing information."""
        if not self._pass_timing:
            print("No timing information available.")
            return

        print("\n=== Pass Timing ===")
        total = 0.0
        for name, elapsed in self._pass_timing.items():
            print(f"  {name}: {elapsed*1000:.2f}ms")
            total += elapsed
        print(f"  Total: {total*1000:.2f}ms")


class AnalysisManager:
    """Manages analysis results that can be shared between passes.

    MLIR-style analysis management:
    - Analyses are constructed on demand via getAnalysis()
    - Results are cached and can be shared between passes
    - Analyses are invalidated based on PreservedAnalyses from passes
    - ValueMapping is shared across lowering passes (MLIR IRMapping pattern)

    See: https://mlir.llvm.org/docs/PassManagement/#analysis-management
    """

    def __init__(self):
        # Cache: (analysis_type, id(operation)) -> Analysis instance
        self._cache: Dict[Tuple[TypingType, int], Analysis] = {}
        # Shared ValueMapping for lowering passes (MLIR IRMapping pattern)
        self._value_mapping: Optional[ValueMapping] = None

    def getAnalysis(self, analysis_type: TypingType[Analysis], operation: Any) -> Analysis:
        """Get or construct an analysis for an operation.

        If the analysis is cached, returns the cached instance.
        Otherwise, constructs a new analysis and caches it.

        Args:
            analysis_type: The Analysis subclass to get
            operation: The operation to analyze (e.g., Func)

        Returns:
            The analysis instance
        """
        cache_key = (analysis_type, id(operation))

        if cache_key in self._cache:
            return self._cache[cache_key]

        # Construct the analysis
        analysis = analysis_type(operation, self)
        self._cache[cache_key] = analysis
        return analysis

    def getCachedAnalysis(self, analysis_type: TypingType[Analysis],
                          operation: Any) -> Optional[Analysis]:
        """Get a cached analysis if available.

        Unlike getAnalysis(), this does not construct the analysis if not cached.

        Args:
            analysis_type: The Analysis subclass to get
            operation: The operation to analyze

        Returns:
            The cached analysis instance, or None if not cached
        """
        cache_key = (analysis_type, id(operation))
        return self._cache.get(cache_key)

    def invalidate(self, preserved_analyses: Optional[PreservedAnalyses] = None) -> None:
        """Invalidate analyses based on PreservedAnalyses.

        If no PreservedAnalyses is provided, all analyses are invalidated.
        Otherwise, only analyses not marked as preserved are invalidated.

        Args:
            preserved_analyses: The PreservedAnalyses from a pass, or None
        """
        if preserved_analyses is None:
            self._cache.clear()
            return

        # Invalidate analyses based on their isInvalidated() method
        to_remove = []
        for cache_key, analysis in self._cache.items():
            if analysis.isInvalidated(preserved_analyses):
                to_remove.append(cache_key)

        for key in to_remove:
            del self._cache[key]

    def invalidateAll(self) -> None:
        """Invalidate all cached analyses."""
        self._cache.clear()

    # ========================================================================
    # ValueMapping API (MLIR IRMapping pattern)
    # ========================================================================

    def getValueMapping(self) -> ValueMapping:
        """Get the shared ValueMapping for lowering passes.

        Multiple lowering passes can share the same ValueMapping to track
        High-IR to KL Value correspondences. This follows MLIR's IRMapping
        pattern for non-invasive value tracking during lowering.

        The ValueMapping is created lazily on first access and persists
        across all passes in the pipeline.

        Returns:
            The shared ValueMapping instance
        """
        if self._value_mapping is None:
            self._value_mapping = ValueMapping()
        return self._value_mapping

    def clearValueMapping(self) -> None:
        """Clear the shared ValueMapping.

        This should be called when starting a new lowering pipeline
        or when the mapping is no longer needed.
        """
        if self._value_mapping is not None:
            self._value_mapping.clear()

    # ========================================================================
    # Legacy API (for backward compatibility)
    # ========================================================================

    def get_analysis(self, analysis_type: TypingType, key: Any = None) -> Any:
        """Get a cached analysis result (legacy API).

        Args:
            analysis_type: The type of analysis to retrieve.
            key: Optional key for the analysis (e.g., function name).

        Returns:
            The cached analysis result, or None if not available.
        """
        # For legacy API, use key directly instead of id(operation)
        cache_key = (analysis_type, key)
        return self._cache.get(cache_key)

    def cache_analysis(self, analysis_type: TypingType, result: Any, key: Any = None):
        """Cache an analysis result (legacy API).

        Args:
            analysis_type: The type of analysis.
            result: The analysis result to cache.
            key: Optional key for the analysis.
        """
        cache_key = (analysis_type, key)
        self._cache[cache_key] = result
