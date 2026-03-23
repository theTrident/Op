from typing import Dict, Optional, List
import os
import re
import numpy as np

from .translator import ast_to_ir
from .codegen import CodeGenerator, AgopsBackend, NumpyBackend
from .codegen.numpy_backend import NumpyExecutor, NumpyExecutionResult
from .ir.pass_manager import PassManager
from .transform import (
    CoreDimMaterializePass,
    TensorTypeLoweringPass,
    ImplicitPadDepadLoweringPass,
    SynchronizeLoweringPass,
    LoadStoreLoweringPass,
    VectorOpLoweringPass,
    GemmOpLoweringPass,
    NocCommLoweringPass,
    DMAStrideComputePass,
)

class ASTSource:

    def __init__(self, fn, signature, constants=None) -> None:
        self.fn = fn
        self.name = fn.__name__
        self.signature = signature
        self.constants = constants
        if isinstance(self.signature, str):
            self.signature = {k: v.strip() for k, v in enumerate(self.signature.split(","))}
        if self.constants is None:
            self.constants = dict()

    def make_ir(self):
        return ast_to_ir(self.fn, self)


class CompileResult:
    """Compilation result containing IR and generated code for different backends.

    This class provides access to:
    - IR module (result.ir)
    - AGOPS SHJob (result.job or result.agops)
    - NumPy execution (result.run_numpy(inputs))

    For backward compatibility, this object also proxies SHJob methods,
    so existing code like `job = task.compute(...)` continues to work.
    """

    # Pass pipeline with (pass_instance_factory, short_name) tuples
    # Short names can be used with dump_ir(after_pass='...')
    PASS_PIPELINE = [
        (CoreDimMaterializePass, 'CoreDimMaterialize'),
        (ImplicitPadDepadLoweringPass, 'ImplicitPadDepadLowering'),
        (TensorTypeLoweringPass, 'TensorTypeLowering'),
        (LoadStoreLoweringPass, 'LoadStoreLowering'),
        (VectorOpLoweringPass, 'VectorOpLowering'),
        (GemmOpLoweringPass, 'GemmOpLowering'),
        (NocCommLoweringPass, 'NocCommLowering'),
        (DMAStrideComputePass, 'DMAStrideCompute'),
        (SynchronizeLoweringPass, 'SynchronizeLowering'),
    ]

    def __init__(self, module, name: str):
        self.module = module
        self.name = name
        self._agops_result = None
        self._numpy_result = None
        self._inputs = None
        self._passes_run = False
        self._pass_manager: Optional[PassManager] = None  # Keep reference for IR snapshots
        # IR snapshots captured during pass execution (MLIR-style)
        self._ir_snapshots: Dict[str, str] = {}

    def __getattr__(self, name):
        """Proxy attribute access to SHJob for backward compatibility.

        This allows code like:
            result = task.compute(ta, tb, tc)
            result.run()  # Calls SHJob.run()
        """
        # Avoid infinite recursion for special attributes
        if name.startswith('_'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        # Access _agops_result directly to avoid triggering agops property
        # which could raise AttributeError and cause recursion
        try:
            agops_result = object.__getattribute__(self, '_agops_result')
        except AttributeError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        # Proxy to agops/job if result is available
        if agops_result is not None and hasattr(agops_result, name):
            return getattr(agops_result, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @property
    def ir(self):
        """Get the IR module."""
        return self.module

    def run_passes(self, capture_ir: bool = False):
        """Run all transformation passes on the IR module.

        MLIR-style: The pass pipeline always runs to completion. Use dump_ir()
        with after_pass parameter to get intermediate IR states.

        Pass pipeline:
        1. CoreDimMaterializePass - Eliminate core_parallel, materialize core dims
        2. ImplicitPadDepadLoweringPass - Fix loc/addr for implicit Pad/Depad
        3. TensorTypeLoweringPass - Convert Tensor -> KlTensorType
        4. LoadStoreLoweringPass - Convert Load/Store -> KlRDMA/KlWDMA (also creates KlAddrGenerator)
        5. VectorOpLoweringPass - Convert vector ops -> KlBinaryOp/KlReduce/etc
        6. GemmOpLoweringPass - Convert GemmOp -> KlGemmOp
        7. NocCommLoweringPass - Convert NOC/Core comm -> KlWDMA/KlTDMA
        8. DMAStrideComputePass - Compute src/dst strides for DMA ops
        9. SynchronizeLoweringPass - Convert Synchronize -> KlScalar* ops

        Args:
            capture_ir: If True, capture IR snapshots after ALL passes.
                       Use this when you need to dump IR at multiple stages.
                       For single-pass dumps, dump_ir(after_pass=...) is more efficient.
        """
        if self._passes_run:
            return

        pm = PassManager()

        # Enable IR capture if requested
        if capture_ir:
            pm.enable_ir_capture()  # Capture after all passes

        # Add ALL passes - MLIR-style: pipeline always runs to completion
        for pass_cls, _ in self.PASS_PIPELINE:
            pm.add_pass(pass_cls())

        pm.run(self.module)

        # Store reference for IR snapshot access
        self._pass_manager = pm
        self._ir_snapshots = pm.get_all_ir_snapshots()
        self._passes_run = True

    def _ensure_passes_with_capture(self, pass_names: List[str]):
        """Ensure passes are run with IR capture for specified passes.

        If passes haven't been run yet, runs them with capture enabled.
        If already run without capture, raises an error with guidance.

        Args:
            pass_names: List of pass names to capture (short form).
        """
        if self._passes_run:
            # Already run - check if we have the snapshots
            missing = [name for name in pass_names if name not in self._ir_snapshots]
            if missing:
                raise ValueError(
                    f"IR snapshots for {missing} not captured. "
                    f"To capture IR at specific passes, call run_passes(capture_ir=True) "
                    f"before any other operations, or create a new CompileResult."
                )
            return

        # Not yet run - run with capture for the specific passes
        pm = PassManager()
        pm.enable_ir_capture(pass_names)

        for pass_cls, _ in self.PASS_PIPELINE:
            pm.add_pass(pass_cls())

        pm.run(self.module)

        self._pass_manager = pm
        self._ir_snapshots = pm.get_all_ir_snapshots()
        self._passes_run = True

    def _get_pass_index(self, pass_name: str) -> int:
        """Get the index of a pass in the pipeline by its short name."""
        for i, (_, short_name) in enumerate(self.PASS_PIPELINE):
            if short_name == pass_name:
                return i
        raise ValueError(f"Unknown pass name: {pass_name}. Available passes: {[n for _, n in self.PASS_PIPELINE]}")

    @property
    def agops(self):
        """Get AGOPS backend result - returns SHJob with kernels.

        The returned SHJob contains:
        - KlRDMA kernels for load operations
        - AddKernel (or other compute kernels) for computation
        - KlWDMA kernels for store operations
        - KlTDMA kernels for inter-core communication
        - Synchronization barriers configured
        """
        if self._agops_result is None:
            self.run_passes()
            codegen = CodeGenerator(AgopsBackend())
            self._agops_result = codegen.generate(self.module)
        return self._agops_result
    
    @property
    def job(self):
        """Alias for agops - returns SHJob directly."""
        return self.agops
    
    @property
    def numpy(self):
        """Get NumPy backend result for reference data generation."""
        if self._numpy_result is None:
            codegen = CodeGenerator(NumpyBackend())
            self._numpy_result = codegen.generate(self.module)
        return self._numpy_result
    
    def dump_ir(self, filename: str = None, after_pass: Optional[str] = None):
        """Dump IR to file using IRPrinter.

        By default, this dumps the current module state without triggering passes.
        Use after_pass to capture IR snapshots during pass execution.

        Args:
            filename: Output filename. If None, uses '{func_name}.mlir' or
                      '{func_name}_after_{pass_name}.mlir' if after_pass is specified.
            after_pass: Optional pass name to get IR snapshot after.
                        The IR is captured DURING pass execution (not by stopping early).
                        Use short names like 'TensorTypeLowering' or full names
                        like 'TensorTypeLoweringPass'.

        Returns:
            The filename where IR was written.

        Examples:
            # Dump current IR (does not run passes implicitly)
            result.dump_ir('final.mlir')

            # Dump IR after specific passes (captures during execution)
            result.dump_ir('after_tensor.mlir', after_pass='TensorTypeLowering')

            # Dump multiple stages - efficient: runs passes once, captures all
            result.run_passes(capture_ir=True)  # Enable capture for all passes
            result.dump_ir('01_after_core_dim.mlir', after_pass='CoreDimMaterialize')
            result.dump_ir('02_after_tensor_type.mlir', after_pass='TensorTypeLowering')
            result.dump_ir('03_final.mlir')
        """
        from .ir.printer import IRPrinter

        # Generate default filename
        if filename is None:
            if after_pass:
                pass_name = after_pass.replace('Pass', '')
                filename = f"{self.name}_after_{pass_name}.mlir"
            else:
                filename = f"{self.name}.mlir"

        # Get IR content
        if after_pass:
            # Normalize pass name
            short_name = after_pass.replace('Pass', '')

            # Ensure passes are run with capture
            self._ensure_passes_with_capture([short_name])

            # Get snapshot
            ir_content = self._ir_snapshots.get(short_name)
            if ir_content is None:
                available = list(self._ir_snapshots.keys())
                raise ValueError(
                    f"IR snapshot for '{after_pass}' not found. "
                    f"Available snapshots: {available}"
                )
        else:
            # Dump current IR state without implicitly running passes.
            # - For backend="ir": dumps High-IR (pre-pass) unless user ran passes explicitly.
            # - For backend!="ir": passes are typically already run during compile().
            printer = IRPrinter()
            ir_content = printer.print(self.module)

        with open(filename, 'w') as f:
            f.write(ir_content)
        return filename
    
    def dump_numpy(self, filename: str = None):
        """Dump NumPy reference code to file."""
        if filename is None:
            filename = f"{self.name}_numpy.py"
        with open(filename, 'w') as f:
            f.write(str(self.numpy))
        return filename

    def dump_numpy_script(self, filename: str = None, output_mode: str = "per_tile") -> str:
        """Generate standalone NumPy script file.

        This method generates a completely independent Python script that:
        - Only requires NumPy (no nnrt-l dependencies)
        - Contains the same scheduling logic as AGOPS backend
        - Reads inputs from bin files and writes outputs to bin files
        - Can be executed directly: python {filename} --input-dir ./inputs --output-dir ./outputs

        Args:
            filename: Output filename (default: {func_name}_numpy.py)
            output_mode: Default output mode for generated script ("per_tile" or "merged")

        Returns:
            Path to generated file

        Example:
            >>> result = task.compute(ta, tb, tc)
            >>> result.dump_numpy_script('add_numpy.py')
            >>> # Then run: python add_numpy.py --input-dir ./inputs --output-dir ./outputs
        """
        from .codegen.numpy_codegen import NumpyScriptGenerator

        if filename is None:
            filename = f"{self.name}_numpy.py"

        generator = NumpyScriptGenerator(output_mode=output_mode)
        code = generator.generate(self.module)

        with open(filename, 'w') as f:
            f.write(code)

        return filename


def compile(src, backend: str = "all", dump_ir: bool = True) -> 'CompileResult':
    """Compile NNRT-L source to target backend.

    Args:
        src: ASTSource object containing the function to compile.
        backend: Target backend - "ir" (IR only), "agops", "numpy", or "all" (default).
        dump_ir: Whether to dump IR to file (default True).

    Returns:
        CompileResult: Contains IR module and backend-specific results.

        For AGOPS backend (result.agops or result.job):
        - Returns SHJob instance with kernels already added via job._fn()
        - Contains KlRDMA, AddKernel, KlWDMA with barriers configured
        - Ready for further processing or execution

        For NumPy backend:
        - Use result.run_numpy(inputs) to execute with input data
        - Returns NumpyExecutionResult with per-tile outputs
        - Use save_to_bin() to save each tile's output as {tile_id}.bin

    Note:
        When backend="ir", passes are NOT run eagerly. This keeps module in
        pre-pass High-IR unless you explicitly call run_passes() or dump_ir(after_pass=...).
        When backend is "agops" or "all", passes are run as part of code generation.
    """
    # Generate IR from AST
    module = src.make_ir()

    # Create compile result
    result = CompileResult(module, src.name)

    # For "ir" backend, don't run passes eagerly.
    # Users can explicitly run passes() or use dump_ir(after_pass=...) when needed.
    if backend != "ir":
        # Run transformation passes for code generation backends
        result.run_passes()

    # Eagerly generate requested backend(s)
    # "ir" backend means only generate IR, no code generation
    if backend in ("agops", "all"):
        _ = result.agops  # Trigger codegen, returns SHJob

    return result
