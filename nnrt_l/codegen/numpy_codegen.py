"""NumPy Script Generator for NNRT-L Code Generation.

This backend generates standalone NumPy Python scripts that can be executed
independently to produce reference data for validation against hardware execution.

Key differences from NumpyBackend:
- NumpyBackend: Direct executor (runs NumPy operations during IR traversal)
- NumpyScriptGenerator: Code generator (produces Python source code string)

The generated scripts:
- Are completely standalone (only require NumPy)
- Include the same scheduling logic as AGOPS backend (tile/core parallel, tiling loops)
- Read inputs from bin files and write outputs to bin files
- Support both per-tile and merged output modes
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from .base import CodeGenBackend
from ..ir.node import (
    Module, Func, Parallel, Load, Store, Add, For, If, Yield,
    Reduce, PowReduce, Reshape, Subview, Transpose, Synchronize,
    Pad, Depad, CoreMerge, CoreBroadcast, NocGather, NocBroadcast,
    MulsAddsRsqrt, MulMul, MakeTensorView, CoreSplit
)
from ..ir.noc import GetTileId, GetCoreId, GetTileNum, GetCoreNum


# ============================================================================
# Data Classes
# ============================================================================


@dataclass
class TensorVarInfo:
    """Information about a tensor variable in generated code."""
    var_name: str  # Python variable name
    shape: tuple
    dtype: str
    base_tensor_name: str
    is_subview: bool = False
    subview_offset: Any = None
    subview_sizes: Any = None
    subview_dim: Optional[int] = None  # The dimension with dynamic offset
    tile_axis: Optional[int] = None
    core_axis: Optional[int] = None


@dataclass
class ParallelCodeGenContext:
    """Context for parallel code generation."""
    level: str  # "tile" or "core"
    num: int
    axes: List[int]
    block_arg_mapping: Dict[str, str] = field(default_factory=dict)


# ============================================================================
# Code Generation Context
# ============================================================================


class NumpyScriptGenContext:
    """Context for tracking code generation state."""

    def __init__(self):
        # Code output
        self.code_lines: List[str] = []
        self.indent_level: int = 0

        # Variable tracking
        self.tensor_vars: Dict[str, TensorVarInfo] = {}  # SSA name -> TensorVarInfo
        self.var_counter: int = 0

        # Parallel context
        self.parallel_stack: List[ParallelCodeGenContext] = []
        self.loop_vars: Dict[str, str] = {}  # IR var name -> Python var name

        # Function info
        self.func_name: str = ""
        self.arg_names: List[str] = []  # '0', '1', '2', ...
        self.arg_shapes: Dict[str, tuple] = {}  # arg name -> full shape
        self.output_arg_idx: int = -1

        # Hardware config
        self.tile_num: int = 52
        self.core_num: int = 4

        # Track if we're inside tile loop
        self.in_tile_loop: bool = False
        self.in_core_reshape: bool = False


# ============================================================================
# NumPy Script Generator
# ============================================================================


class NumpyScriptGenerator(CodeGenBackend):
    """Generates standalone NumPy Python scripts from NNRT-L IR.

    Usage:
        generator = NumpyScriptGenerator()
        code = generator.generate(module)
        with open('output.py', 'w') as f:
            f.write(code)

        # Then run: python output.py --input-dir ./inputs --output-dir ./outputs
    """

    def __init__(self, output_mode: str = "per_tile"):
        """Initialize the generator.

        Args:
            output_mode: "per_tile" or "merged" (default output mode)
        """
        super().__init__()
        self.ctx = NumpyScriptGenContext()
        self.output_mode = output_mode

    def generate(self, module: Module) -> str:
        """Generate complete Python script from IR module.

        Args:
            module: IR Module to generate code from

        Returns:
            Complete Python script as string
        """
        self.ctx = NumpyScriptGenContext()  # Reset context

        # Generate script sections
        self._emit_header()
        self._emit_constants()
        self._emit_io_functions()

        # Generate compute function from IR
        self.dispatch(module)

        # Generate main function
        self._emit_main()

        return "\n".join(self.ctx.code_lines)

    # ========================================================================
    # Code Emission Helpers
    # ========================================================================

    def _emit(self, line: str = ""):
        """Emit a line with current indentation."""
        if line:
            indent = "    " * self.ctx.indent_level
            self.ctx.code_lines.append(f"{indent}{line}")
        else:
            self.ctx.code_lines.append("")

    def _emit_raw(self, line: str):
        """Emit a line without indentation."""
        self.ctx.code_lines.append(line)

    def _indent(self):
        """Increase indentation level."""
        self.ctx.indent_level += 1

    def _dedent(self):
        """Decrease indentation level."""
        self.ctx.indent_level -= 1

    def _new_var(self, prefix: str = "v") -> str:
        """Generate a unique Python variable name."""
        self.ctx.var_counter += 1
        return f"{prefix}_{self.ctx.var_counter}"

    def _format_shape(self, shape) -> str:
        """Format shape tuple for code generation."""
        if isinstance(shape, (list, tuple)):
            formatted = []
            for s in shape:
                formatted.append(self._expr_to_code(s))
            return f"({', '.join(formatted)}{',' if len(shape) == 1 else ''})"
        return self._expr_to_code(shape)

    def _get_numpy_dtype(self, dtype) -> str:
        """Convert IR dtype to numpy dtype string."""
        dtype_map = {
            'fp16': 'float16',
            'fp32': 'float32',
            'int8': 'int8',
            'int16': 'int16',
            'int32': 'int32',
        }
        if dtype is None:
            return 'float16'
        if isinstance(dtype, str):
            return dtype_map.get(dtype, 'float16')
        return 'float16'

    def _expr_to_code(self, expr, depth: int = 0) -> str:
        """Convert IR expression to Python code string."""
        # Prevent infinite recursion
        if depth > 100:
            return str(expr) if expr is not None else "0"

        if expr is None:
            return "0"
        if isinstance(expr, int):
            return str(expr)
        if isinstance(expr, float):
            return str(expr)
        if isinstance(expr, (bool,)):
            return str(expr)
        if isinstance(expr, str):
            return expr

        # Handle constexpr (has value attribute but not lop - not an Expr)
        if hasattr(expr, 'value') and not hasattr(expr, 'lop') and not hasattr(expr, 'label'):
            val = expr.value
            if isinstance(val, (int, float, bool)):
                return str(val)
            return self._expr_to_code(val, depth + 1)

        # Handle BracketExpr first: has expr_list attribute (wraps Expr)
        if hasattr(expr, 'expr_list'):
            return self._expr_to_code(expr.expr_list, depth + 1)

        # Handle Expr: has lop, rop, op attributes
        if hasattr(expr, 'lop') and hasattr(expr, 'rop') and hasattr(expr, 'op'):
            lop = expr.lop
            rop = expr.rop
            # Avoid infinite recursion if lop/rop point back to expr (Var extends Expr)
            if lop is expr or rop is expr:
                # This is likely a Var - check for label first
                if hasattr(expr, 'label'):
                    var_name = str(expr.label)
                    if var_name in self.ctx.loop_vars:
                        return self.ctx.loop_vars[var_name]
                    if var_name in self.ctx.tensor_vars:
                        return self.ctx.tensor_vars[var_name].var_name
                    return var_name
                # Fall back to string representation
                expr_str = str(expr)
                if expr_str.startswith('%'):
                    return expr_str[1:]
                return expr_str
            lhs = self._expr_to_code(lop, depth + 1)
            rhs = self._expr_to_code(rop, depth + 1)
            op = expr.op
            # Convert division operator to Python integer division
            if op == '/':
                op = '//'
            return f"({lhs} {op} {rhs})"

        # Handle IR Value type (has name attribute - SSA name)
        if hasattr(expr, 'name') and hasattr(expr, 'type') and not hasattr(expr, 'label'):
            var_name = expr.name
            # Check tensor_vars for SSA values like tile_id (lid -> tile_id)
            if var_name in self.ctx.tensor_vars:
                return self.ctx.tensor_vars[var_name].var_name
            return var_name

        # Handle Var type (has label attribute - symbolic variable like 'm')
        if hasattr(expr, 'label'):
            var_name = str(expr.label)
            # Check loop variables first
            if var_name in self.ctx.loop_vars:
                return self.ctx.loop_vars[var_name]
            # Check tensor_vars for SSA values like tile_id
            if var_name in self.ctx.tensor_vars:
                return self.ctx.tensor_vars[var_name].var_name
            # Return the variable name (symbolic variable like 'm')
            return var_name

        # Handle list of expressions (e.g., offsets/sizes in subview)
        if isinstance(expr, (list, tuple)):
            return self._expr_to_code(expr[0], depth + 1) if expr else "0"

        # Try string conversion as last resort
        expr_str = str(expr)
        # Remove MLIR-style % prefix from variable names
        if expr_str.startswith('%'):
            return expr_str[1:]
        return expr_str if expr_str else "0"

    def _get_var_name(self, ssa_name: str) -> str:
        """Get Python variable name for SSA name."""
        if ssa_name in self.ctx.tensor_vars:
            return self.ctx.tensor_vars[ssa_name].var_name
        return f"var_{ssa_name}"

    # ========================================================================
    # Template Generation
    # ========================================================================

    def _emit_header(self):
        """Emit script header with imports and docstring."""
        self._emit_raw('#!/usr/bin/env python3')
        self._emit_raw('"""')
        self._emit_raw(f'Auto-generated NumPy reference implementation.')
        self._emit_raw('')
        self._emit_raw('This script reads input bin files and produces output bin files')
        self._emit_raw('for validation against hardware execution.')
        self._emit_raw('')
        self._emit_raw('Usage:')
        self._emit_raw('    python {script_name} --input-dir ./inputs --output-dir ./outputs')
        self._emit_raw('"""')
        self._emit_raw('')
        self._emit_raw('import argparse')
        self._emit_raw('import os')
        self._emit_raw('import re')
        self._emit_raw('import numpy as np')
        self._emit_raw('from typing import Dict')
        self._emit_raw('')

    def _emit_constants(self):
        """Emit constants section."""
        self._emit_raw('')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('# Constants')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('')
        self._emit_raw(f'NUM_TILES = {self.ctx.tile_num}')
        self._emit_raw(f'NUM_CORES = {self.ctx.core_num}')
        self._emit_raw('')

    def _emit_io_functions(self):
        """Emit I/O helper functions."""
        self._emit_raw('')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('# I/O Functions')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('')

        # Load function
        self._emit_raw('def load_tile_inputs(input_dir: str, dtype: str = "float16") -> Dict[int, Dict[str, np.ndarray]]:')
        self._emit_raw('    """Load inputs from bin files.')
        self._emit_raw('')
        self._emit_raw('    File naming: input_{arg_idx}_tile_{tile_id}.bin')
        self._emit_raw('')
        self._emit_raw('    Returns:')
        self._emit_raw('        Dict[tile_id, Dict[arg_name, np.ndarray]]')
        self._emit_raw('    """')
        self._emit_raw('    tile_inputs = {}')
        self._emit_raw('    pattern = re.compile(r"input_(\\d+)_tile_(\\d+)\\.bin")')
        self._emit_raw('')
        self._emit_raw('    for filename in os.listdir(input_dir):')
        self._emit_raw('        match = pattern.match(filename)')
        self._emit_raw('        if not match:')
        self._emit_raw('            continue')
        self._emit_raw('')
        self._emit_raw('        arg_idx = match.group(1)')
        self._emit_raw('        tile_id = int(match.group(2))')
        self._emit_raw('')
        self._emit_raw('        filepath = os.path.join(input_dir, filename)')
        self._emit_raw('        data = np.fromfile(filepath, dtype=dtype)')
        self._emit_raw('')
        self._emit_raw('        if tile_id not in tile_inputs:')
        self._emit_raw('            tile_inputs[tile_id] = {}')
        self._emit_raw('        tile_inputs[tile_id][arg_idx] = data')
        self._emit_raw('')
        self._emit_raw('    return tile_inputs')
        self._emit_raw('')

        # Save function
        self._emit_raw('')
        self._emit_raw('def save_tile_outputs(outputs: Dict[int, np.ndarray], output_dir: str, mode: str = "per_tile"):')
        self._emit_raw('    """Save outputs to bin files.')
        self._emit_raw('')
        self._emit_raw('    Args:')
        self._emit_raw('        outputs: Dict[tile_id, np.ndarray]')
        self._emit_raw('        output_dir: Output directory')
        self._emit_raw('        mode: "per_tile" (separate files) or "merged" (single file)')
        self._emit_raw('    """')
        self._emit_raw('    os.makedirs(output_dir, exist_ok=True)')
        self._emit_raw('')
        self._emit_raw('    if mode == "per_tile":')
        self._emit_raw('        for tile_id, data in outputs.items():')
        self._emit_raw('            filepath = os.path.join(output_dir, f"{tile_id}.bin")')
        self._emit_raw('            data.tofile(filepath)')
        self._emit_raw('    else:  # merged')
        self._emit_raw('        sorted_data = [outputs[tid] for tid in sorted(outputs.keys())]')
        self._emit_raw('        merged = np.concatenate(sorted_data, axis=0)')
        self._emit_raw('        filepath = os.path.join(output_dir, "output.bin")')
        self._emit_raw('        merged.tofile(filepath)')
        self._emit_raw('')

    def _emit_main(self):
        """Emit main function."""
        self._emit_raw('')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('# Main Entry Point')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('')
        self._emit_raw('')
        self._emit_raw('if __name__ == "__main__":')
        self._emit_raw('    parser = argparse.ArgumentParser(description="NumPy reference implementation")')
        self._emit_raw('    parser.add_argument("--input-dir", type=str, default="./inputs",')
        self._emit_raw('                        help="Directory containing input bin files")')
        self._emit_raw('    parser.add_argument("--output-dir", type=str, default="./outputs",')
        self._emit_raw('                        help="Directory to save output bin files")')
        self._emit_raw('    parser.add_argument("--dtype", type=str, default="float16",')
        self._emit_raw('                        help="Data type for bin files")')
        self._emit_raw(f'    parser.add_argument("--output-mode", type=str, default="{self.output_mode}",')
        self._emit_raw('                        choices=["per_tile", "merged"],')
        self._emit_raw('                        help="Output mode: per_tile or merged")')
        self._emit_raw('')
        self._emit_raw('    args = parser.parse_args()')
        self._emit_raw('')
        self._emit_raw('    # Load inputs')
        self._emit_raw('    print(f"Loading inputs from {args.input_dir}...")')
        self._emit_raw('    tile_inputs = load_tile_inputs(args.input_dir, args.dtype)')
        self._emit_raw('    print(f"Loaded {len(tile_inputs)} tiles")')
        self._emit_raw('')
        self._emit_raw('    # Compute')
        self._emit_raw('    print("Computing...")')
        self._emit_raw('    outputs = compute(tile_inputs)')
        self._emit_raw('')
        self._emit_raw('    # Save outputs')
        self._emit_raw('    print(f"Saving outputs to {args.output_dir}...")')
        self._emit_raw('    save_tile_outputs(outputs, args.output_dir, args.output_mode)')
        self._emit_raw('    print("Done!")')

    # ========================================================================
    # IR Visitor Methods
    # ========================================================================

    def visit_module(self, node: Module) -> str:
        """Visit module - process all functions."""
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        return "\n".join(self.ctx.code_lines)

    def visit_func(self, node: Func) -> Any:
        """Visit function - generate compute function."""
        self.ctx.func_name = node.name

        # Extract argument information
        for i, arg_value in enumerate(node.arg_values):
            arg_name = arg_value.name
            shape = tuple(arg_value.type.shape)
            dtype = self._get_numpy_dtype(getattr(arg_value.type, 'dtype', None))

            self.ctx.arg_names.append(arg_name)
            self.ctx.arg_shapes[arg_name] = shape

            # Register tensor info
            self.ctx.tensor_vars[arg_name] = TensorVarInfo(
                var_name=f"arg_{arg_name}",
                shape=shape,
                dtype=dtype,
                base_tensor_name=arg_name
            )

            # Last argument is typically output
            if i == len(node.arg_values) - 1:
                self.ctx.output_arg_idx = i

        # Emit compute function header
        self._emit_raw('')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('# Compute Function')
        self._emit_raw('# ' + '=' * 76)
        self._emit_raw('')
        self._emit_raw('')
        self._emit('def compute(tile_inputs: Dict[int, Dict[str, np.ndarray]]) -> Dict[int, np.ndarray]:')
        self._indent()
        self._emit('"""Execute computation for all tiles.')
        self._emit('')
        self._emit('Args:')
        self._emit('    tile_inputs: Per-tile input data from bin files')
        self._emit('')
        self._emit('Returns:')
        self._emit('    Per-tile output data')
        self._emit('"""')
        self._emit('outputs = {}')
        self._emit('')

        # Process function body
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        # Return outputs
        self._emit('')
        self._emit('return outputs')
        self._dedent()

    def visit_parallel(self, node: Parallel) -> Any:
        """Visit parallel - generate tile loop or core reshape."""
        axes = node.parallel_axis if isinstance(node.parallel_axis, list) else [node.parallel_axis]
        tensors = node.operands if isinstance(node.operands, list) else [node.operands]

        # Create parallel context
        ctx = ParallelCodeGenContext(
            level=node.level,
            num=node.num,
            axes=axes,
            block_arg_mapping={}
        )

        if node.level == "tile":
            self.ctx.tile_num = node.num
            self.ctx.in_tile_loop = True

            # Generate tile loop
            self._emit('for tile_id in sorted(tile_inputs.keys()):')
            self._indent()

            # Generate input loading for this tile
            for i, block_arg in enumerate(node.block_args):
                src_tensor = tensors[i]
                axis = axes[i] if i < len(axes) else axes[0]
                src_name = src_tensor.name

                # Get source info
                src_info = self.ctx.tensor_vars.get(src_name)
                tile_shape = tuple(block_arg.type.shape)
                dtype = src_info.dtype if src_info else 'float16'

                # Generate variable name
                var_name = self._new_var(f"tile_{block_arg.name}")

                # Map block argument to source for tracking
                ctx.block_arg_mapping[block_arg.name] = src_name

                # Register the block arg tensor
                self.ctx.tensor_vars[block_arg.name] = TensorVarInfo(
                    var_name=var_name,
                    shape=tile_shape,
                    dtype=dtype,
                    base_tensor_name=src_info.base_tensor_name if src_info else src_name,
                    tile_axis=axis
                )

                # Generate code to load tile input
                # Use the base tensor name (which is the arg index like '0', '1', '2')
                base_name = src_info.base_tensor_name if src_info else src_name
                self._emit(f'{var_name} = tile_inputs[tile_id]["{base_name}"].copy()')

                # Reshape if needed
                if tile_shape:
                    self._emit(f'{var_name} = {var_name}.reshape({self._format_shape(tile_shape)})')

            self._emit('')

        elif node.level == "core":
            self.ctx.core_num = node.num
            self.ctx.in_core_reshape = True

            # For core parallel, generate reshape to add core dimension
            for i, block_arg in enumerate(node.block_args):
                src_tensor = tensors[i]
                axis = axes[i] if i < len(axes) else axes[0]
                src_name = src_tensor.name

                src_info = self.ctx.tensor_vars.get(src_name)
                src_var = src_info.var_name if src_info else f"var_{src_name}"

                tile_shape = tuple(block_arg.type.shape)
                dtype = src_info.dtype if src_info else 'float16'

                var_name = self._new_var(f"core_{block_arg.name}")
                ctx.block_arg_mapping[block_arg.name] = src_name

                self.ctx.tensor_vars[block_arg.name] = TensorVarInfo(
                    var_name=var_name,
                    shape=tile_shape,
                    dtype=dtype,
                    base_tensor_name=src_info.base_tensor_name if src_info else src_name,
                    core_axis=axis
                )

                # Reshape to core view
                self._emit(f'{var_name} = {src_var}.reshape({self._format_shape(tile_shape)})')

        self.ctx.parallel_stack.append(ctx)

        # Process body
        for region in node.body:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        self.ctx.parallel_stack.pop()

        if node.level == "tile":
            # Add output assignment at the end of tile loop
            # Find the output variable (last argument typically)
            output_block_arg = node.block_args[-1] if node.block_args else None
            if output_block_arg:
                output_info = self.ctx.tensor_vars.get(output_block_arg.name)
                if output_info:
                    self._emit(f'outputs[tile_id] = {output_info.var_name}.flatten()')

            self._dedent()
            self.ctx.in_tile_loop = False
        elif node.level == "core":
            self.ctx.in_core_reshape = False

    def visit_for(self, node: For) -> Any:
        """Visit for loop - generate Python for loop."""
        lb = self._expr_to_code(node.lb)
        ub = self._expr_to_code(node.ub)
        step = self._expr_to_code(node.step)

        ir_var_name = node.iv_name
        py_var_name = self._new_var("i")
        self.ctx.loop_vars[ir_var_name] = py_var_name

        self._emit(f'for {py_var_name} in range({lb}, {ub}, {step}):')
        self._indent()

        # Process loop body
        for region in node.body:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        self._dedent()

        # Remove loop variable
        del self.ctx.loop_vars[ir_var_name]

    def visit_if(self, node: If) -> Any:
        """Visit if - generate Python if statement."""
        cond = self._expr_to_code(node.condition)

        self._emit(f'if {cond}:')
        self._indent()

        for block in node.then_region.blocks:
            for stmt in block.stmts:
                self.dispatch(stmt)

        self._dedent()

        if node.has_else():
            self._emit('else:')
            self._indent()
            for block in node.else_region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)
            self._dedent()

    def visit_subview(self, node: Subview) -> Any:
        """Visit subview - generate array slicing."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        # Evaluate offsets and sizes
        offsets = [self._expr_to_code(o) for o in node.offsets]
        sizes = [self._expr_to_code(s) for s in node.sizes]

        result_var = self._new_var("subview")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        # Find the first non-zero/dynamic offset (typically the loop variable)
        dynamic_dim_idx = None
        for i, off in enumerate(offsets):
            if off != "0":  # Found a non-zero offset - this is the slicing dimension
                dynamic_dim_idx = i
                break

        # Store the actual offset expression for store operations
        actual_offset_expr = node.offsets[dynamic_dim_idx] if dynamic_dim_idx is not None else (
            node.offsets[-1] if len(node.offsets) > 1 else (node.offsets[0] if node.offsets else 0)
        )

        # Register result
        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            is_subview=True,
            subview_offset=actual_offset_expr,
            subview_sizes=sizes,
            subview_dim=dynamic_dim_idx
        )

        # Generate proper multidimensional slicing
        # Build slice expression for each dimension
        slice_parts = []
        for i, (off, sz) in enumerate(zip(offsets, sizes)):
            if off == "0":
                slice_parts.append(":")  # Full slice
            else:
                slice_parts.append(f"{off}:{off} + {sz}")

        slice_expr = ", ".join(slice_parts)
        self._emit(f'{result_var} = {src_var}[{slice_expr}]')

    def visit_load(self, node: Load) -> Any:
        """Visit load - generate copy operation (L2 load simulation)."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("l2")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        # Register result
        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        # Generate load (copy) code
        self._emit(f'{result_var} = {src_var}.copy()  # Load to L2')

    def visit_store(self, node: Store) -> Any:
        """Visit store - generate write-back code."""
        src_name = node.operands[0].name
        dst_name = node.operands[1].name

        src_info = self.ctx.tensor_vars.get(src_name)
        dst_info = self.ctx.tensor_vars.get(dst_name)

        src_var = src_info.var_name if src_info else f"var_{src_name}"

        # Handle subview destination (tiling case)
        if dst_info and dst_info.is_subview:
            # Find the base tensor to write to
            base_name = dst_info.base_tensor_name

            # Find the output block arg
            output_var = None
            for ctx in reversed(self.ctx.parallel_stack):
                for block_arg_name, src_tensor_name in ctx.block_arg_mapping.items():
                    block_info = self.ctx.tensor_vars.get(block_arg_name)
                    if block_info and block_info.base_tensor_name == base_name:
                        output_var = block_info.var_name
                        break
                if output_var:
                    break

            if output_var is None:
                output_var = dst_info.var_name

            # Generate slice assignment using proper multidimensional slicing
            offset = self._expr_to_code(dst_info.subview_offset)
            sizes = dst_info.subview_sizes if dst_info.subview_sizes else []

            # Build slice expression for each dimension
            slice_parts = []
            for i, sz in enumerate(sizes):
                if dst_info.subview_dim is not None and i == dst_info.subview_dim:
                    slice_parts.append(f"{offset}:{offset} + {sz}")
                else:
                    slice_parts.append(":")

            slice_expr = ", ".join(slice_parts) if slice_parts else "..."
            self._emit(f'{output_var}[{slice_expr}] = {src_var}')

            # Store output for this tile (only after for loop completes, but emit here for simplicity)
            # The last iteration will have the final result
        else:
            # Direct store
            dst_var = dst_info.var_name if dst_info else f"var_{dst_name}"

            # Find the output block arg
            base_name = dst_info.base_tensor_name if dst_info else dst_name
            output_var = None
            for ctx in reversed(self.ctx.parallel_stack):
                for block_arg_name, src_tensor_name in ctx.block_arg_mapping.items():
                    block_info = self.ctx.tensor_vars.get(block_arg_name)
                    if block_info and block_info.base_tensor_name == base_name:
                        output_var = block_info.var_name
                        break
                if output_var:
                    break

            if output_var:
                self._emit(f'{output_var}[...] = {src_var}')
                self._emit(f'outputs[tile_id] = {output_var}.flatten()')
            else:
                self._emit(f'{dst_var}[...] = {src_var}')
                self._emit(f'outputs[tile_id] = {src_var}.flatten()')

    def visit_add(self, node: Add) -> Any:
        """Visit add - generate np.add."""
        a_name = node.operands[0].name
        b_name = node.operands[1].name

        a_info = self.ctx.tensor_vars.get(a_name)
        b_info = self.ctx.tensor_vars.get(b_name)

        a_var = a_info.var_name if a_info else f"var_{a_name}"
        b_var = b_info.var_name if b_info else f"var_{b_name}"

        result_var = self._new_var("add")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=a_info.dtype if a_info else 'float16',
            base_tensor_name=a_info.base_tensor_name if a_info else a_name
        )

        self._emit(f'{result_var} = np.add({a_var}, {b_var})')

    def visit_reduce(self, node: Reduce) -> Any:
        """Visit reduce - generate np.sum."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("reduce")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        axis = node.axis[0] if isinstance(node.axis, list) else node.axis
        keepdims = "True" if node.keep_axis else "False"

        self._emit(f'{result_var} = np.sum({src_var}, axis={axis}, keepdims={keepdims})')

    def visit_pow_reduce(self, node: PowReduce) -> Any:
        """Visit pow_reduce - generate np.sum(np.square(...))."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("pow_reduce")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        axis = node.axis[0] if isinstance(node.axis, list) else node.axis
        keepdims = "True" if node.keep_axis else "False"

        self._emit(f'{result_var} = np.sum(np.square({src_var}), axis={axis}, keepdims={keepdims})')

    def visit_reshape(self, node: Reshape) -> Any:
        """Visit reshape - generate array.reshape()."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        new_shape = tuple(node.new_shape)
        result_var = self._new_var("reshape")

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=new_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        # Only emit code if inside tile loop
        # Before tile loop, reshape is handled by loading from tile_inputs with proper shape
        if self.ctx.in_tile_loop:
            self._emit(f'{result_var} = {src_var}.reshape({self._format_shape(new_shape)})')

    def visit_transpose(self, node: Transpose) -> Any:
        """Visit transpose - generate np.transpose()."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("transpose")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        # Convert orders to plain integers
        orders = []
        for o in node.orders:
            if isinstance(o, int):
                orders.append(o)
            elif hasattr(o, 'value'):
                orders.append(o.value)
            else:
                orders.append(int(str(o).replace('constexpr[', '').replace(']', '')))
        orders = tuple(orders)
        self._emit(f'{result_var} = np.transpose({src_var}, {orders})')

    def visit_pad(self, node: Pad) -> Any:
        """Visit pad - generate np.pad()."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("pad")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        axis = node.axis
        dst_len = node.dst_len

        # Generate pad code
        self._emit(f'_pad_widths = [(0, 0)] * len({src_var}.shape)')
        self._emit(f'_pad_widths[{axis}] = (0, {dst_len} - {src_var}.shape[{axis}])')
        self._emit(f'{result_var} = np.pad({src_var}, _pad_widths, mode="constant", constant_values=0)')

    def visit_depad(self, node: Depad) -> Any:
        """Visit depad - generate array slicing to remove padding."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("depad")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        axis = node.axis
        dst_len = node.dst_len

        # Generate slicing to remove padding
        self._emit(f'_slices = [slice(None)] * len({src_var}.shape)')
        self._emit(f'_slices[{axis}] = slice(0, {dst_len})')
        self._emit(f'{result_var} = {src_var}[tuple(_slices)]')

    def visit_core_merge(self, node: CoreMerge) -> Any:
        """Visit core_merge - generate merge simulation."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("core_merge")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        axis = node.axis
        self._emit(f'{result_var} = np.expand_dims({src_var}, axis={axis})')
        self._emit(f'{result_var} = np.repeat({result_var}, NUM_CORES, axis={axis})')

    def visit_core_broadcast(self, node: CoreBroadcast) -> Any:
        """Visit core_broadcast - generate copy (no-op in serial)."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("core_broadcast")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        self._emit(f'{result_var} = {src_var}.copy()  # Core broadcast')

    def visit_noc_gather(self, node: NocGather) -> Any:
        """Visit noc_gather - generate copy (simulated)."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("noc_gather")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        self._emit(f'{result_var} = {src_var}.copy()  # NOC gather (simulated)')

    def visit_noc_broadcast(self, node: NocBroadcast) -> Any:
        """Visit noc_broadcast - generate copy (simulated)."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("noc_broadcast")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        self._emit(f'{result_var} = {src_var}.copy()  # NOC broadcast (simulated)')

    def visit_muls_adds_rsqrt(self, node: MulsAddsRsqrt) -> Any:
        """Visit muls_adds_rsqrt - generate rsqrt(x/n + eps)."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("rsqrt")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        mean_value = self._expr_to_code(node.operands[1]) if len(node.operands) > 1 else "1"
        eps = node.eps

        self._emit(f'{result_var} = 1.0 / np.sqrt({src_var} / {mean_value} + {eps})')
        self._emit(f'{result_var} = {result_var}.astype({src_var}.dtype)')

    def visit_mul_mul(self, node: MulMul) -> Any:
        """Visit mul_mul - generate a * b * c."""
        a_name = node.operands[0].name
        b_name = node.operands[1].name
        c_name = node.operands[2].name

        a_info = self.ctx.tensor_vars.get(a_name)
        b_info = self.ctx.tensor_vars.get(b_name)
        c_info = self.ctx.tensor_vars.get(c_name)

        a_var = a_info.var_name if a_info else f"var_{a_name}"
        b_var = b_info.var_name if b_info else f"var_{b_name}"
        c_var = c_info.var_name if c_info else f"var_{c_name}"

        result_var = self._new_var("mul_mul")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=a_info.dtype if a_info else 'float16',
            base_tensor_name=a_info.base_tensor_name if a_info else a_name
        )

        self._emit(f'{result_var} = {a_var} * {b_var} * {c_var}')
        self._emit(f'{result_var} = {result_var}.astype({a_var}.dtype)')

    def visit_make_tensor_view(self, node: MakeTensorView) -> Any:
        """Visit make_tensor_view - generate tensor view creation."""
        shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()
        dtype = self._get_numpy_dtype(getattr(node.res.type, 'dtype', None) if hasattr(node.res, 'type') else None)

        result_var = self._new_var("tensor_view")

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=shape,
            dtype=dtype,
            base_tensor_name=node.res.name
        )

        self._emit(f'{result_var} = np.zeros({self._format_shape(shape)}, dtype="{dtype}")')

    def visit_core_split(self, node: CoreSplit) -> Any:
        """Visit core_split - generate reshape to materialize core dimension.

        CoreSplit splits a dimension to separate core dimension from local data.
        Example: tensor<(m/16)x8x16x16> -> tensor<4x(m/16)x2x16x16>
        """
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_vars.get(src_name)
        src_var = src_info.var_name if src_info else f"var_{src_name}"

        result_var = self._new_var("core_split")
        result_shape = tuple(node.res.type.shape) if hasattr(node.res, 'type') else ()

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=result_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        # CoreSplit is essentially a reshape that separates the core dimension
        self._emit(f'{result_var} = {src_var}.reshape({self._format_shape(result_shape)})')

    def visit_synchronize(self, node: Synchronize) -> Any:
        """Visit synchronize - generate comment (no-op in serial NumPy)."""
        self._emit('# Synchronize barrier (no-op in NumPy)')

    def visit_yield(self, node: Yield) -> Any:
        """Visit yield - no-op."""
        pass

    def visit_get_tile_id(self, node: GetTileId) -> Any:
        """Visit get_tile_id - generate tile_id reference."""
        result_var = "tile_id"

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=(),
            dtype='int32',
            base_tensor_name=node.res.name
        )

    def visit_get_core_id(self, node: GetCoreId) -> Any:
        """Visit get_core_id - generate constant 0 (serial execution)."""
        result_var = self._new_var("core_id")

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=(),
            dtype='int32',
            base_tensor_name=node.res.name
        )

        self._emit(f'{result_var} = 0  # Core ID (serial execution)')

    def visit_get_tile_num(self, node: GetTileNum) -> Any:
        """Visit get_tile_num - generate NUM_TILES constant."""
        result_var = "NUM_TILES"

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=(),
            dtype='int32',
            base_tensor_name=node.res.name
        )

    def visit_get_core_num(self, node: GetCoreNum) -> Any:
        """Visit get_core_num - generate NUM_CORES constant."""
        result_var = "NUM_CORES"

        self.ctx.tensor_vars[node.res.name] = TensorVarInfo(
            var_name=result_var,
            shape=(),
            dtype='int32',
            base_tensor_name=node.res.name
        )
