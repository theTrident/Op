"""NumPy Backend for NNRT-L Code Generation.

This backend generates NumPy code for reference data generation and validation.
It follows the same scheduling semantics as the AGOPS hardware backend:
- Explicit tile-level iteration
- L2 buffer simulation per tile
- Per-tile output bin file generation

This is useful for:
- Generating golden reference data for testing
- Validating the correctness of hardware execution per tile
- Quick prototyping without hardware
"""

import os
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .base import CodeGenBackend, CodeGenContext
from ..common import CoreParallelInfo
from ..ir.node import (
    Module, Func, Parallel, Load, Store, Add, For, If, Yield,
    Reduce, PowReduce, Reshape, Subview, Transpose, Synchronize,
    Pad, Depad, CoreMerge, CoreBroadcast, NocGather, NocBroadcast,
    MulsAddsRsqrt, MulMul, MakeTensorView
)
from ..ir.noc import GetTileId, GetCoreId, GetTileNum, GetCoreNum


# ============================================================================
# Data Classes
# ============================================================================


@dataclass
class TensorInfo:
    """Metadata about a tensor in the computation."""
    shape: tuple
    dtype: str
    base_tensor_name: str  # For tracing back to function arguments
    is_subview: bool = False
    subview_offset: Any = None
    subview_sizes: Any = None
    core_parallel_info: Optional[CoreParallelInfo] = None
    tile_axis: Optional[int] = None  # Axis used for tile-level parallel


@dataclass
class ParallelContext:
    """Context for parallel execution."""
    level: str  # "tile" or "core"
    num: int
    axes: List[int]
    block_arg_mapping: Dict[str, str] = field(default_factory=dict)  # block_arg -> src_tensor
    squeeze_unit_dim: bool = True  # Whether to squeeze size=1 dimensions


@dataclass
class NumpyExecutionResult:
    """Result of NumPy execution with per-tile outputs."""
    tile_outputs: Dict[int, Dict[str, np.ndarray]]
    output_names: List[str]
    tile_num: int

    def save_to_bin(self, output_dir: str = "."):
        """Save per-tile outputs to binary files.

        Files are named with pure numeric format: {tile_id}.bin
        """
        os.makedirs(output_dir, exist_ok=True)

        for tile_id, tile_data in self.tile_outputs.items():
            # Try output_names first
            saved = False
            for name in self.output_names:
                if name in tile_data:
                    data = tile_data[name]
                    filename = f"{tile_id}.bin"
                    filepath = os.path.join(output_dir, filename)
                    data.tofile(filepath)
                    saved = True
                    break

            # If not found in output_names, save the last tensor in tile_data
            # (typically the store result)
            if not saved and tile_data:
                # Get all tensor names, prefer ones that look like output (higher numbers)
                names = sorted(tile_data.keys(), key=lambda x: int(x) if x.isdigit() else 0, reverse=True)
                for name in names:
                    data = tile_data[name]
                    if data is not None:
                        filename = f"{tile_id}.bin"
                        filepath = os.path.join(output_dir, filename)
                        data.tofile(filepath)
                        break

    def get_full_output(self, name: str, axis: int = 0) -> Optional[np.ndarray]:
        """Reconstruct full output by concatenating tiles along axis.

        Args:
            name: Output tensor name
            axis: Axis to concatenate along (default 0)

        Returns:
            Full output tensor or None if not found
        """
        tile_arrays = []
        for tile_id in range(self.tile_num):
            if tile_id in self.tile_outputs and name in self.tile_outputs[tile_id]:
                tile_arrays.append(self.tile_outputs[tile_id][name])

        if not tile_arrays:
            return None

        # Add dimension back for concatenation if tile removed it
        if len(tile_arrays[0].shape) < len(tile_arrays[0].shape):
            tile_arrays = [np.expand_dims(t, axis=axis) for t in tile_arrays]

        return np.concatenate(tile_arrays, axis=axis)


# ============================================================================
# Extended Context
# ============================================================================


class NumpyCodeGenContext(CodeGenContext):
    """Extended context for NumPy code generation with tile-level data management."""

    def __init__(self):
        super().__init__()
        # Tile-level data storage: tile_id -> {ssa_name: np.ndarray}
        self.tile_data: Dict[int, Dict[str, np.ndarray]] = {}
        # L2 buffer simulation per tile: tile_id -> {l2_addr: np.ndarray}
        self.l2_buffers: Dict[int, Dict[int, np.ndarray]] = {}
        # Tensor registry: SSA name -> TensorInfo
        self.tensor_registry: Dict[str, TensorInfo] = {}
        # Function argument tensors (full data)
        self.arg_tensors: Dict[str, np.ndarray] = {}
        # Per-tile input data (from bin files): tile_id -> {arg_name: np.ndarray}
        self.tile_inputs: Dict[int, Dict[str, np.ndarray]] = {}
        # Parallel context stack
        self.parallel_stack: List[ParallelContext] = []
        # Loop variables: var_name -> current value
        self.loop_vars: Dict[str, int] = {}
        # Current tile ID
        self.current_tile_id: int = 0
        # Output tensor names (for bin file generation)
        self.output_tensor_names: List[str] = []
        # Tile/core counts
        self.tile_num: int = 1
        self.core_num: int = 4
        # Func name
        self.func_name: str = ""


# ============================================================================
# NumPy Backend
# ============================================================================


class NumpyBackend(CodeGenBackend):
    """Backend that executes NNRT-L IR using NumPy.

    This backend:
    1. Follows the same scheduling as AGOPS backend (tile-by-tile execution)
    2. Simulates L2 buffers per tile
    3. Generates per-tile output bin files for validation
    4. Handles core-level parallel by merging (not separate outputs)
    """

    def __init__(self):
        super().__init__()
        self.ctx = NumpyCodeGenContext()

    def set_inputs(self, inputs: Dict[str, np.ndarray]):
        """Set input tensors for execution.

        Args:
            inputs: Dictionary mapping SSA names (e.g., 'arg_0') to numpy arrays
        """
        self.ctx.arg_tensors = inputs.copy()

    def set_tile_inputs(self, tile_inputs: Dict[int, Dict[str, np.ndarray]]):
        """Set per-tile input data directly.

        Args:
            tile_inputs: Dictionary {tile_id: {arg_name: np.ndarray}}
        """
        self.ctx.tile_inputs = tile_inputs

    def run_from_tile_inputs(self, module: 'Module', tile_inputs: Dict[int, Dict[str, np.ndarray]]):
        """Execute with per-tile input data from bin files.

        Args:
            module: IR Module to execute
            tile_inputs: Dictionary {tile_id: {arg_name: np.ndarray}}
        """
        self.ctx = NumpyCodeGenContext()  # Reset context
        self.ctx.tile_inputs = tile_inputs
        self.ctx.tile_num = len(tile_inputs)
        self.dispatch(module)

    def visit_module(self, node: Module) -> NumpyExecutionResult:
        """Visit module and execute numpy operations."""
        # Process all functions
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        return NumpyExecutionResult(
            tile_outputs=self.ctx.tile_data,
            output_names=self.ctx.output_tensor_names,
            tile_num=self.ctx.tile_num
        )

    def visit_func(self, node: Func) -> Any:
        """Visit function and prepare argument tensors."""
        self.ctx.func_name = node.name

        # Extract argument information
        for i, arg_value in enumerate(node.arg_values):
            arg_name = arg_value.name
            shape = tuple(arg_value.type.shape)
            dtype = self._get_numpy_dtype(getattr(arg_value.type, 'dtype', None))

            # Register tensor info
            self.ctx.tensor_registry[arg_name] = TensorInfo(
                shape=shape,
                dtype=dtype,
                base_tensor_name=arg_name
            )

            # Create placeholder if not provided
            if arg_name not in self.ctx.arg_tensors:
                self.ctx.arg_tensors[arg_name] = np.zeros(shape, dtype=dtype)

            # Track output tensor (last argument by convention)
            if i == len(node.arg_values) - 1:
                self.ctx.output_tensor_names.append(arg_name)

        # Process function body
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        return None

    def visit_parallel(self, node: Parallel) -> Any:
        """Visit parallel node - handles tile and core level parallelism.

        For tile level: iterates over each tile explicitly
        For core level: merges core data (numpy handles full tensor)
        """
        axes = node.parallel_axis if isinstance(node.parallel_axis, list) \
            else [node.parallel_axis]
        tensors = node.operands if isinstance(node.operands, list) \
            else [node.operands]

        # Create parallel context
        ctx = ParallelContext(
            level=node.level,
            num=node.num,
            axes=axes,
            block_arg_mapping={},
            squeeze_unit_dim=node.squeeze_unit_dim
        )

        if node.level == "tile":
            # Use tile_inputs count if available, otherwise use node.num
            if self.ctx.tile_inputs:
                self.ctx.tile_num = len(self.ctx.tile_inputs)
            else:
                self.ctx.tile_num = node.num
            # Initialize tile data structures
            tile_ids = list(self.ctx.tile_inputs.keys()) if self.ctx.tile_inputs else range(node.num)
            for tile_id in tile_ids:
                if tile_id not in self.ctx.tile_data:
                    self.ctx.tile_data[tile_id] = {}
                if tile_id not in self.ctx.l2_buffers:
                    self.ctx.l2_buffers[tile_id] = {}
        elif node.level == "core":
            self.ctx.core_num = node.num

        # Map block arguments to source tensors
        for i, block_arg in enumerate(node.block_args):
            src_tensor = tensors[i]
            axis = axes[i] if i < len(axes) else axes[0]

            # Get source info
            src_info = self.ctx.tensor_registry.get(src_tensor.name)
            tile_shape = tuple(block_arg.type.shape)

            # Register block argument
            self.ctx.tensor_registry[block_arg.name] = TensorInfo(
                shape=tile_shape,
                dtype=src_info.dtype if src_info else 'float16',
                base_tensor_name=src_info.base_tensor_name if src_info else src_tensor.name,
                tile_axis=axis,
                core_parallel_info=CoreParallelInfo(axis, node.num) if node.level == "core" else None
            )
            ctx.block_arg_mapping[block_arg.name] = src_tensor.name

        self.ctx.parallel_stack.append(ctx)

        if node.level == "tile":
            # Get tile IDs to iterate
            tile_ids = sorted(self.ctx.tile_inputs.keys()) if self.ctx.tile_inputs else range(node.num)

            # Iterate over each tile
            for tile_id in tile_ids:
                self.ctx.current_tile_id = tile_id

                # Prepare input tensors for this tile
                for i, block_arg in enumerate(node.block_args):
                    axis = axes[i] if i < len(axes) else axes[0]
                    self._prepare_tile_data(block_arg, tensors[i], tile_id, axis, node.num, node.squeeze_unit_dim)

                # Process body for this tile
                for region in node.body:
                    for block in region.blocks:
                        for stmt in block.stmts:
                            self.dispatch(stmt)
        else:
            # Core level - just process body (numpy handles full tensor, merge cores)
            for region in node.body:
                for block in region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)

        self.ctx.parallel_stack.pop()
        return None

    def visit_for(self, node: For) -> Any:
        """Visit for loop - execute loop body for each iteration."""
        lb = self._eval_value(node.lb)
        ub = self._eval_value(node.ub)
        step = self._eval_value(node.step)

        loop_var_name = node.iv_name

        # Skip loop if it will never execute
        if ub <= lb:
            return None

        for i in range(lb, ub, step):
            self.ctx.loop_vars[loop_var_name] = i

            # Process loop body
            for region in node.body:
                for block in region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)

        # Clear loop variable
        if loop_var_name in self.ctx.loop_vars:
            del self.ctx.loop_vars[loop_var_name]

        return None

    def visit_subview(self, node: Subview) -> Any:
        """Visit subview - create a tensor slice reference."""
        src_name = node.operands[0].name
        src_info = self.ctx.tensor_registry.get(src_name)
        tile_id = self.ctx.current_tile_id

        # Evaluate offsets and sizes (may be dynamic with loop vars)
        offsets = [self._eval_dynamic_expr(o) for o in node.offsets]
        sizes = [self._eval_dynamic_expr(s) for s in node.sizes]

        # Register subview tensor info
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=tuple(sizes),
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            is_subview=True,
            subview_offset=offsets[0] if offsets else 0,
            subview_sizes=sizes,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        # Get source data
        src_data = self._get_tensor_data(src_name)
        if src_data is not None:
            # Create actual slice
            offset = offsets[0] if offsets else 0
            size = sizes[0] if sizes else src_data.shape[-1]
            sliced_data = src_data[..., offset:offset + size]

            if tile_id not in self.ctx.tile_data:
                self.ctx.tile_data[tile_id] = {}
            self.ctx.tile_data[tile_id][node.res.name] = sliced_data

        return None

    def visit_load(self, node: Load) -> Any:
        """Visit load - copy tensor data to L2 buffer simulation."""
        src_name = node.operands[0].name
        l2_addr = self._get_l2_addr(node.l2_addr)
        tile_id = self.ctx.current_tile_id

        # Get source data
        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # "Load" to L2 (just copy the data)
        l2_data = src_data.copy()

        # Store in L2 buffer and tile data
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = l2_data
        self.ctx.tile_data[tile_id][node.res.name] = l2_data

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=l2_data.shape,
            dtype=str(l2_data.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_store(self, node: Store) -> Any:
        """Visit store - copy L2 data back to output tensor."""
        src_name = node.operands[0].name
        dst_name = node.operands[1].name
        tile_id = self.ctx.current_tile_id

        # Get source data from L2
        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Get destination tensor info
        dst_info = self.ctx.tensor_registry.get(dst_name)

        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        # Handle subview destination (tilling case)
        if dst_info and dst_info.is_subview:
            base_name = dst_info.base_tensor_name
            offset = self._eval_dynamic_expr(dst_info.subview_offset)

            # Find the output block arg name by tracing through parallel stack
            # Need to match by base_tensor_name since reshape may change SSA names
            output_block_arg = None
            for ctx in reversed(self.ctx.parallel_stack):
                for block_arg_name, src_tensor_name in ctx.block_arg_mapping.items():
                    # Direct match
                    if src_tensor_name == base_name or block_arg_name == base_name:
                        output_block_arg = block_arg_name
                        break
                    # Match by base_tensor_name (handles reshape case)
                    src_info = self.ctx.tensor_registry.get(src_tensor_name)
                    if src_info and src_info.base_tensor_name == base_name:
                        output_block_arg = block_arg_name
                        break
                if output_block_arg:
                    break

            target_name = output_block_arg if output_block_arg else base_name

            if target_name not in self.ctx.tile_data[tile_id]:
                # Initialize output tensor for this tile with correct tile-level shape
                parent_info = self.ctx.tensor_registry.get(target_name)
                if parent_info:
                    self.ctx.tile_data[tile_id][target_name] = np.zeros(
                        parent_info.shape, dtype=src_data.dtype
                    )

            # Copy to appropriate slice
            if target_name in self.ctx.tile_data[tile_id]:
                size = src_data.shape[-1]
                self.ctx.tile_data[tile_id][target_name][..., offset:offset + size] = src_data

            # Track actual output name for save_to_bin
            if target_name not in self.ctx.output_tensor_names:
                self.ctx.output_tensor_names.append(target_name)
        else:
            # Direct store - find the output block arg
            dst_base_info = self.ctx.tensor_registry.get(dst_name)
            dst_base_name = dst_base_info.base_tensor_name if dst_base_info else dst_name

            output_block_arg = None
            for ctx in reversed(self.ctx.parallel_stack):
                for block_arg_name, src_tensor_name in ctx.block_arg_mapping.items():
                    # Direct match
                    if src_tensor_name == dst_name or block_arg_name == dst_name:
                        output_block_arg = block_arg_name
                        break
                    # Match by base_tensor_name (handles reshape case)
                    src_info = self.ctx.tensor_registry.get(src_tensor_name)
                    if src_info and src_info.base_tensor_name == dst_base_name:
                        output_block_arg = block_arg_name
                        break
                if output_block_arg:
                    break

            target_name = output_block_arg if output_block_arg else dst_name
            self.ctx.tile_data[tile_id][target_name] = src_data.copy()

            # Track actual output name for save_to_bin
            if target_name not in self.ctx.output_tensor_names:
                self.ctx.output_tensor_names.append(target_name)

        return None

    def visit_add(self, node: Add) -> Any:
        """Visit add - element-wise addition."""
        a_name = node.operands[0].name
        b_name = node.operands[1].name
        tile_id = self.ctx.current_tile_id

        # Get operand data
        a_data = self._get_tensor_data(a_name)
        b_data = self._get_tensor_data(b_name)

        if a_data is None or b_data is None:
            return None

        # Perform addition
        result = np.add(a_data, b_data)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        a_info = self.ctx.tensor_registry.get(a_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=a_info.base_tensor_name if a_info else a_name,
            core_parallel_info=a_info.core_parallel_info if a_info else None
        )

        return None

    def visit_reduce(self, node: Reduce) -> Any:
        """Visit reduce - sum reduction along axis."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Perform reduction
        axis = node.axis[0] if isinstance(node.axis, list) else node.axis
        result = np.sum(src_data, axis=axis, keepdims=node.keep_axis)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        return None

    def visit_reshape(self, node: Reshape) -> Any:
        """Visit reshape - change tensor shape."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id
        new_shape = tuple(node.new_shape)

        # Get source tensor info
        src_info = self.ctx.tensor_registry.get(src_name)
        base_name = src_info.base_tensor_name if src_info else src_name

        # When using tile_inputs and reshape is BEFORE parallel (parallel_stack is empty),
        # execute the reshape directly for all tiles
        if self.ctx.tile_inputs and not self.ctx.parallel_stack:
            # This is reshaping before parallel - execute directly for all tiles
            # new_shape is like [52, 4, 65536], tile_shape should be [4, 65536]
            tile_shape = new_shape[1:] if len(new_shape) > 1 else new_shape

            # Execute reshape for each tile directly
            for tid, tile_input in self.ctx.tile_inputs.items():
                if tid not in self.ctx.tile_data:
                    self.ctx.tile_data[tid] = {}

                # First check if source data is already in tile_data (e.g., from previous reshape)
                if src_name in self.ctx.tile_data[tid]:
                    src_tile_data = self.ctx.tile_data[tid][src_name].copy()
                    reshaped_data = src_tile_data.reshape(tile_shape)
                    self.ctx.tile_data[tid][node.res.name] = reshaped_data
                # Otherwise, get from tile_inputs using base_name
                elif base_name in tile_input:
                    tile_data = tile_input[base_name].copy()
                    reshaped_data = tile_data.reshape(tile_shape)
                    self.ctx.tile_data[tid][node.res.name] = reshaped_data

            # Register result tensor (with full shape for consistency)
            self.ctx.tensor_registry[node.res.name] = TensorInfo(
                shape=new_shape,
                dtype=src_info.dtype if src_info else 'float16',
                base_tensor_name=base_name,
                core_parallel_info=src_info.core_parallel_info if src_info else None
            )

            # Record in arg_tensors so parallel can find it
            self.ctx.arg_tensors[node.res.name] = None  # Data is in tile_data

            return None

        # Normal reshape (when not using tile_inputs or inside parallel)
        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Reshape
        result = src_data.reshape(new_shape)

        # Store result
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Also update arg_tensors if this is a function argument reshape
        if src_name in self.ctx.arg_tensors:
            self.ctx.arg_tensors[node.res.name] = result

        # Register result tensor
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=new_shape,
            dtype=src_info.dtype if src_info else 'float16',
            base_tensor_name=base_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_synchronize(self, node: Synchronize) -> Any:
        """Visit synchronize - no-op for NumPy (single-threaded)."""
        # Synchronization barriers are not needed in NumPy execution
        return None

    def visit_if(self, node: If) -> Any:
        """Visit if - conditional execution."""
        cond_value = self._eval_dynamic_expr(node.condition)

        if isinstance(cond_value, (bool, int, np.bool_)):
            if cond_value:
                for block in node.then_region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)
            elif node.has_else():
                for block in node.else_region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)

        return None

    def visit_yield(self, node: Yield) -> Any:
        """Visit yield - no-op for NumPy."""
        return None

    def visit_transpose(self, node: Transpose) -> Any:
        """Visit transpose - permute tensor dimensions."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Transpose with specified order
        result = np.transpose(src_data, node.orders)

        # Store result
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_pow_reduce(self, node: PowReduce) -> Any:
        """Visit pow_reduce - sum of squares reduction."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Compute x^2 and sum along axis
        squared = np.square(src_data)
        axis = node.axis[0] if isinstance(node.axis, list) else node.axis
        result = np.sum(squared, axis=axis, keepdims=node.keep_axis)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_pad(self, node: Pad) -> Any:
        """Visit pad - pad tensor along axis."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Calculate padding amounts
        axis = node.axis
        current_len = src_data.shape[axis]
        target_len = node.dst_len
        pad_amount = target_len - current_len

        if pad_amount > 0:
            # Create pad widths for np.pad
            pad_widths = [(0, 0)] * len(src_data.shape)
            pad_widths[axis] = (0, pad_amount)
            result = np.pad(src_data, pad_widths, mode='constant', constant_values=0)
        else:
            result = src_data

        # Store result
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_depad(self, node: Depad) -> Any:
        """Visit depad - remove padding from tensor along axis."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Slice to remove padding
        axis = node.axis
        target_len = node.dst_len

        slices = [slice(None)] * len(src_data.shape)
        slices[axis] = slice(0, target_len)
        result = src_data[tuple(slices)]

        # Store result
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_core_merge(self, node: CoreMerge) -> Any:
        """Visit core_merge - merge data from all cores (simulate by adding axis)."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # For NumPy, core_merge is simulated by expanding dims
        # (actual merging happens conceptually, NumPy handles full tensor)
        axis = node.axis
        core_num = self.ctx.core_num

        # Expand dimension at axis and repeat for core_num
        result = np.expand_dims(src_data, axis=axis)
        result = np.repeat(result, core_num, axis=axis)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name
        )

        return None

    def visit_core_broadcast(self, node: CoreBroadcast) -> Any:
        """Visit core_broadcast - broadcast data to all cores (no-op for NumPy)."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # For NumPy, core_broadcast is just a copy
        result = src_data.copy()

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_noc_gather(self, node: NocGather) -> Any:
        """Visit noc_gather - gather data to base tile (simulated)."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # For NumPy, noc_gather is simulated per tile
        # In real hardware, only base_id tile would have gathered data
        result = src_data.copy()

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_noc_broadcast(self, node: NocBroadcast) -> Any:
        """Visit noc_broadcast - broadcast data from base tile (simulated)."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # For NumPy, noc_broadcast is just a copy
        result = src_data.copy()

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_muls_adds_rsqrt(self, node: MulsAddsRsqrt) -> Any:
        """Visit muls_adds_rsqrt - compute rsqrt(x/n + eps) for RMS norm."""
        src_name = node.operands[0].name
        tile_id = self.ctx.current_tile_id

        src_data = self._get_tensor_data(src_name)
        if src_data is None:
            return None

        # Get mean divisor and eps
        mean_value = self._eval_dynamic_expr(node.operands[1]) if len(node.operands) > 1 else 1
        eps = node.eps

        # Compute rsqrt(x / n + eps)
        result = 1.0 / np.sqrt(src_data / mean_value + eps)
        result = result.astype(src_data.dtype)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        src_info = self.ctx.tensor_registry.get(src_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=src_info.base_tensor_name if src_info else src_name,
            core_parallel_info=src_info.core_parallel_info if src_info else None
        )

        return None

    def visit_mul_mul(self, node: MulMul) -> Any:
        """Visit mul_mul - compute a * b * c element-wise."""
        a_name = node.operands[0].name
        b_name = node.operands[1].name
        c_name = node.operands[2].name
        tile_id = self.ctx.current_tile_id

        a_data = self._get_tensor_data(a_name)
        b_data = self._get_tensor_data(b_name)
        c_data = self._get_tensor_data(c_name)

        if a_data is None or b_data is None or c_data is None:
            return None

        # Compute a * b * c with broadcasting
        result = a_data * b_data * c_data
        result = result.astype(a_data.dtype)

        # Store result
        l2_addr = self._get_l2_addr(node.l2_addr)
        if tile_id not in self.ctx.l2_buffers:
            self.ctx.l2_buffers[tile_id] = {}
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        self.ctx.l2_buffers[tile_id][l2_addr] = result
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        a_info = self.ctx.tensor_registry.get(a_name)
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=result.shape,
            dtype=str(result.dtype),
            base_tensor_name=a_info.base_tensor_name if a_info else a_name,
            core_parallel_info=a_info.core_parallel_info if a_info else None
        )

        return None

    def visit_make_tensor_view(self, node: MakeTensorView) -> Any:
        """Visit make_tensor_view - create tensor view (simulated)."""
        tile_id = self.ctx.current_tile_id

        # Get shape from result type
        shape = tuple(node.res.type.shape)
        dtype = self._get_numpy_dtype(getattr(node.res.type, 'dtype', None))

        # Create empty tensor view (placeholder)
        result = np.zeros(shape, dtype=dtype)

        # If we have source tensor, copy its data
        if node.operands:
            src_name = node.operands[0].name
            src_data = self._get_tensor_data(src_name)
            if src_data is not None:
                result = src_data.copy()

        # Store result
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = result

        # Register result tensor
        self.ctx.tensor_registry[node.res.name] = TensorInfo(
            shape=shape,
            dtype=dtype,
            base_tensor_name=node.res.name
        )

        return None

    def visit_get_tile_id(self, node: GetTileId) -> Any:
        """Visit get_tile_id - return current tile ID."""
        tile_id = self.ctx.current_tile_id

        # Store tile_id as a scalar value
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = tile_id

        return tile_id

    def visit_get_core_id(self, node: GetCoreId) -> Any:
        """Visit get_core_id - return current core ID (always 0 for NumPy)."""
        tile_id = self.ctx.current_tile_id

        # In NumPy simulation, core_id is always 0
        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = 0

        return 0

    def visit_get_tile_num(self, node: GetTileNum) -> Any:
        """Visit get_tile_num - return total number of tiles."""
        tile_id = self.ctx.current_tile_id

        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = self.ctx.tile_num

        return self.ctx.tile_num

    def visit_get_core_num(self, node: GetCoreNum) -> Any:
        """Visit get_core_num - return number of cores per tile."""
        tile_id = self.ctx.current_tile_id

        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}
        self.ctx.tile_data[tile_id][node.res.name] = self.ctx.core_num

        return self.ctx.core_num

    # ========== Helper methods ==========

    def _get_tensor_data(self, name: str) -> Optional[np.ndarray]:
        """Get tensor data from current context."""
        tile_id = self.ctx.current_tile_id

        # Check tile data first
        if tile_id in self.ctx.tile_data and name in self.ctx.tile_data[tile_id]:
            return self.ctx.tile_data[tile_id][name]

        # Check argument tensors (skip if value is None, which means data is in tile_data)
        if name in self.ctx.arg_tensors and self.ctx.arg_tensors[name] is not None:
            return self.ctx.arg_tensors[name]

        # For tile_inputs mode, try to get from tile_inputs using base_name
        if self.ctx.tile_inputs and tile_id in self.ctx.tile_inputs:
            # Get base_name from tensor_registry
            src_info = self.ctx.tensor_registry.get(name)
            base_name = src_info.base_tensor_name if src_info else name
            if base_name in self.ctx.tile_inputs[tile_id]:
                return self.ctx.tile_inputs[tile_id][base_name].copy()

        return None

    def _prepare_tile_data(self, block_arg, src_tensor, tile_id: int, axis: int, num: int, squeeze_unit_dim: bool = True):
        """Prepare tile data by slicing the full tensor or using tile_inputs.

        Args:
            block_arg: Block argument to prepare data for
            src_tensor: Source tensor
            tile_id: Current tile ID
            axis: Axis to slice along
            num: Number of parallel units
            squeeze_unit_dim: Whether to squeeze size=1 dimensions
        """
        src_name = src_tensor.name

        # Get source tensor info to find the arg index
        src_info = self.ctx.tensor_registry.get(src_name)
        base_name = src_info.base_tensor_name if src_info else src_name

        if tile_id not in self.ctx.tile_data:
            self.ctx.tile_data[tile_id] = {}

        # Check if data is already in tile_data (e.g., from reshape executed directly)
        if src_name in self.ctx.tile_data[tile_id]:
            tile_data = self.ctx.tile_data[tile_id][src_name]
            expected_shape = tuple(block_arg.type.shape)
            if tile_data.shape != expected_shape:
                tile_data = tile_data.reshape(expected_shape)
            self.ctx.tile_data[tile_id][block_arg.name] = tile_data
            return

        # Check if we have per-tile input data (from bin files)
        if self.ctx.tile_inputs and tile_id in self.ctx.tile_inputs:
            tile_input = self.ctx.tile_inputs[tile_id]
            # Try to find matching input by arg name (base_name is like '0', '1', '2')
            if base_name in tile_input:
                tile_data = tile_input[base_name].copy()

                # Reshape to expected block_arg shape if different
                expected_shape = tuple(block_arg.type.shape)
                if tile_data.shape != expected_shape:
                    tile_data = tile_data.reshape(expected_shape)

                self.ctx.tile_data[tile_id][block_arg.name] = tile_data
                return

        # Fallback: slice from full tensor
        if src_name in self.ctx.arg_tensors and self.ctx.arg_tensors[src_name] is not None:
            full_data = self.ctx.arg_tensors[src_name]
        else:
            return

        # Slice along the tile axis
        tile_size = full_data.shape[axis] // num
        start = tile_id * tile_size
        end = start + tile_size

        slices = [slice(None)] * len(full_data.shape)
        slices[axis] = slice(start, end)

        tile_data = full_data[tuple(slices)]

        # Remove tile dimension if tile_size is 1 AND squeeze_unit_dim is True
        if tile_size == 1 and squeeze_unit_dim:
            tile_data = np.squeeze(tile_data, axis=axis)

        self.ctx.tile_data[tile_id][block_arg.name] = tile_data

    def _eval_dynamic_expr(self, expr) -> Any:
        """Evaluate dynamic expression with loop variables."""
        if expr is None:
            return None
        if isinstance(expr, int):
            return expr
        if isinstance(expr, (bool, np.bool_)):
            return bool(expr)
        if hasattr(expr, 'value') and isinstance(expr.value, (int, bool)):
            return expr.value
        if hasattr(expr, 'label'):
            var_name = str(expr.label)
            return self.ctx.loop_vars.get(var_name, 0)
        if hasattr(expr, 'lop') and hasattr(expr, 'rop') and hasattr(expr, 'op'):
            lhs = self._eval_dynamic_expr(expr.lop)
            rhs = self._eval_dynamic_expr(expr.rop)
            if lhs is None or rhs is None:
                return None
            op = expr.op
            if op == '+':
                return lhs + rhs
            if op == '-':
                return lhs - rhs
            if op == '*':
                return lhs * rhs
            if op == '//':
                return lhs // rhs
            if op == '/':
                return lhs // rhs
            if op == '%':
                return lhs % rhs
            if op == '==':
                return lhs == rhs
            if op == '!=':
                return lhs != rhs
            if op == '<':
                return lhs < rhs
            if op == '<=':
                return lhs <= rhs
            if op == '>':
                return lhs > rhs
            if op == '>=':
                return lhs >= rhs
        if hasattr(expr, 'expr_list'):
            return self._eval_dynamic_expr(expr.expr_list)
        return 0

    def _eval_value(self, value) -> int:
        """Extract integer value from various IR representations."""
        if isinstance(value, int):
            return value
        if hasattr(value, 'value'):
            return value.value
        return 0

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

    def _get_l2_addr(self, addr_value) -> int:
        """Extract L2 address from IR value."""
        if isinstance(addr_value, int):
            return addr_value
        if hasattr(addr_value, 'value'):
            return addr_value.value
        return 0


# ============================================================================
# Executor Class
# ============================================================================


class NumpyExecutor:
    """Executor for running NumPy reference implementations.

    Usage:
        executor = NumpyExecutor()
        result = executor.run(module, inputs={'arg_0': arr0, 'arg_1': arr1, 'arg_2': arr2})
        result.save_to_bin('./outputs/')
    """

    def __init__(self):
        self.backend = NumpyBackend()

    def run(self, module: Module, inputs: Dict[str, np.ndarray]) -> NumpyExecutionResult:
        """Run the IR module with provided inputs.

        Args:
            module: IR Module to execute
            inputs: Dictionary mapping SSA names to numpy arrays

        Returns:
            NumpyExecutionResult with per-tile outputs
        """
        self.backend = NumpyBackend()  # Fresh backend
        self.backend.set_inputs(inputs)
        return self.backend.dispatch(module)

    @staticmethod
    def generate_test_data(shapes: List[Tuple[int, ...]],
                           dtype: str = 'float16',
                           seed: Optional[int] = None) -> List[np.ndarray]:
        """Generate random test data for validation.

        Args:
            shapes: List of tensor shapes.
            dtype: NumPy dtype string.
            seed: Random seed for reproducibility.

        Returns:
            List of NumPy arrays.
        """
        if seed is not None:
            np.random.seed(seed)
        return [np.random.randn(*shape).astype(dtype) for shape in shapes]
