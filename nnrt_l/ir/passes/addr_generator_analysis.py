"""AddrGenerator Analysis Pass.

This pass analyzes For loops to identify Load/Store operations that need
AddrGenerator for dynamic addressing in tiling scenarios.
"""

from .base import FunctionPass
from ..node import Func, Block, For, Parallel, If, Load, Store
from ...types import ExprUtils, get_elem_bytes, safe_sub, safe_div, safe_prod, safe_mul


class AddrGeneratorAnalysisPass(FunctionPass):
    """Analyze For loops to identify operations that need AddrGenerator.

    This pass identifies Load/Store operations inside For loops whose operands
    have dynamic offsets (containing loop variables). It computes AddrGenerator
    parameters (length, stride) and stores them as attributes.

    After this pass, codegen can use these attributes to create AddrGenerators.
    """

    def __init__(self):
        super().__init__("AddrGeneratorAnalysisPass")
        self._dma_id = 0  # Counter for assigning unique DMA IDs
        self._core_num = None  # Track core parallel context (None if not in core parallel)

    def run_on_function(self, func: Func) -> bool:
        """Analyze the function for AddrGenerator requirements."""
        self._dma_id = 0
        self._core_num = None  # Reset core parallel context
        self._addr_gen_list = []  # Collect all addr_gen_info for function-level access
        modified = False

        # Find all For loops and analyze their bodies
        for region in func.regions:
            for block in region.blocks:
                modified = self._analyze_block(block) or modified

        # Store collected addr_gen_info on function for codegen to use directly
        if self._addr_gen_list:
            func.addr_generators = self._addr_gen_list

        return modified

    def _analyze_block(self, block: Block) -> bool:
        """Analyze a block for dynamic address patterns."""
        modified = False

        for stmt in block.stmts:
            if isinstance(stmt, For):
                modified = self._analyze_for_loop(stmt) or modified
            elif isinstance(stmt, Parallel):
                # Track core parallel context
                old_core_num = self._core_num
                if stmt.level == "core":
                    self._core_num = stmt.num
                for region in stmt.body:
                    for blk in region.blocks:
                        modified = self._analyze_block(blk) or modified
                # Restore previous context
                self._core_num = old_core_num
            elif isinstance(stmt, If):
                for blk in stmt.then_region.blocks:
                    modified = self._analyze_block(blk) or modified
                if stmt.has_else():
                    for blk in stmt.else_region.blocks:
                        modified = self._analyze_block(blk) or modified

        return modified

    def _analyze_for_loop(self, for_op: For) -> bool:
        """Analyze a For loop for dynamic address patterns."""
        modified = False
        loop_var_name = for_op.iv_name

        def analyze_ops(block: Block):
            nonlocal modified
            for stmt in block.stmts:
                if isinstance(stmt, Load):
                    if self._check_and_annotate(stmt, 'load', for_op, loop_var_name):
                        modified = True
                elif isinstance(stmt, Store):
                    if self._check_and_annotate(stmt, 'store', for_op, loop_var_name):
                        modified = True
                elif isinstance(stmt, For):
                    # Nested For loop - analyze recursively
                    if self._analyze_for_loop(stmt):
                        modified = True
                elif isinstance(stmt, Parallel):
                    # Track core parallel context
                    old_core_num = self._core_num
                    if stmt.level == "core":
                        self._core_num = stmt.num
                    for region in stmt.body:
                        for blk in region.blocks:
                            analyze_ops(blk)
                    # Restore previous context
                    self._core_num = old_core_num
                elif isinstance(stmt, If):
                    for blk in stmt.then_region.blocks:
                        analyze_ops(blk)
                    if stmt.has_else():
                        for blk in stmt.else_region.blocks:
                            analyze_ops(blk)

        for region in for_op.body:
            for block in region.blocks:
                analyze_ops(block)

        return modified

    def _check_and_annotate(self, op, op_type: str, for_op: For, loop_var_name: str) -> bool:
        """Check if operation needs AddrGenerator and annotate it.

        Directly checks if the operand's type.offset contains the loop variable.
        """
        # Get the relevant operand (source for Load, destination for Store)
        operand = op.operands[0] if op_type == 'load' else op.operands[1]

        # Check if operand's offset contains the loop variable
        if not hasattr(operand, 'type'):
            return False

        offset = getattr(operand.type, 'offset', None)
        if offset is None or not ExprUtils.contains_var(offset, loop_var_name):
            return False

        # Extract AddrGenerator parameters
        addr_gen_info = self._extract_addr_gen_info(for_op, operand, op_type)
        if addr_gen_info:
            dma_id = self._dma_id
            self._dma_id += 1

            # Annotate the operation
            op.addr_gen_info = addr_gen_info
            op.addr_gen_dma_id = dma_id

            # Add to function-level list for codegen
            self._addr_gen_list.append({
                'dma_id': dma_id,
                **addr_gen_info
            })

            self.increment_statistic('addr_gen_ops')
            return True

        return False

    def _extract_addr_gen_info(self, for_op: For, operand, op_type: str) -> dict:
        """Extract AddrGenerator parameters from For loop and operand.

        Returns a dict with all info needed to create AddrGenerator:
        - length: number of iterations
        - tile_size: size of each tile (in bytes)
        - op_type: 'load' or 'store' (for engine_type selection)
        - base_addr: base address from source tensor
        - elem_bytes: element size in bytes
        - stride: address increment per iteration (extracted from offset expression)

        The stride is computed from the coefficient of the loop variable in the
        tensor's offset expression. For example, if offset = 256 * iv0, then
        stride = 256 * elem_bytes. This correctly handles transpose where the
        loop dimension may have different stride than the physical layout.
        """
        try:
            # Get loop bounds (supports both static and dynamic values)
            lb = self._get_value(for_op.lb)
            ub = self._get_value(for_op.ub)
            step = self._get_value(for_op.step)

            if lb is None or ub is None or step is None:
                return None

            # Compute length using safe arithmetic (supports dynamic expressions)
            length = safe_div(safe_sub(ub, lb), step)

            tensor_type = operand.type

            # Get base_addr and elem_bytes from operand's type
            base_addr = getattr(tensor_type, 'addr', 0) or 0
            dtype = getattr(tensor_type, 'dtype', None)
            elem_bytes = get_elem_bytes(dtype)

            # Extract stride from offset expression coefficient
            # offset is typically like "256 * iv0" where 256 is the stride in elements
            offset = getattr(tensor_type, 'offset', None)
            loop_var_name = for_op.iv_name
            stride_elements = ExprUtils.extract_coefficient(offset, loop_var_name)

            if stride_elements is not None:
                stride = safe_mul(stride_elements, elem_bytes)
            else:
                # Fallback: compute from shape (excluding core dimension)
                tile_size = self._compute_tile_size(tensor_type)
                stride = safe_mul(tile_size, elem_bytes) if tile_size else 0

            # Compute tile_size from shape (excluding core dimension)
            tile_size = self._compute_tile_size(tensor_type)
            tile_size_bytes = safe_mul(tile_size, elem_bytes) if tile_size else 0

            return {
                'length': length,
                'tile_size': tile_size_bytes,
                'op_type': op_type,
                'base_addr': base_addr,
                'elem_bytes': elem_bytes,
                'stride': stride,
            }
        except Exception:
            return None

    def _get_value(self, val):
        """Get value, supporting both concrete and symbolic expressions."""
        if val is None:
            return None
        if isinstance(val, int):
            return val
        if hasattr(val, 'value') and isinstance(val.value, int):
            return val.value
        return val

    def _compute_tile_size(self, tensor_type):
        """Compute tile size from tensor shape, excluding core dimension.

        Uses the proper core_dim attributes from IR:
        - Tensor: core_dim_axis attribute (-1=unprocessed, int>=0=core axis, None=merged)
        - KlTensorType: core_map.axis attribute
        """
        if not hasattr(tensor_type, 'shape') or not tensor_type.shape:
            return 1

        shape = tensor_type.shape
        core_axis = self._get_core_dim_axis(tensor_type)

        # Collect dimensions to multiply (excluding core dimension)
        dims_to_multiply = []
        for i, dim in enumerate(shape):
            if i == core_axis:
                continue
            dims_to_multiply.append(dim)

        if not dims_to_multiply:
            return 1

        return safe_prod(dims_to_multiply)

    def _get_core_dim_axis(self, tensor_type):
        """Get the core dimension axis from tensor type.

        Returns:
            int: The axis index of core dimension, or None if no core dimension.
        """
        # KlTensorType: check core_map.axis
        if hasattr(tensor_type, 'core_map') and tensor_type.core_map is not None:
            return tensor_type.core_map.axis

        # Tensor: check core_dim_axis
        if hasattr(tensor_type, 'core_dim_axis'):
            axis = tensor_type.core_dim_axis
            # -1 means unprocessed, None means merged (no core dim)
            # int >= 0 means core dimension at that axis
            if isinstance(axis, int) and axis >= 0:
                return axis

        return None

    def _get_int(self, val) -> int:
        """Extract integer value from various types."""
        if isinstance(val, int):
            return val
        if hasattr(val, 'value') and isinstance(val.value, int):
            return val.value
        return None
