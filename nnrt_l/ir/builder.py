from .node import *
from .node import (
    Pad, Depad, CoreMerge, CoreBroadcast, MakeTensorView, GemmOp,
    # Base classes (for isinstance checks if needed)
    BinaryOp, TernaryOp, FusedOp, ReduceOp, PaddingOp, UnaryOp,
    NocCollectiveOp, CoreCommOp,
    # New operations
    Sub, Mul, Div, MaxReduce, MinReduce,
)
from .noc import (
    # Types
    TileAddress,
    # Tile/Core ID
    GetTileId, GetTileNum, GetCoreId, GetCoreNum,
    # Barrier
    NocBarrier, SetBarrierSemaphore,
    # Point-to-Point (Sync only)
    NocWrite, NocRead,
)

class IRBuilder(object):
    def __init__(self):
        self.insert_point = None
        self.current_block = None

    def create_function(self, name, param_type):
        fn = Func(name, param_type)
        self.current_block.append_stmt(fn)
        self.current_block = fn.get_body()
        return fn

    def create_module(self):
        m = Module()
        self.current_block = m.get_entry_block()
        return m

    def set_insertion_point_to_start(self, block):
        self.current_block = block
        self.insert_point = block.begin()

    def set_insertion_point_to_end(self, block):
        self.current_block = block
        self.insert_point = block.end()

    def get_insertion_block(self):
        return self.current_block

    def get_insertion_point(self):
        return self.insert_point

    def restore_insertion_point(self, point):
        self.insert_point = point

    def create_parallel(self, parallel_tensor, axis, num, level="tile", squeeze_unit_dim=None):
        """Create a parallel operation.

        Args:
            parallel_tensor: Tensor(s) to parallelize
            axis: Axis/axes to tile along
            num: Number of parallel units
            level: Parallelism level - "tile" or "core"
            squeeze_unit_dim: Whether to squeeze size=1 dimensions.
                              Default: True for tile level, False for core level.

        Returns:
            Single result if one tensor, list of results if multiple tensors.
        """
        parallel_op = Parallel(parallel_tensor, axis, num, level, squeeze_unit_dim)
        self.current_block.append_stmt(parallel_op)
        self.current_block = parallel_op.get_body()
        # Return single value for one tensor, list for multiple tensors
        results = parallel_op.get_results()
        return results if len(results) > 1 else results[0] if results else None

    def create_core_parallel(self, parallel_tensor, axis, core_num=4, squeeze_unit_dim=None):
        """Create a core-level parallel operation (convenience wrapper).

        Args:
            parallel_tensor: Tensor(s) to parallelize
            axis: Axis/axes to tile along
            core_num: Number of cores (default 4)
            squeeze_unit_dim: Whether to squeeze size=1 dimensions (default False for core level)
        """
        return self.create_parallel(parallel_tensor, axis, core_num, level="core", squeeze_unit_dim=squeeze_unit_dim)

    def create_split(self, tensor, axis, factor):
        """Create a split operation to split a tensor along an axis by the given factor.
        
        Args:
            tensor: The tensor to split
            axis: The axis along which to split
            factor: The factor to split by
        """
        # Calculate result type: the axis dimension is divided by factor
        new_shape = list(tensor.type.shape)
        new_shape[axis] = new_shape[axis] // factor
        res_type = Tensor(new_shape)
        res_type.stride = tensor.type.stride.copy() if hasattr(tensor.type, 'stride') else None
        split_op = Split(tensor, res_type, axis, factor)
        self.current_block.append_stmt(split_op)
        return split_op.res

    def create_transpose(self, tensor, orders):
        """Create a transpose operation.
        
        Args:
            tensor: The tensor to transpose
            orders: The permutation order
        """
        res_type = tensor.type.transpose(orders)
        transpose_op = Transpose(tensor, orders, res_type)
        self.current_block.append_stmt(transpose_op)
        return transpose_op.res

    def create_subview(self, tensor, offsets, sizes):
        """Create a subview operation to extract a sub-tensor.

        Args:
            tensor: The source tensor
            offsets: List of offsets for each dimension (can be dynamic)
            sizes: List of sizes for each dimension (can be dynamic)
        """
        res_type = tensor.type.subview(offsets, sizes)
        subview_op = Subview(tensor, offsets, sizes, res_type)
        self.current_block.append_stmt(subview_op)
        return subview_op.res

    def create_reinterpret_cast(self, tensor, offset, shape, stride=None):
        """Create a reinterpret cast operation.
        
        Args:
            tensor: The source tensor
            offset: New offset value (can be dynamic)
            shape: New shape (can be dynamic)
            stride: New stride (optional, computed if None)
        """
        res_type = tensor.type.reinterpret_cast(offset, shape, stride)
        reinterpret_cast_op = ReinterpretCast(tensor, offset, shape, stride, res_type)
        self.current_block.append_stmt(reinterpret_cast_op)
        return reinterpret_cast_op.res

    def create_collapse(self, tensor):
        """Create a collapse operation to merge contiguous dimensions.
        
        Args:
            tensor: The tensor to collapse
        """
        res_type = tensor.type.collapse()
        collapse_op = Collapse(tensor, res_type)
        self.current_block.append_stmt(collapse_op)
        return collapse_op.res

    def create_for_op(self, lb, ub, step):
        for_op = For(lb, ub, step, iter_args=[])
        self.current_block.append_stmt(for_op)
        return for_op

    def create_if_op(self, condition, has_else=False):
        """Create an if operation.

        Args:
            condition: The condition value
            has_else: Whether the if has an else branch
        """
        if_op = If(condition, has_else)
        self.current_block.append_stmt(if_op)
        return if_op

    def create_yield_op(self, operands):
        yield_op = Yield(operands)
        self.current_block.append_stmt(yield_op)
        return yield_op

    def create_make_tensor_view(self, addr, shape, dtype, core_axis=None, split_from_axis=0):
        """Create a MakeTensorView operation for local L2 memory view.

        Args:
            addr: L2 memory address (required)
            shape: Tensor shape within current view scope (required)
            dtype: Data type (required)
            core_axis: Optional core-dimension axis hint for later materialization
            split_from_axis: Logical axis (without explicit core dim) where the
                materialized core dim originates from.
        """
        view_op = MakeTensorView(
            addr, shape, dtype, core_axis=core_axis, split_from_axis=split_from_axis
        )
        self.current_block.append_stmt(view_op)
        return view_op.res

    def create_load_op(self, l2_addr, tensor):
        from ..types.tensor import Tensor
        from ..types.memory_space import MemorySpace

        # Get input type and create result type with L2 location
        input_type = tensor.get_type()
        res_type = Tensor(list(input_type.shape))
        res_type.stride = list(input_type.stride) if hasattr(input_type, 'stride') else None
        res_type.offset = getattr(input_type, 'offset', 0)
        res_type.dtype = getattr(input_type, 'dtype', None)
        # Load writes to L2, so set L2 location and address
        res_type.loc = MemorySpace.L2
        res_type.addr = l2_addr

        load_op = Load(tensor, l2_addr, res_type)

        self.current_block.append_stmt(load_op)
        return load_op.res

    def create_store_op(self, l2_addr, tensor, dst):
        res_type = tensor.get_type()  # Result type same as operand tensor
        store_op = Store(tensor, l2_addr, dst, res_type)
        self.current_block.append_stmt(store_op)
        return store_op.res

    def _compute_reduce_type(self, tensor, axis, keep_axis, l2_addr=None):
        """Compute result type for reduce operations.

        Reduce results are written to L2, so they are contiguous.

        Args:
            tensor: Input tensor
            axis: Axis/axes to reduce (int or list)
            keep_axis: If True, reduced dims become 1; if False, they are removed
            l2_addr: L2 address where result is written
        """
        from ..types.tensor import Tensor
        from ..types.tensor_impl import infer_stride_continuous
        from ..types.memory_space import MemorySpace

        input_type = tensor.get_type()
        input_shape = list(input_type.shape)

        # Normalize axis to list
        axes = axis if isinstance(axis, (list, tuple)) else [axis]

        if keep_axis:
            # Replace reduced dimensions with 1
            new_shape = input_shape.copy()
            for ax in axes:
                new_shape[ax] = 1
        else:
            # Remove reduced dimensions
            new_shape = [s for i, s in enumerate(input_shape) if i not in axes]

        # Create contiguous L2 result type
        res_type = Tensor(new_shape)
        res_type.stride = infer_stride_continuous(new_shape)
        res_type.offset = 0
        res_type.loc = MemorySpace.L2
        res_type.dtype = getattr(input_type, 'dtype', None)
        res_type.addr = l2_addr  # Set L2 address for downstream operations
        return res_type

    def create_pow_reduce_op(self, l2_addr, tensor, axis, keep_axis=False):
        res_type = self._compute_reduce_type(tensor, axis, keep_axis, l2_addr)
        pow_reduce_op = PowReduce(tensor, l2_addr, axis, keep_axis, res_type)
        self.current_block.append_stmt(pow_reduce_op)
        return pow_reduce_op.res

    def create_reduce_op(self, l2_addr, tensor, axis, keep_axis=False):
        res_type = self._compute_reduce_type(tensor, axis, keep_axis, l2_addr)
        reduce_op = Reduce(tensor, l2_addr, axis, keep_axis, res_type)
        self.current_block.append_stmt(reduce_op)
        return reduce_op.res

    def create_muls_adds_rsqrt_op(self, l2_addr, tensor, eps, mean):
        from ..types.memory_space import MemorySpace
        # Clone the type to avoid sharing state with operand
        res_type = tensor.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        op = MulsAddsRsqrt(tensor, l2_addr, eps, mean, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_mul_mul_op(self, l2_addr, tensor_a, tensor_b, tensor_c):
        from ..types.memory_space import MemorySpace
        # Clone the type to avoid sharing state with operand
        res_type = tensor_a.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        op = MulMul(l2_addr, tensor_a, tensor_b, tensor_c, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_reshape(self, tensor, new_shape):
        res_type = tensor.type.reshape(new_shape)
        reshape_op = Reshape(tensor, new_shape, res_type)
        self.current_block.append_stmt(reshape_op)
        return reshape_op.res

    def create_noc_gather_op(self, l2_addr, tensor, base_id):
        from ..types.memory_space import MemorySpace
        res_type = tensor.get_type()
        # Clone type and set L2 address and memory location
        gather_type = res_type.clone()
        gather_type.addr = l2_addr
        gather_type.loc = MemorySpace.L2

        noc_op = NocGather(tensor, l2_addr, base_id, gather_type)
        self.current_block.append_stmt(noc_op)
        return noc_op.res

    def create_noc_broadcast_op(self, l2_addr, tensor, base_id):
        from ..types.memory_space import MemorySpace
        res_type = tensor.get_type()
        # Clone type and set L2 address and memory location
        broadcast_type = res_type.clone()
        broadcast_type.addr = l2_addr
        broadcast_type.loc = MemorySpace.L2

        noc_op = NocBroadcast(l2_addr, tensor, base_id, broadcast_type)
        self.current_block.append_stmt(noc_op)
        return noc_op.res

    def create_core_reduce_op(self, tensor, axis, keep_axis, valid_len):
        res_type = tensor.get_type() # TODO
        core_reduce_op = CoreReduce(tensor, axis, keep_axis, valid_len, res_type)
        self.current_block.append_stmt(core_reduce_op)
        return core_reduce_op.res

    def create_pad_op(self, tensor, axis, dst_len, l2_addr=None):
        """Create a pad operation.

        Args:
            tensor: Input tensor to pad
            axis: Axis along which to pad
            dst_len: Target length after padding
            l2_addr: Optional L2 address. If provided, performs explicit pad.
        """
        # Compute result type with padded shape
        res_type = tensor.get_type()
        new_shape = list(res_type.shape)
        new_shape[axis] = dst_len
        from ..types.tensor import Tensor
        padded_type = Tensor(new_shape)
        padded_type.dtype = getattr(res_type, 'dtype', None)

        pad_op = Pad(tensor, axis, dst_len, padded_type, l2_addr)
        self.current_block.append_stmt(pad_op)
        return pad_op.res

    def create_depad_op(self, tensor, axis, dst_len, l2_addr=None):
        """Create a depad operation.

        Args:
            tensor: Input tensor to depad
            axis: Axis along which to depad
            dst_len: Target length after depadding
            l2_addr: Optional L2 address. If provided, performs explicit depad.
        """
        # Compute result type with depadded shape
        res_type = tensor.get_type()
        new_shape = list(res_type.shape)
        new_shape[axis] = dst_len
        from ..types.tensor import Tensor
        depadded_type = Tensor(new_shape)
        depadded_type.dtype = getattr(res_type, 'dtype', None)

        depad_op = Depad(tensor, axis, dst_len, depadded_type, l2_addr)
        self.current_block.append_stmt(depad_op)
        return depad_op.res

    def create_core_merge_op(self, l2_addr, tensor, axis, core_num=4):
        """Create a core merge operation.

        Args:
            l2_addr: L2 address for merged result
            tensor: Input tensor (per-core view)
            axis: Axis along which to merge
            core_num: Number of cores (default 4)
        """
        # Compute result type with merged shape
        res_type = tensor.get_type()
        new_shape = list(res_type.shape)
        new_shape.insert(axis, core_num)  # Add core dimension
        from ..types.tensor import Tensor
        from ..types.memory_space import MemorySpace
        merged_type = Tensor(new_shape)
        merged_type.dtype = getattr(res_type, 'dtype', None)
        merged_type.addr = l2_addr  # Set L2 address
        merged_type.loc = MemorySpace.L2  # Set memory location to L2

        merge_op = CoreMerge(tensor, l2_addr, axis, merged_type)
        self.current_block.append_stmt(merge_op)
        return merge_op.res

    def create_core_broadcast_op(self, l2_addr, tensor, src_core=0):
        """Create a core broadcast operation.

        Args:
            l2_addr: L2 address for broadcast result
            tensor: Input tensor on source core
            src_core: Source core ID (default 0)
        """
        from ..types.memory_space import MemorySpace
        res_type = tensor.get_type()
        # Clone type and set L2 address and memory location
        broadcast_type = res_type.clone()
        broadcast_type.addr = l2_addr
        broadcast_type.loc = MemorySpace.L2

        broadcast_op = CoreBroadcast(tensor, l2_addr, src_core, broadcast_type)
        self.current_block.append_stmt(broadcast_op)
        return broadcast_op.res

    def create_add(self, l2_addr, a, b):
        from ..types.memory_space import MemorySpace
        res_type = a.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        add_op = Add(l2_addr, a, b, res_type)
        self.current_block.append_stmt(add_op)
        return add_op.res

    def create_sub(self, l2_addr, a, b):
        """Create element-wise subtraction: a - b"""
        from ..types.memory_space import MemorySpace
        res_type = a.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        op = Sub(l2_addr, a, b, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_mul(self, l2_addr, a, b):
        """Create element-wise multiplication: a * b"""
        from ..types.memory_space import MemorySpace
        res_type = a.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        op = Mul(l2_addr, a, b, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_div(self, l2_addr, a, b):
        """Create element-wise division: a / b"""
        from ..types.memory_space import MemorySpace
        res_type = a.get_type().clone()
        res_type.addr = l2_addr
        res_type.loc = MemorySpace.L2
        op = Div(l2_addr, a, b, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_max_reduce_op(self, l2_addr, tensor, axis, keep_axis=False):
        """Create max reduction along axis."""
        res_type = self._compute_reduce_type(tensor, axis, keep_axis, l2_addr)
        op = MaxReduce(tensor, l2_addr, axis, keep_axis, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_min_reduce_op(self, l2_addr, tensor, axis, keep_axis=False):
        """Create min reduction along axis."""
        res_type = self._compute_reduce_type(tensor, axis, keep_axis, l2_addr)
        op = MinReduce(tensor, l2_addr, axis, keep_axis, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_synchronize_op(self, tensor, sb, wb, head_id=None, inter_sb=None, inter_wb=None):
        """Create a synchronize operation for barrier synchronization.

        Args:
            tensor: The value to synchronize on (can be None)
            sb: Local send barrier value (intra-tile)
            wb: Local wait barrier value (intra-tile)
            head_id: Optional head address id for kernel barrier routing
            inter_sb: Inter-tile send barrier (signal other tiles)
            inter_wb: Inter-tile wait barrier (wait for other tiles)
        """
        sync_op = Synchronize(tensor, sb, wb, head_id=head_id, inter_sb=inter_sb, inter_wb=inter_wb)
        self.current_block.append_stmt(sync_op)
        return None

    # =========================================================================
    # NOC Tile/Core ID Operations
    # =========================================================================

    def create_get_tile_id(self):
        """Create a GetTileId operation."""
        op = GetTileId()
        self.current_block.append_stmt(op)
        return op.res

    def create_get_tile_num(self):
        """Create a GetTileNum operation."""
        op = GetTileNum()
        self.current_block.append_stmt(op)
        return op.res

    def create_get_core_id(self):
        """Create a GetCoreId operation."""
        op = GetCoreId()
        self.current_block.append_stmt(op)
        return op.res

    def create_get_core_num(self):
        """Create a GetCoreNum operation."""
        op = GetCoreNum()
        self.current_block.append_stmt(op)
        return op.res

    # =========================================================================
    # NOC Barrier Operations
    # =========================================================================

    def create_noc_barrier(self, barrier_id, tile_mask=None):
        """Create a NocBarrier operation for global tile synchronization.

        Args:
            barrier_id: Barrier number (0-15)
            tile_mask: Optional mask for participating tiles
        """
        op = NocBarrier(barrier_id, tile_mask)
        self.current_block.append_stmt(op)
        return None

    def create_set_barrier_semaphore(self, barrier_id, count):
        """Create a SetBarrierSemaphore operation.

        Configures how many signals a barrier must receive before triggering.

        Args:
            barrier_id: Barrier number (0-15)
            count: Number of signals required (typically tile_num - 1)
        """
        op = SetBarrierSemaphore(barrier_id, count)
        self.current_block.append_stmt(op)
        return None

    # =========================================================================
    # NOC Point-to-Point Operations (Synchronous)
    # =========================================================================

    def create_noc_all_to_all(self, dst_addr, src, sb=None, wb=None, inter_sb=None, inter_wb=None):
        def _to_list(v):
            if v is None:
                return None
            if isinstance(v, list):
                return v
            return [v]
        op = NocAllToAll(dst_addr, src, sb=_to_list(sb), wb=_to_list(wb),
                         inter_sb=_to_list(inter_sb), inter_wb=_to_list(inter_wb))
        self.current_block.append_stmt(op)
        return None

    def create_copy(self, dst_addr, src):
        from ..types.memory_space import MemorySpace
        res_type = src.get_type().clone()
        res_type.addr = dst_addr
        res_type.loc = MemorySpace.L2
        op = Copy(dst_addr, src, res_type)
        self.current_block.append_stmt(op)
        return op.res

    def create_noc_write(self, src, dst_addr, dst_tile, dst_loc="l2"):
        """Create a NocWrite operation.

        Args:
            src: Source tensor in local L2
            dst_addr: Destination address on remote tile
            dst_tile: Target tile ID or TileAddress constant
            dst_loc: "l2" or "tcm"
        """
        op = NocWrite(src, dst_addr, dst_tile, dst_loc)
        self.current_block.append_stmt(op)
        return None

    def create_noc_read(self, l2_addr, src_addr, src_tile, src_loc, tensor):
        """Create a NocRead operation.

        Args:
            l2_addr: Local L2 destination address
            src_addr: Source address on remote tile
            src_tile: Source tile ID
            src_loc: "l2" or "tcm"
            tensor: Reference tensor for type inference
        """
        res_type = tensor.get_type()
        op = NocRead(l2_addr, src_addr, src_tile, src_loc, res_type)
        self.current_block.append_stmt(op)
        return op.res

    # =========================================================================
    # Tensor Unit Operations (GEMM)
    # =========================================================================

    def create_gemm_op(self, l2_addr_out, a, b, l2_addr_a=None, l2_addr_b=None,
                       trans_a=False, trans_b=False, accumulate=False):
        """Create a GEMM operation using Tensor Unit.

        Computes: output = A @ B (+ existing if accumulate)

        Args:
            l2_addr_out: L2 address for output tensor
            a: Input tensor A (activation)
            b: Weight tensor B
            l2_addr_a: L2 address for input A (optional)
            l2_addr_b: L2 address for weight B (optional)
            trans_a: Transpose A (default False)
            trans_b: Transpose B (default False)
            accumulate: Accumulate mode for K-tiling (default False)

        Returns:
            Output tensor value
        """
        from ..types.memory_space import MemorySpace

        # Compute result type based on GEMM semantics
        # For GEMM: A[K_high, M, K_low] @ B[N_high, K_high, N_low, K_low] = C[N_high, M, N_low]
        a_type = a.get_type()
        b_type = b.get_type()

        # Get shapes
        a_shape = list(a_type.shape)
        b_shape = list(b_type.shape)

        # Standard GEMM shape calculation
        # A: [K_high, M, K_low] or similar
        # B: [N_high, K_high, N_low, K_low] or [tile_n, tile_k, N_high, K_high, N_low, K_low]
        # Output shape depends on the layout

        # Simple case: A[K_high, M, K_low], B[N_high, K_high, N_low, K_low]
        # Output: [N_high, M, N_low]
        if len(a_shape) == 3 and len(b_shape) >= 4:
            # Extract dimensions
            M = a_shape[1]  # M from A
            if len(b_shape) == 4:
                # B: [N_high, K_high, N_low, K_low]
                N_high, K_high, N_low, K_low = b_shape
            elif len(b_shape) == 6:
                # B: [tile_n, tile_k, N_high, K_high, N_low, K_low]
                _, _, N_high, K_high, N_low, K_low = b_shape
            else:
                # Fallback: use same shape as A for now
                N_high = a_shape[0]
                N_low = a_shape[2]
            out_shape = [N_high, M, N_low]
        else:
            # Generic fallback - use A's shape
            out_shape = list(a_shape)

        # Create result type
        from ..types.tensor import Tensor
        res_type = Tensor(out_shape)
        res_type.dtype = getattr(a_type, 'dtype', None)
        res_type.loc = MemorySpace.L2
        res_type.addr = l2_addr_out

        # Create the GEMM operation
        gemm_op = GemmOp(l2_addr_out, a, b, l2_addr_a, l2_addr_b,
                         trans_a, trans_b, accumulate, res_type)
        self.current_block.append_stmt(gemm_op)
        return gemm_op.res

    # =========================================================================
    # (Collective operations removed - implement manually with primitives)
    # =========================================================================

    # =========================================================================
    # (Address Mapping removed - advanced feature)
    # =========================================================================
