"""NNRT-L operator definitions."""

from ..types.dtype import builtin


@builtin
def make_tensor_view(addr, shape, dtype=None, core_axis=None, split_from_axis=0, _builder=None):
    """Create a local L2 memory view within current tile/core scope.

    This operation creates a view bound to a local L2 memory address.
    The view's scope (tile/core) is automatically inferred from the
    parallel nesting context during codegen.

    Args:
        addr: L2 memory address (required)
        shape: Tensor shape within current view scope (required)
        dtype: Data type (optional, defaults to fp16)
        core_axis: Optional core-dimension axis hint used by CoreDimMaterializePass
        split_from_axis: Logical axis (without explicit core dim) that core dim
            is split from. Default is 0.

    Returns:
        A tensor view value that can be used in subsequent operations.

    Examples:
        # Create local view for receiving broadcast result
        l_global_sum = l.make_tensor_view(
            addr=L2_GLOBAL_SUM,
            shape=[1, 16, 1]
        )
    """
    return _builder.create_make_tensor_view(
        addr, shape, dtype, core_axis=core_axis, split_from_axis=split_from_axis
    )




@builtin
def load(l2_addr, tensor, _builder=None):
    """Load a tensor from memory at the specified L2 address."""
    return _builder.create_load_op(l2_addr, tensor)


@builtin
def pow_reduce(l2_addr, tensor, axis, keep_axis=False, _builder=None):
    """Perform power reduction on a tensor along the specified axis."""
    return _builder.create_pow_reduce_op(l2_addr, tensor, axis, keep_axis)


@builtin
def reduce(l2_addr, tensor, axis, keep_axis=False, _builder=None):
    """Reduce a tensor along the specified axis."""
    return _builder.create_reduce_op(l2_addr, tensor, axis, keep_axis)


@builtin
def noc_gather(l2_addr, tensor, base_id, _builder=None):
    """Gather data to the base tile via NOC.

    This operation is executed by non-base tiles to send their data to the base tile.
    The base tile (tile_id == base_id) should NOT execute this operation; instead,
    it should use make_tensor_view to create a view of the gathered data.

    Args:
        l2_addr: L2 memory address for the data buffer.
        tensor: The tensor to send to the base tile.
        base_id: The tile ID that will receive the gathered data.

    Returns:
        The result tensor representing the gathered data.
    """
    return _builder.create_noc_gather_op(l2_addr, tensor, base_id)


@builtin
def noc_broadcast(l2_addr, tensor, base_id, _builder=None):
    """Broadcast data to network-on-chip from the specified base ID."""
    return _builder.create_noc_broadcast_op(l2_addr, tensor, base_id)


@builtin
def mul_mul_op(l2_addr, tensor_a, tensor_b, tensor_c, _builder=None):
    """Perform element-wise multiplication of three tensors."""
    return _builder.create_mul_mul_op(l2_addr, tensor_a, tensor_b, tensor_c)


@builtin
def muls_adds_rsqrt(l2_addr, tensor, eps, mean, _builder=None):
    """Perform multiply-add with reciprocal square root operation."""
    return _builder.create_muls_adds_rsqrt_op(l2_addr, tensor, eps, mean)


@builtin
def store(tensor, l2_addr, dst, _builder=None):
    """Store a tensor to memory at the specified L2 address."""
    return _builder.create_store_op(l2_addr, tensor, dst)


@builtin
def add(l2_addr, a, b, _builder=None):
    """Add two tensors element-wise."""
    return _builder.create_add(l2_addr, a, b)


@builtin
def pad(tensor, axis, dst_len, l2_addr=None, _builder=None):
    """Pad a tensor along specified axis to a target length.

    Args:
        tensor: Input tensor to pad
        axis: Axis along which to pad
        dst_len: Target length after padding
        l2_addr: Optional L2 address. If provided, performs explicit pad with
                 memory allocation. If None, performs implicit pad (shape change only).

    Returns:
        Padded tensor with shape[axis] == dst_len

    Example:
        # Implicit pad (only shape change, for logical alignment)
        l_padded = l.pad(l_reduce, axis=1, dst_len=32)

        # Explicit pad (with memory allocation)
        l_padded = l.pad(l_reduce, axis=1, dst_len=32, l2_addr=0x10000)
    """
    return _builder.create_pad_op(tensor, axis, dst_len, l2_addr)


@builtin
def depad(tensor, axis, dst_len, l2_addr=None, _builder=None):
    """Remove padding from a tensor along specified axis.

    Args:
        tensor: Input tensor to depad
        axis: Axis along which to depad
        dst_len: Target length after depadding (original valid length)
        l2_addr: Optional L2 address. If provided, performs explicit depad with
                 memory copy. If None, performs implicit depad (shape change only).

    Returns:
        Depadded tensor with shape[axis] == dst_len

    Example:
        # Implicit depad (only shape change)
        l_result = l.depad(l_padded, axis=1, dst_len=16)

        # Explicit depad (with memory copy)
        l_result = l.depad(l_padded, axis=1, dst_len=16, l2_addr=0x20000)
    """
    return _builder.create_depad_op(tensor, axis, dst_len, l2_addr)


@builtin
def core_merge(l2_addr, tensor, axis=0, _builder=None):
    """Merge data from all cores within a tile.

    Collects data from all cores and concatenates along specified axis.
    Used in reduction patterns where each core has partial results that
    need to be combined for further processing (e.g., global reduction).

    Args:
        l2_addr: L2 address for merged result
        tensor: Input tensor (per-core view)
        axis: Axis along which to insert core dimension (default 0)

    Returns:
        Merged tensor with new dimension at axis for core data

    Example:
        # Each core has (1, 32, 1) partial sum
        # After merge: (4, 32, 1) with data from all cores
        all_core_data = l.core_merge(0x20000, l_partial_sum, axis=0)
    """
    return _builder.create_core_merge_op(l2_addr, tensor, axis)


@builtin
def core_broadcast(l2_addr, tensor, src_core=0, _builder=None):
    """Broadcast data from one core to all cores within a tile.

    Copies data from source core to all other cores.
    Used after reduction to distribute final result to all cores.

    Args:
        l2_addr: L2 address for broadcast result
        tensor: Input tensor on source core
        src_core: Source core ID (default 0)

    Returns:
        Tensor with same data available on all cores

    Example:
        # Core 0 has final reduced result
        # Broadcast to all cores for subsequent computation
        l_broadcast = l.core_broadcast(0x30000, l_reduced, src_core=0)
    """
    return _builder.create_core_broadcast_op(l2_addr, tensor, src_core)


@builtin
def synchronize(tensor, sb=None, wb=None, head_id=None, inter_sb=None, inter_wb=None, _builder=None):
    """Synchronize operation for barrier synchronization.

    Args:
        tensor: The value to synchronize on (can be None for pure barrier)
        sb: Local send barrier value (default None, intra-tile)
        wb: Local wait barrier value (default None, intra-tile)
        head_id: Optional head address id to set on target kernel
        inter_sb: Inter-tile send barrier (signal other tiles, for NOC sync)
        inter_wb: Inter-tile wait barrier (wait for other tiles, for NOC sync)

    Examples:
        # Local synchronization only
        l.synchronize(data, sb=1, wb=-1)

        # Signal other tiles that data is ready
        l.synchronize(data, sb=1, wb=-1, inter_sb=2)

        # Wait for other tiles before proceeding
        l.synchronize(data, sb=1, wb=-1, inter_wb=2)

        # NOC write handshake pattern:
        # Receiver: l.synchronize(buf, sb=1, inter_sb=2)  # "ready to receive"
        # Sender:   l.synchronize(data, inter_wb=2)       # wait for receiver
        # Sender:   l.noc_write(...)                      # send data
        # Sender:   l.synchronize(None, inter_sb=3)       # "write complete"
        # Receiver: l.synchronize(None, inter_wb=3)       # wait for completion
    """
    return _builder.create_synchronize_op(tensor, sb, wb, head_id, inter_sb, inter_wb)


@builtin
def noc_all_to_all(dst_addr, tensor, sb=None, wb=None, inter_sb=None, inter_wb=None, _builder=None):
    """All-to-all broadcast: each tile sends its data to all other tiles.

    Each tile writes its tensor to all other tiles' collection buffer at:
      dst_addr + sender_tile_id * tensor_byte_size

    After completion + synchronize, each tile has data from all other tiles.
    Use copy() to fill the local tile's own slot.

    Args:
        dst_addr: Base L2 address of the collection buffer
        tensor: Source tensor in local L2
        sb: Local send barrier value(s)
        wb: Local wait barrier value(s)
        inter_sb: Inter-tile send barrier value(s)
        inter_wb: Inter-tile wait barrier value(s)
    """
    return _builder.create_noc_all_to_all(dst_addr, tensor, sb=sb, wb=wb,
                                           inter_sb=inter_sb, inter_wb=inter_wb)


@builtin
def copy(dst_addr, tensor, _builder=None):
    """L2-to-L2 copy within the same core.

    Copies tensor data to a new L2 address. Returns a new tensor view
    at the destination address with the same shape and dtype.

    Used after noc_all_to_all to fill the local tile's slot in the
    collection buffer.

    Args:
        dst_addr: Destination L2 address
        tensor: Source tensor in local L2

    Returns:
        New tensor view at dst_addr with same shape/dtype as source
    """
    return _builder.create_copy(dst_addr, tensor)


# =============================================================================
# NOC Tile/Core ID Operations
# =============================================================================


@builtin
def get_tile_id(_builder=None):
    """Get the current tile ID (0 ~ tile_num-1)."""
    return _builder.create_get_tile_id()


@builtin
def get_tile_num(_builder=None):
    """Get the total number of tiles."""
    return _builder.create_get_tile_num()


@builtin
def get_core_id(_builder=None):
    """Get the current core ID within tile (0 ~ core_num-1)."""
    return _builder.create_get_core_id()


@builtin
def get_core_num(_builder=None):
    """Get the number of cores per tile."""
    return _builder.create_get_core_num()


# =============================================================================
# NOC Barrier Operations
# =============================================================================


@builtin
def noc_barrier(barrier_id, tile_mask=None, _builder=None):
    """Global barrier across all tiles.

    Args:
        barrier_id: Barrier number (0-15)
        tile_mask: Optional mask for participating tiles (None=all)
    """
    return _builder.create_noc_barrier(barrier_id, tile_mask)


@builtin
def set_barrier_semaphore(barrier_id, count, _builder=None):
    """Set the semaphore count for an inter-tile barrier.

    Configures how many signals a barrier must receive before it triggers.
    Must be called before using the barrier for synchronization.

    Args:
        barrier_id: Barrier number (0-15)
        count: Number of signals required to trigger the barrier.
               Typically set to (tile_num - 1) for all-to-all sync.

    Example:
        # Configure barrier 1 to require 51 signals (for 52 tiles)
        tile_num = l.get_tile_num()
        l.set_barrier_semaphore(1, tile_num - 1)

        # Now each tile can signal and wait
        l.synchronize(data, inter_sb=1)  # Each tile signals
        l.synchronize(None, inter_wb=1)  # Each tile waits for all signals
    """
    return _builder.create_set_barrier_semaphore(barrier_id, count)


# =============================================================================
# NOC Point-to-Point Operations (Synchronous)
# =============================================================================


@builtin
def noc_write(src, dst_addr, dst_tile, dst_loc="l2", _builder=None):
    """Write local L2 data to remote tile (synchronous).

    Args:
        src: Source tensor in local L2
        dst_addr: Destination address on remote tile
        dst_tile: Target tile ID or "broadcast"/"ring_next"/"ring_prev"/"hub"
        dst_loc: "l2" or "tcm"
    """
    return _builder.create_noc_write(src, dst_addr, dst_tile, dst_loc)


@builtin
def noc_read(l2_addr, src_addr, src_tile, src_loc="l2", tensor=None, _builder=None):
    """Read data from remote tile to local L2 (synchronous).

    Args:
        l2_addr: Local L2 destination address
        src_addr: Source address on remote tile
        src_tile: Source tile ID or "ring_next"/"ring_prev"
        src_loc: "l2" or "tcm"
        tensor: Reference tensor for type inference
    """
    return _builder.create_noc_read(l2_addr, src_addr, src_tile, src_loc, tensor)


# =============================================================================
# Tensor Unit Operations (GEMM)
# =============================================================================


@builtin
def gemm(l2_addr_out, a, b, l2_addr_a=None, l2_addr_b=None,
         trans_a=False, trans_b=False, accumulate=False, _builder=None):
    """Perform General Matrix Multiplication using Tensor Unit.

    Computes: output = A @ B (+ existing if accumulate)

    This operation uses the Tensor Unit hardware for matrix multiplication,
    which is more efficient than Vector Unit for matrix operations.

    Args:
        l2_addr_out: L2 address for output tensor
        a: Input tensor A (activation) - typically shape [K_high, M, K_low]
        b: Weight tensor B - typically shape [N_high, K_high, N_low, K_low]
           or tiled format [tile_n, tile_k, N_high, K_high, N_low, K_low]
        l2_addr_a: L2 address for input A (optional, use a's address if None)
        l2_addr_b: L2 address for weight B (optional)
        trans_a: Transpose A (default False)
        trans_b: Transpose B (default False)
        accumulate: Accumulate mode - output += A @ B (default False)
                   Used for K-dimension tiling where partial results accumulate

    Returns:
        Output tensor of shape [N_high, M, N_low]

    Example:
        # Single GEMM
        l_out = l.gemm(L2_OUT, l_input, weight)

        # K-tiled GEMM with accumulation
        for k_idx in range(tile_k_num):
            l_input_k = l.load(L2_IN, input[k_idx])
            w_k = weight[k_idx]
            accumulate = (k_idx > 0)  # First iter: new, rest: accumulate
            l_out = l.gemm(L2_OUT, l_input_k, w_k, accumulate=accumulate)
    """
    return _builder.create_gemm_op(l2_addr_out, a, b, l2_addr_a, l2_addr_b,
                                   trans_a, trans_b, accumulate)


# =============================================================================
# (Collective operations removed - implement manually with primitives)
# =============================================================================

# =============================================================================
# (Address Mapping removed - advanced feature)
# =============================================================================
