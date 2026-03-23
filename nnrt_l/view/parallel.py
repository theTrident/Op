"""Parallel view operations."""

from .tools import builtin


@builtin
def parallel(parallel_tensor, axis, tile_num=52, _builder=None):
    """Create a tile-level parallel region over tensors along specified axes.
    
    Args:
        parallel_tensor: Tensor(s) to parallelize
        axis: Axis/axes to tile along
        tile_num: Number of tiles (default: 52)
    """
    return _builder.create_parallel(parallel_tensor, axis, tile_num, level="tile")


@builtin
def core_parallel(parallel_tensor, axis, core_num=4, _builder=None):
    """Create a core-level parallel region over tensors along specified axes.
    
    Args:
        parallel_tensor: Tensor(s) to parallelize
        axis: Axis/axes to tile along
        core_num: Number of cores (default: 4)
    """
    return _builder.create_parallel(parallel_tensor, axis, core_num, level="core")
