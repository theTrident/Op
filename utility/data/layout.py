import numpy as np
import torch


def npu_feature_to_torch(array: torch.Tensor, batch: int = 1, head: int = 1, tile_parallelism: bool = False) -> torch.Tensor:
    """
    Rearranges tensor data based on head and tile_parallelism parameters.
    
    Args:
        array: Input numpy array, expected shape (t,k,m,c16)
        batch: Batch size, default 1
        head: Number of attention heads, default 1
        tile_parallelism: Whether to use tiled parallel mode, default False
    
    Returns:
        Rearranged numpy array
    """
    # Validate input
    if not isinstance(array, torch.Tensor):
        raise TypeError("Input must be a numpy array")

    c16 = 16

    # Extract shape information
    t, k_pie, m, c16 = array.shape

    # Adjust data layout based on head parameter
    if head != 1:
        k_per_head = k_pie // head
        reshaped = array.reshape(t, head, k_per_head, m, c16)

        if tile_parallelism:
            return reshaped.permute(0, 1, 3, 2, 4).reshape(t, head, m, -1)
        else:
            return reshaped.permute(1, 3, 0, 2, 4).reshape(head, m, -1)
    else:
        if tile_parallelism:
            return array.permute(0, 2, 1, 3).reshape(t, m, -1)
        else:
            return array.permute(2, 0, 1, 3).reshape(m, -1)


def torch_feature_to_npu(array: torch.Tensor, use_bf16: bool = True) -> np.ndarray:
    """
    Arrange torch Tensor to npu ndarray.
    
    Args:
        array: Input torch tensor, expected shape (t,h, m, k)
        head: Number of attention heads, default 1

    Returns:
        Rearranged numpy array
    """
    # Validate input
    if not isinstance(array, torch.Tensor):
        raise TypeError("Input must be a torch tensor")
    assert len(array.shape) == 4, 'invalid input shape'
    t, h, m, k = array.shape
    n1 = array.reshape(t, h, m, k // 16, 16)
    n2 = n1.permute(0, 1, 3, 2, 4)
    if use_bf16:
        n2 = n2.to(torch.float32)
    return n2.numpy().copy()


def npu_batch_weight_trans(array: torch.Tensor, use_batch: bool = False) -> torch.Tensor:
    if use_batch:
        t, h, n_pie, k_pie, n16, k16 = array.shape
        n1 = array.permute(0, 1, 2, 4, 3, 5)
        n2 = n1.reshape(t, h, n_pie * n16, k_pie * k16)
    else:
        t, n_pie, k_pie, n16, k16 = array.shape
        n1 = array.permute(1, 3, 0, 2, 4)
        n2 = n1.reshape(n_pie * n16, k_pie * k16)
    return n2
