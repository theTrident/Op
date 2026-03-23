"""
DMA Wrapper - Verify RDMA/WDMA/TDMA operations
"""
from typing import List

import numpy as np

from AGOPS.utility import SHTensor
from AGOPS.engine.core import read_data, write_data_to_bin


def rdma_copy(in_list: List[SHTensor], out_list: List[SHTensor], attrs: dict = None):
    """
    RDMA linear copy verification.
    Verify data copy from TCM to L2 is correct.
    
    Args:
        in_list: input tensor list, in_list[0] is source data (TCM)
        out_list: output tensor list, out_list[0] is destination data (L2)
        attrs: attribute dict
    """
    # Read input data (read_data converts bf16 to fp32)
    data_list = read_data(in_list)
    input_data = data_list[0]
    
    # RDMA linear copy: output = input
    output_data = input_data.copy()
    
    # Write ground truth (write_data_to_bin converts fp32 back to bf16)
    write_data_to_bin(output_data, out_list[0])


def generate_causal_mask_gt(
    output_tensor: SHTensor,
    m_value: int,
    n_value: int,
    value0: float,
    value1: float,
    init_index: int = 0,
    left_index: int = 0,
    right_index: int | None = None,
):
    """
    Generate causal mask (lower-triangular) ground truth, based on DB500_TDMA.md.

    According to the TDMA triangular matrix generation logic:
    - When j <= index and j >= left_index and j <= right_index, fill with value1
    - Otherwise fill with value0
    - After finishing each row, index += 1

    Args:
        output_tensor: output tensor descriptor
        m_value: number of rows
        n_value: number of columns (element count)
        value0: default value (masked region)
        value1: valid value (non-masked region)
        init_index: initial index value
        left_index: left boundary index
        right_index: right boundary index (if None, defaults to n_value - 1)
    """
    if right_index is None:
        right_index = n_value - 1

    # Generate causal mask matrix in fp32 domain
    mask = np.zeros((m_value, n_value), dtype=np.float32)

    index = init_index
    for i in range(m_value):
        for j in range(n_value):
            if j <= index and j >= left_index and j <= right_index:
                mask[i, j] = value1
            else:
                mask[i, j] = value0
        index += 1

    # Write ground truth using engine IO helper (handles bf16 conversion & bin naming)
    write_data_to_bin(mask, output_tensor)

    return mask


def generate_sliding_window_mask_gt(
    output_tensor: SHTensor,
    m_value: int,
    n_value: int,
    value0: float,
    value1: float,
    slide_window: int,
    right_index: int | None = None,
):
    """
    Generate sliding-window mask ground truth, based on DB500_TDMA.md.

    In sliding-window attention, each position can only attend to the previous
    `slide_window` positions.

    Condition (element-wise):
        if j <= index and j >= max(0, index - slide_window + 1) and j < right_index:
            value1
        else:
            value0

    Args:
        output_tensor: output tensor descriptor
        m_value: number of rows
        n_value: number of columns (element count)
        value0: default value (masked region)
        value1: valid value (non-masked region)
        slide_window: sliding window size
        right_index: right boundary index (if None, defaults to n_value)
    """
    if right_index is None:
        right_index = n_value

    mask = np.zeros((m_value, n_value), dtype=np.float32)
    index = 0
    for i in range(m_value):
        for j in range(n_value):
            if j <= index and j >= max(0, index - slide_window + 1) and j < right_index:
                mask[i, j] = value1
            else:
                mask[i, j] = value0
        index += 1

    write_data_to_bin(mask, output_tensor)

    return mask
