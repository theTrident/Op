from typing import List
import numpy as np
import torch
from AGOPS.utility import SHTensor, SHType, SHArray
from AGOPS.lib import bf16skl


def write_data_to_bin(res: np.ndarray, out: SHTensor):
    out.value = SHArray.from_ndarray(res, out.dtype)
    if out.dtype == SHType.bf16:
        out.value = SHArray.from_ndarray(res, SHType.fp32)
        out.as_type(SHType.bf16)
    out.to_bin('_gt')


def read_data(tensor_list: List[SHTensor], attrs: dict = {}, use_torch: bool = False):
    res = []
    for i, t in enumerate(tensor_list):
        arr = t.from_bin().get_value_as_ndarray()
        if t.dtype == SHType.bf16:
            arr = bf16skl.bf16tofp32(arr)
        elif t.dtype == SHType.int4:
            tmp1 = arr & 0xf
            tmp1[tmp1 > 7] = tmp1[tmp1 > 7] | (0xf << 4)
            tmp1 = tmp1.astype(np.int8)
            tmp1 = tmp1.reshape(-1, 1)
            tmp2 = arr >> 4
            tmp2 = tmp2.reshape(-1, 1)
            arr = np.concatenate((tmp1, tmp2), -1)
        reshape_array = arr.reshape(tensor_list[i].shape)
        if use_torch:
            reshape_array = torch.from_numpy(reshape_array)
            if t.dtype == SHType.bf16:
                reshape_array = reshape_array.to(torch.bfloat16)
        res.append(reshape_array)
    return res
