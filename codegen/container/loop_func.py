# system module
import threading

# standard module
import numpy as np
from typing import List, Dict

# self-build module
from AGOPS.codegen.container.param_container import ParamsCNTR
from AGOPS.codegen.container import CntrType
from AGOPS.utility import logger, NodeType, SHType, map_of_type, fp8_to_fp32, TCMRegion, Region2Name, SHType2Str, Str2Bytes
from AGOPS.lib import bf16skl


def load_shtensor_data(shtensor: object, compare: bool = False):
    val, val_gt = None, None
    if shtensor.dtype == SHType.bf16:
        cur_dtype = np.int16
    elif shtensor.dtype == SHType.fp8:
        cur_dtype = np.int8
    else:
        cur_dtype = map_of_type[shtensor.dtype]
    if shtensor.tile_map is None:
        if shtensor.dtype == SHType.bf16:
            val = np.array(bf16skl.bf16tofp32(np.fromfile(f'{shtensor.name}.bin', dtype=cur_dtype))).reshape(shtensor.shape)
            if compare:
                val_gt = np.array(bf16skl.bf16tofp32(np.fromfile(f'{shtensor.name}_gt.bin', dtype=cur_dtype))).reshape(shtensor.shape)
        elif shtensor.dtype == SHType.fp8:
            val = np.fromfile(f'{shtensor.name}.bin', dtype=cur_dtype).reshape(shtensor.shape)
            val = fp8_to_fp32(val, 7, 8, 23, 4, 3)
            if compare:
                val_gt = np.fromfile(f'{shtensor.name}_gt.bin', dtype=cur_dtype).reshape(shtensor.shape)
                val_gt = fp8_to_fp32(val_gt, 7, 8, 23, 4, 3)
        else:
            val = np.fromfile(f'{shtensor.name}.bin', dtype=cur_dtype).reshape(shtensor.shape)
            if compare:
                val_gt = np.fromfile(f'{shtensor.name}_gt.bin', dtype=cur_dtype).reshape(shtensor.shape)

    else:
        tmp_val_list, tmp_val_list_gt = [], []
        for i in range(shtensor.tile_map.tile_num):
            if shtensor.dtype == SHType.bf16:
                tmp = np.array(bf16skl.bf16tofp32(np.fromfile(f'{shtensor.name}_tile_{i}.bin', dtype=cur_dtype)))
                tmp_val_list.append(tmp)
                if compare:
                    tmp_gt = np.array(bf16skl.bf16tofp32(np.fromfile(f'{shtensor.name}_gt_tile_{i}.bin', dtype=cur_dtype)))
                    tmp_val_list_gt.append(tmp_gt)
            elif shtensor.dtype == SHType.fp8:
                tmp = np.fromfile(f'{shtensor.name}_tile_{i}.bin', dtype=cur_dtype)
                tmp = fp8_to_fp32(tmp, 7, 8, 23, 4, 3)
                tmp_val_list.append(tmp)
                if compare:
                    tmp_gt = np.fromfile(f'{shtensor.name}_gt_tile_{i}.bin', dtype=cur_dtype)
                    tmp_gt = fp8_to_fp32(tmp_gt, 7, 8, 23, 4, 3)
                    tmp_val_list_gt.append(tmp_gt)
            else:
                tmp = np.fromfile(f'{shtensor.name}_tile_{i}.bin', dtype=cur_dtype)
                tmp_val_list.append(tmp)
                if compare:
                    tmp_gt = np.fromfile(f'{shtensor.name}_gt_tile_{i}.bin', dtype=cur_dtype)
                    tmp_val_list_gt.append(tmp_gt)
        if tmp_val_list:
            val = np.concatenate(tmp_val_list, shtensor.tile_map.axis).reshape(shtensor.shape)
            if compare:
                val_gt = np.concatenate(tmp_val_list_gt, shtensor.tile_map.axis).reshape(shtensor.shape)

    return val, val_gt
