# system module

# standard module
import numpy as np

# self-build module
from AGOPS.codegen.base import compare_core, FileName, var_to_bin
from AGOPS.codegen.container import ParamsCNTR, OpCNTR ,load_shtensor_data
from AGOPS.utility import SHType, SHType2Str, fp32_to_fp8
from AGOPS.lib import bf16skl
from AGOPS.codegen.base.dyna_vars import BaseVars


class BinManager:

    def __init__(self, params: ParamsCNTR) -> None:
        # extern
        self.kvcache_plugin: KVCachePlugin = None
        # init
        self._load_params_info(params)

    # Public
    ## Model-codegen

    def save_tile_to_bin(self):
        # tile_map
        tile_map = [int(tile_id, 16) for tile_id in self.tile_map]
        var_to_bin(f"{FileName.tile_name}", tile_map)

    # Private
    def _load_params_info(self, params: ParamsCNTR):
        self.is_dyna = params.hparams.is_dyna
        self.is_kvcache = params.hparams.is_kvcache
        self.tile_env = params.cparams.tile_env
        self.tile_num = params.cparams.tile_num
        self.tile_map = params.cparams.tile_map
        self.dump = params.cparams.dump
        self.block_num = params.mparams.block_num
        self.const_path = params.mparams.const_path
        self.simu_path = params.mparams.simu_path
        self.engine_path = params.mparams.engine_path
        self.ground_path = params.mparams.ground_path

    @staticmethod
    def load_cntr_outs_from_bin(op_cntr: OpCNTR, compare: bool = False):
        output2npz, outputgt2npz = {}, {}
        for cur_shtensor in op_cntr.output_tensors:
            if cur_shtensor.__class__.__name__ != "ListTensor":
                val, val_gt = load_shtensor_data(cur_shtensor, compare=compare)
                if val is not None:
                    output2npz[cur_shtensor.name] = val
                if val_gt is not None:
                    outputgt2npz[cur_shtensor.name] = val_gt
        if compare:
            return compare_core(output2npz, outputgt2npz, key_val=['SIMU', "ENGI"])
        return output2npz
