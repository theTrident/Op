# system module
import os
# standard module
import numpy as np

# self-build module
from AGOPS.codegen.base import get_tile_slice_by_id, FileName, SHTensorType
from AGOPS.codegen.container import ParamsCNTR, OpCNTR, RuntimeCNTR
from AGOPS.utility import BufferType, clear_op_vars, \
    TCMName, TCMOffset_List, Region2Name, SHTensor, logger
from AGOPS.utility import search_vars_list


class RuntimeManager:

    def __init__(self, params: ParamsCNTR) -> None:
        # data
        self.rt_cntr = RuntimeCNTR(params)
        # init
        self._load_params_info(params)

    # Public

    ## Operator
    def build_base_info(self, op_cntr: OpCNTR, var_dict: dict, model_offset: dict, cfg_addr: int, compare: bool = True):
        self._save_model_offset_info(model_offset)
        self._save_config_info(cfg_addr=cfg_addr)
        self._save_op_cntr(op_cntr, var_dict, compare)
        self.rt_cntr.save()

    # Private
    ## Model
    def _load_params_info(self, params: ParamsCNTR):
        self.is_dyna = params.hparams.is_dyna
        self.tile_num = params.cparams.tile_num
        self.dump = params.cparams.dump
        self.tcm_size = params.cparams.tcm_size

    def _save_model_offset_info(self, model_offset: dict):
        for key, val in model_offset.items():
            if key not in TCMOffset_List:
                continue
            assert val <= int(self.tcm_size, 16), logger.error(f"TCM-Size ({self.tcm_size}) is not enough!!!")
            self.rt_cntr.add_offset_info(f"{key}={hex(val)}")

    def _save_config_info(self, cfg_addr: int = None):
        if cfg_addr is None:
            cfg_addr = 0
        # graph_cfg
        self.rt_cntr.add_input_map(tcm_name=TCMName.Config, name=FileName.cfg_name, addr=cfg_addr, tile="-1", ptype=SHTensorType.StatTensor)

    def _save_shtensor_info(self, io_type: str, tensor: SHTensor, name: str, addr: int = None, \
        ptype: SHTensorType = None, compare: bool = False):

        assert io_type in ['input', 'output', 'dump']
        if tensor.__class__.__name__ != "SHTensor":
            return
        if tensor.loc == BufferType.L2:
            addr += 0xf0400000
        if tensor.tile_map is None:
            tile_id_list = ["-1"]
        else:
            tile_id_list = tensor.tile_map.tile_id_list
        tile_slice_list = get_tile_slice_by_id(tile_id_list)
        tcm_name = Region2Name[tensor.tcm_region]
        if io_type == 'input':
            runtime_api = self.rt_cntr.add_input_map
            for tile_id in tile_slice_list:
                runtime_api(tcm_name, name, addr, tile_id, ptype)
        elif io_type == 'output':
            runtime_api = self.rt_cntr.add_output_map
            if tensor.tile_map is None:
                tile_id = "-1"
                shape = list(tensor.shape)
                size = int(np.prod(shape) * tensor.ele_bytes)
                runtime_api(tcm_name, name, addr, tile_id, size, compare)
            else:
                shape = list(tensor.shape)
                shape[tensor.tile_map.axis] = 1
                size = hex(int(np.prod(shape) * tensor.ele_bytes))
                tile_slice_list = get_tile_slice_by_id(tile_id_list)
                for tile_id in tile_slice_list:
                    runtime_api(tcm_name, name, addr, tile_id, size, compare)
        else:
            runtime_api = self.rt_cntr.add_dump_map
            if tensor.tile_map is None:
                
                tile_id = "-1"
                runtime_api(name, tile_id)
            else:
                tile_slice_list = get_tile_slice_by_id(tile_id_list)
                for tile_id in tile_slice_list:
                    runtime_api(name, tile_id)

    ## Operator
    def _save_op_cntr(self, op_cntr: OpCNTR, var_dict: dict, compare: bool = False):
        # tile_map
        # self.rt_cntr.add_input_map(TCMName.Online, "tile_map", 0, tile = "-1", ptype = SHTensorType.DynaTensorIn)

        # var
        if 'AGOPS_REBORN' in os.environ and os.environ['AGOPS_REBORN'] == "1":
            ...
        else:
            vars_list = search_vars_list(op_cntr)
            var2addr = match_vars_addr(vars_list, op_cntr.vars_address)
            for var_name, var_addr in var2addr.items():
                self.rt_cntr.add_input_map(TCMName.Online, var_name, var_addr, tile = "-1", ptype = SHTensorType.DynaTensorIn)
        # in_ptr_list, out_ptr_list = search_ptr_list(op_cntr)
        # for ptr_tensor in in_ptr_list:
        #     self._save_shtensor_info('input', ptr_tensor, ptr_tensor.name, ptr_tensor.addr, SHTensorType.DynaTensorIn)
        # for ptr_tensor in out_ptr_list:
        #     self._save_shtensor_info('output', ptr_tensor, ptr_tensor.name, ptr_tensor.addr, SHTensorType.DynaTensorIn, compare)
        
        # clear-vars
        op_cntr_no_dyna = clear_op_vars(op_cntr, var_dict)
        # input
        for cur_tensor in op_cntr_no_dyna.input_tensors:
            self._save_shtensor_info('input', cur_tensor, cur_tensor.name, cur_tensor.addr, SHTensorType.DynaTensorIn)
            if cur_tensor.__class__.__name__ == "SHTensor" and hasattr(cur_tensor, "var"):
                self.rt_cntr.add_input_map(TCMName.Online, cur_tensor.var.label, var_dict[cur_tensor.var.label], tile = "-1", ptype = SHTensorType.DynaTensorIn)                
        # output
        for cur_tensor in op_cntr_no_dyna.output_tensors:
            if cur_tensor.__class__.__name__ != "ListTensor":
                self._save_shtensor_info('output', cur_tensor, cur_tensor.name, cur_tensor.addr, SHTensorType.DynaTensorIn, compare)

    def clear(self):
        self.rt_cntr.clear()

def match_vars_addr(vars_list, vars_address):
    vars_info = {}
    for idx, cur_var in enumerate(vars_list):
        vars_info[cur_var.label] = vars_address[idx]
    return vars_info