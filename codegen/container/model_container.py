# system module
import os
import subprocess

# standard module
import numpy as np
import json

# self-build module
from AGOPS.graph_compiler.gencode.base import TCMName, Type2Str, Str2Bytes, load_config, BinFileInfo
from AGOPS.graph_compiler.gencode.container import Container, CntrType
from AGOPS.graph_compiler.utils import custom_encoder


class ModelCNTR(Container):

    def __init__(self, name, is_dyna=False) -> None:
        super().__init__()
        self.cntr_type = CntrType.Model
        self.is_dyna = is_dyna
        self.version = "0.1"
        self.name = name
        config_info = load_config()
        self.tile_env = int(os.getenv('TILE_NUM'))
        self.tile_num = config_info['tile'][f'tile_env_{self.tile_env}']["tile_num"]
        self.file_path = "agic_module.json"

    def collect_io_info(self, inputs, outputs):
        if self.is_dyna:
            custom_map = {}
        else:
            custom_map = json.load(open('custom_map.json', 'r'))
        dynamic_map = json.load(open('dynamic_map.json', 'r'))
        self.input_info = self._get_model_io_info(inputs, custom_map, dynamic_map)
        self.output_info = self._get_model_io_info(outputs, custom_map, dynamic_map)

    def _get_model_io_info(self, io_list, custom_map, dynamic_map):
        io_info = {}
        for name, (tensor, state) in io_list.items():
            if not state:
                continue
            cur_info = {}
            cur_info['name'] = name
            cur_info['shape'] = tensor.npu_shape
            cur_info['dtype'] = Type2Str[tensor.dtype]
            if self.is_dyna:
                cur_info['slot_id'] = dynamic_map[name] if name in dynamic_map else None
            else:
                cur_info['size'] = int(Str2Bytes[cur_info['dtype']] * np.prod(cur_info['shape']))
                cur_info['addr'] = custom_map[name] if name in custom_map else None
            cur_info['region'] = TCMName.Custom
            if cur_info['shape'][0] == self.tile_num:
                cur_info['tile'] = list(range(self.tile_num))
            else:
                cur_info['tile'] = [-1]
            io_info[name] = cur_info
        return io_info

    def collect_inst_and_region_info(self, inst_path, cfg_path, offline_size=0, online_size=0, custom_size=0):
        self.inst_info, self.cfg_info, self.tile_info = self._get_inst_info(inst_path, cfg_path)
        self.region_info = self._get_region_info(inst_path, cfg_path, offline_size, online_size, custom_size)

    def _get_inst_info(self, inst_path, cfg_path):
        assert os.path.isfile(inst_path) and os.path.isfile(cfg_path)
        inst_info = {}
        inst_info['name'] = "test"
        inst_info['size'] = os.path.getsize(inst_path)
        inst_info['addr'] = 0
        inst_info['region'] = TCMName.Inst
        inst_info['tile'] = [-1]
        cfg_info = {}
        cfg_info['name'] = f"{BinFileInfo.cfg_name}"
        cfg_info['size'] = os.path.getsize(cfg_path)
        cfg_info['addr'] = 0
        cfg_info['region'] = TCMName.Config
        cfg_info['tile'] = [-1]
        tile_info = {}
        tile_info['name'] = f"{BinFileInfo.map_name}"
        tile_info['shape'] = [64]
        tile_info['dtype'] = 'uint32'
        tile_info['size'] = 256
        tile_info['addr'] = 0
        tile_info['region'] = TCMName.Offline
        tile_info['tile'] = [-1]
        return inst_info, cfg_info, tile_info

    def _get_region_info(self, inst_path, cfg_path, offline_size, online_size, custom_size=0):
        assert os.path.isfile(inst_path) and os.path.isfile(cfg_path)
        model_size, model_map = {}, {}
        if self.is_dyna:
            model_size[TCMName.Inst] = int(np.ceil(os.path.getsize(inst_path) / 4096) * 4096)
            model_size[TCMName.Config] = int(np.ceil(os.path.getsize(cfg_path) / 4096) * 4096)
            model_size[TCMName.Custom] = int(np.ceil(offline_size / 128) * 128)
            model_size[TCMName.Offline] = int(np.ceil(offline_size / 128) * 128)
            model_size[TCMName.Online] = int(np.ceil(online_size / 128) * 128)
            model_size[TCMName.KVcache] = int(np.ceil(online_size / 128) * 128)
            model_map[TCMName.Custom] = TCMName.Offline
            model_map[TCMName.KVcache] = TCMName.Online
        else:
            model_size[TCMName.Inst] = int(np.ceil(os.path.getsize(inst_path) / 4096) * 4096)
            model_size[TCMName.Config] = int(np.ceil(os.path.getsize(cfg_path) / 4096) * 4096)
            model_size[TCMName.Custom] = int(np.ceil(custom_size / 128) * 128)
            model_size[TCMName.Offline] = int(np.ceil(offline_size / 128) * 128)
            model_size[TCMName.Online] = int(np.ceil(online_size / 128) * 128)
            model_size[TCMName.KVcache] = 0
        region_info = {}
        region_info['size'] = model_size
        region_info['map'] = model_map
        return region_info

    def collect_tensor_info(self, online_dict, offline_dict):
        self.online_dict = online_dict
        self.offline_dict = offline_dict

    def build(self, is_model=False, share_dir=None):
        model_info = {}
        model_info['version'] = self.version
        model_info['name'] = self.name
        model_info['tile_num'] = self.tile_env
        model_info['input'] = list(self.input_info.values())
        model_info['output'] = list(self.output_info.values())
        model_info['const'] = list(self.offline_dict.values())
        model_info['inst'] = self.inst_info
        model_info['cfg'] = self.cfg_info
        model_info['tile_map'] = self.tile_info
        model_info['region_info'] = self.region_info
        json.dump(model_info, open(self.file_path, 'w'), indent=4, default=custom_encoder)
        if is_model:
            subprocess.run(f"mv {self.file_path} {share_dir}", shell=True)
