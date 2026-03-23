# system module

# standard module
from typing import List

# self-build module
from AGOPS.codegen.base import SHTensorType, FileName
from AGOPS.codegen.container import Container, CntrType
from AGOPS.codegen.container.param_container import ParamsCNTR
from AGOPS.utility import TCMName


class RuntimeCNTR(Container):

    def __init__(self, params: ParamsCNTR) -> None:
        super().__init__()
        self.cntr_type = CntrType.Runtime
        # data
        self.head_info: List[str] = None
        self.offset_info: List[str] = None
        self.input_map: dict = None
        self.input_info: List[str] = None
        self.output_map: dict = None
        self.output_info: List[str] = None
        self.dump_map: dict = None
        self.dump_info: List[str] = None
        self.tail_info: List[str] = None
        # path
        self.runtime_file = "runtime.cfg"
        self.profiler_file = "profiler.rpt"
        self.tile_file = "tile.map"
        # init
        self._load_params_info(params)
        self._init_runtime_info()

    # Public
    def save(self, quantize="BF16"):
        self._convert_input_map_to_info()
        self._convert_output_map_to_info(quantize)
        self._convert_dump_map_to_info()
        self._save_to_file()

    # Private
    def _load_params_info(self, params: ParamsCNTR):
        self.is_dyna = params.hparams.is_dyna
        self.dump = params.cparams.dump
        self.tile_env = params.cparams.tile_env
        self.tile_num = params.cparams.tile_num
        self.tile_map = params.cparams.tile_map
        self.tcm_size = params.cparams.tcm_size
        self.x = params.cparams.x
        self.y = params.cparams.y
        if params.mparams.is_share:
            self.share_prefix = f"../"
        else:
            self.share_prefix = ""

    def _init_runtime_info(self):
        self._init_head_info()
        self._init_offset_info()
        self._init_input_info()
        self._init_output_info()
        self._init_dump_info()
        self._init_tail_info()

    def _convert_input_map_to_info(self):
        if self.input_map is None:
            return
        # name, (addr, tile, type)
        for tcm_name, tcm_info in self.input_map.items():
            self.add_input_info(f"# input-{tcm_name}")
            for name, (addr, tile, ptype) in tcm_info.items():
                if ptype == SHTensorType.StatTensor:
                    if tile == "-1":
                        self.add_input_info(f"bin_path={self.share_prefix}{name}.bin")
                    else:
                        self.add_input_info(f"bin_path[{tile}]={self.share_prefix}{name}_tile_*.bin")
                else:
                    if tile == "-1":
                        self.add_input_info(f"bin_path={name}.bin")
                    else:
                        self.add_input_info(f"bin_path[{tile}]={name}_tile_*.bin")
                self.add_input_info(f"bin_addr={addr}")
                self.add_input_info(f"bin_offset={tcm_name}")

    def _convert_output_map_to_info(self, quantize: str):
        if self.output_map is None:
            return
        # name, (addr, tile, size, compare)
        for tcm_name, tcm_info in self.output_map.items():
            self.add_output_info(f"# output-{tcm_name}")
            for name, (addr, tile, size, compare) in tcm_info.items():
                if compare:
                    if tile == "-1":
                        self.add_output_info("check_output=1")
                        self.add_output_info(f"gt_path={name}_gt.bin")
                    else:
                        self.add_output_info(f"check_output[{tile}]=1")
                        self.add_output_info(f"gt_path={name}_gt_tile_*.bin")
                    self.add_output_info(f"gt_size={size}")
                    if quantize == "BF16":
                        self.add_output_info("gt_fmt = 1\ndiff_limit = 0\ndiff_rate = 1")
                else:
                    if tile == "-1":
                        self.add_output_info("check_output=0")
                    else:
                        self.add_output_info(f"check_output[{tile}]=0")
                if tile == "-1":
                    self.add_output_info(f"out_path={name}.bin")
                else:
                    self.add_output_info(f"out_path={name}_tile_*.bin")
                self.add_output_info(f"out_size={size}")
                self.add_output_info(f"out_addr={addr}")
                self.add_output_info(f"out_offset={tcm_name}")

    def _convert_dump_map_to_info(self):
        # name, (tile, state)
        if self.dump_map is None:
            return
        for name, (tile, state) in self.dump_map.items():
            if state:
                if tile == "-1":
                    self.add_dump_info(f"debug_dump_file=\"{name}.bin\"")
                else:
                    self.add_dump_info(f"debug_dump_file[{tile}]=\"{name}_tile_*.bin\"")
            else:
                if tile == "-1":
                    self.add_dump_info(f"# debug_dump_file=\"{name}.bin\"")
                else:
                    self.add_dump_info(f"# debug_dump_file[{tile}]=\"{name}_tile_*.bin\"")

    def _save_to_file(self):
        with open(self.runtime_file, 'w') as f:
            f.write('\n'.join(self.head_info) + "\n\n")
            f.write('\n'.join(self.offset_info) + "\n\n")
            f.write('\n'.join(self.input_info) + "\n\n")
            f.write('\n'.join(self.output_info) + "\n\n")
            f.write('\n'.join(self.dump_info) + "\n\n")
            f.write('\n'.join(self.tail_info) + "\n\n")
        tile_map = '\n'.join(self.tile_map)
        with open(self.tile_file, 'w') as f:
            f.write(tile_map)

    def _init_head_info(self):
        self.add_head_info("## head_info")
        self.add_head_info(f"TILE_Y_NUM={self.y}")
        self.add_head_info(f"TILE_X_NUM={self.x}")
        self.add_head_info(f"tcm_size={self.tcm_size}")
        self.add_head_info(f"tile_map={self.tile_file}")
        self.add_head_info(f"inst_path={self.share_prefix}{FileName.inst_name}.bin")

    def _init_offset_info(self):
        self.add_offset_info("## offset_info")
        self.add_offset_info("offset_enable=1")

    def _init_input_info(self):
        self.add_input_info("## input_info")

    def _init_output_info(self):
        self.add_output_info("## output_info")

    def _init_dump_info(self):
        self.add_dump_info("## dump_info")

    def _init_tail_info(self):
        self.add_tail_info("## tail_info")
        self.add_tail_info(f"profiler_path={self.profiler_file}")
        self.add_tail_info(f"timeout_cycle={100000}")

    # Base-add-api
    def add_head_info(self, content: str):
        if self.head_info is None:
            self.head_info = []
        self.head_info.append(content)

    def add_offset_info(self, content: str):
        if self.offset_info is None:
            self.offset_info = []
        self.offset_info.append(content)

    def add_input_map(self, tcm_name: TCMName, name: str, addr, tile, ptype: SHTensorType):
        if self.input_map is None:
            self.input_map = {TCMName.Offline: {}, TCMName.Online: {}, TCMName.KVcache: {}, TCMName.Custom: {}, TCMName.Config: {}}
        assert tcm_name in self.input_map
        if isinstance(addr, int):
            addr = hex(addr)
        if isinstance(tile, int):
            tile = str(tile)
        # if name in self.input_map[tcm_name]:
        #     assert self.input_map[tcm_name][name] == [addr, tile, ptype]
        # else:
        self.input_map[tcm_name][name] = [addr, tile, ptype]

    def add_input_info(self, content: str):
        if self.input_info is None:
            self.input_info = []
        self.input_info.append(content)

    def add_output_map(self, tcm_name: TCMName, name: str, addr, tile, size, compare: bool = False):
        if self.output_map is None:
            self.output_map = {
                TCMName.Offline: {},
                TCMName.Online: {},
                TCMName.KVcache: {},
                TCMName.Custom: {},
            }
        assert tcm_name in self.output_map
        if isinstance(addr, int):
            addr = hex(addr)
        if isinstance(tile, int):
            tile = str(tile)
        if isinstance(size, int):
            size = hex(size)
        # if name in self.output_map[tcm_name]:
        #     assert self.output_map[tcm_name][name] == [addr, tile, size, compare]
        # else:
        self.output_map[tcm_name][name] = [addr, tile, size, compare]

    def add_output_info(self, content: str):
        if self.output_info is None:
            self.output_info = []
        self.output_info.append(content)

    def add_dump_map(self, name: str, tile: str, state: bool = True):
        if self.dump_map is None:
            self.dump_map = {}
        if name in self.dump_map:
            assert self.dump_map[name] == [tile, state]
        else:
            self.dump_map[name] = [tile, state]

    def add_dump_info(self, content: str):
        if self.dump_info is None:
            self.dump_info = []
        self.dump_info.append(content)

    def add_tail_info(self, content: str):
        if self.tail_info is None:
            self.tail_info = []
        self.tail_info.append(content)

    def clear(self):
        self.input_info = None
        self.output_info = None
        self.dump_info = None
        self._init_input_info()
        self._init_output_info()
        self._init_dump_info()