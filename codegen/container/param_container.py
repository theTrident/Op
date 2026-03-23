# system module
import os

# standard module
from typing import List

# self-build module
from AGOPS.codegen.base import FileName, load_compiler_config
from AGOPS.codegen.container import Container, CntrType


class ParamsCNTR(Container):

    def __init__(self, name: str, is_share: bool = False) -> None:
        super().__init__()
        self.cntr_type = CntrType.Params
        # data
        self.hparams = HyperParams()
        self.cparams = CommonParams()
        self.mparams = ModelParams()
        # init
        self._init_params_info(name, is_share)

    # Private
    def _init_params_info(self, name: str, is_share: bool = False):
        self._init_cparams_info()
        self._init_mparams_info(name, is_share)

    def _init_cparams_info(self):
        config_info = load_compiler_config()
        ## env
        chip_env = int(os.getenv("CHIP_NUM", 1))
        tile_env = int(os.getenv("TILE_NUM", 52))
        self.cparams.set_env_info(chip_env, tile_env)
        ## function
        dump = config_info["function"]["dump"]
        self.cparams.set_function_info(dump)
        ## debug
        start_op = config_info["debug"]["start_op"]
        end_op = config_info["debug"]["end_op"]
        self.cparams.set_debug_info(start_op, end_op)
        ## tile
        tile_num = config_info["tile"][f"tile_env_{tile_env}"]["tile_num"]
        if tile_num == 52:
            tcm_size = config_info['memory']['tcm_size']
        else:
            tcm_size = config_info['memory']['tcm_size_pld']
        tile_map = config_info['tile'][f'tile_env_{tile_env}']['tile_map'][f'chip_env_{chip_env}']
        x = config_info['tile'][f'tile_env_{tile_env}']['x']
        y = config_info['tile'][f'tile_env_{tile_env}']['y']
        self.cparams.set_tile_info(tcm_size, tile_num, tile_map, x, y)

    def _init_mparams_info(self, name: str, is_share: bool = False):
        ## common
        if is_share:
            share_dir = f"share_data_{name}"
            run_dir = share_dir
            self.mparams.set_common_info(name, is_share, share_dir, run_dir)
        else:
            self.mparams.set_common_info(name, is_share)
        ## path
        simu_path = f"{FileName.simu_name}.npz"
        engine_path = f"{FileName.engine_name}.npz"
        self.mparams.set_path_info(simu_path=simu_path, engine_path=engine_path)


class HyperParams():

    def __init__(self) -> None:
        # data
        self.is_dyna: bool = None
        self.is_kvcache: bool = None
        self.is_fold: bool = None

    # Base-set-api
    def set_info(self, is_dyna: bool = None, is_kvcache: bool = None, is_fold: bool = None):
        if is_dyna is not None:
            assert self.is_dyna is None and isinstance(is_dyna, bool)
            self.is_dyna = is_dyna
        if is_kvcache is not None:
            assert self.is_kvcache is None and isinstance(is_kvcache, bool)
            self.is_kvcache = is_kvcache
        if is_fold is not None:
            assert self.is_fold is None and isinstance(is_fold, bool)
            self.is_fold = is_fold


class CommonParams():

    def __init__(self) -> None:
        # data
        ## env
        self.chip_env: int = None
        self.tile_env: int = None
        ## function
        self.dump: int = None
        ## debug
        self.start_op: str = None
        self.end_op: str = None
        ## tile
        self.tcm_size: str = None
        self.tile_num: int = None
        self.tile_map: List[str] = None
        self.x: int = None
        self.y: int = None

    # Base-set-api
    def set_env_info(self, chip_env: int = None, tile_env: int = None):
        if chip_env is not None:
            assert self.chip_env is None and isinstance(chip_env, int)
            self.chip_env = chip_env
        if tile_env is not None:
            assert self.tile_env is None and isinstance(tile_env, int)
            self.tile_env = tile_env

    def set_function_info(self, dump: int = None):
        if dump is not None:
            assert self.dump is None and isinstance(dump, int)
            self.dump = dump

    def set_debug_info(self, start_op: str = None, end_op: str = None):
        if start_op is not None:
            assert self.start_op is None and isinstance(start_op, str)
            self.start_op = start_op
        if end_op is not None:
            assert self.end_op is None and isinstance(end_op, str)
            self.end_op = end_op

    def set_tile_info(self, tcm_size: str = None, tile_num: int = None, \
            tile_map: List[str] = None, x: int = None, y: int = None):
        if tcm_size is not None:
            assert self.tcm_size is None and isinstance(tcm_size, str)
            self.tcm_size = tcm_size
        if tile_num is not None:
            assert self.tile_num is None and isinstance(tile_num, int)
            self.tile_num = tile_num
        if tile_map is not None:
            assert self.tile_map is None and isinstance(tile_map, list)
            self.tile_map = tile_map
        if x is not None:
            assert self.x is None and isinstance(x, int)
            self.x = x
        if y is not None:
            assert self.y is None and isinstance(y, int)
            self.y = y


class ModelParams():

    def __init__(self) -> None:
        # data
        ## common
        self.name: str = None
        self.is_share: bool = None
        self.share_dir: str = None
        self.run_dir: str = None
        ## path
        self.simu_path: str = None
        self.engine_path: str = None
        self.ground_path: str = None
        self.const_path: str = None
        ## extra
        self.block_num: int = None
        self.block_size: int = None
        self.kvcahce_K: int = None
        self.dyna_vars: object = None

    # Base-set/update-api
    def set_common_info(self, name: str = None, is_share: bool = None, share_dir: str = None, run_dir: str = None):
        if name is not None:
            assert self.name is None and isinstance(name, str)
            self.name = name
        if is_share is not None:
            assert self.is_share is None and isinstance(is_share, bool)
            self.is_share = is_share
        if share_dir is not None:
            assert self.share_dir is None and isinstance(share_dir, str)
            self.share_dir = share_dir
        if run_dir is not None:
            assert self.run_dir is None and isinstance(run_dir, str)
            self.run_dir = run_dir

    def update_common_info(self, name: str = None, is_share: bool = None, share_dir: str = None, run_dir: str = None):
        if name is not None:
            assert self.name is not None and isinstance(name, str)
            self.name = name
        if is_share is not None:
            assert self.is_share is not None and isinstance(is_share, bool)
            self.is_share = is_share
        if share_dir is not None:
            assert self.share_dir is not None and isinstance(share_dir, str)
            self.share_dir = share_dir
        if run_dir is not None:
            assert self.run_dir is not None and isinstance(run_dir, str)
            self.run_dir = run_dir

    def set_path_info(self, simu_path: str = None, engine_path: str = None, ground_path: str = None, const_path: str = None):
        if simu_path is not None:
            assert self.simu_path is None and isinstance(simu_path, str)
            self.simu_path = simu_path
        if engine_path is not None:
            assert self.engine_path is None and isinstance(engine_path, str)
            self.engine_path = engine_path
        if ground_path is not None:
            assert self.ground_path is None and isinstance(ground_path, str)
            self.ground_path = ground_path
        if const_path is not None:
            assert self.const_path is None and isinstance(const_path, str)
            self.const_path = const_path

    def set_extra_info(self, block_num: int = None, block_size: int = None, kvcahce_K: int = None, dyna_vars: object = None):
        if block_num is not None:
            assert self.block_num is None and isinstance(block_num, int)
            self.block_num = block_num
        if block_size is not None:
            assert self.block_size is None and isinstance(block_size, int)
            self.block_size = block_size
        if kvcahce_K is not None:
            assert self.kvcahce_K is None and isinstance(kvcahce_K, int)
            self.kvcahce_K = kvcahce_K
        if dyna_vars is not None:
            assert self.dyna_vars is None and isinstance(dyna_vars, object)
            self.dyna_vars = dyna_vars
