# system module
import subprocess
import os

# standard module
import numpy as np
from typing import List

# self-build module
from AGOPS.codegen.base import Max_INST_Size, FileName
from AGOPS.codegen.container.param_container import ParamsCNTR
from AGOPS.codegen.container import Container, CntrType
from AGOPS.utility import TCMOffset, TCMSysAddr


class CfgCNTR(Container):

    def __init__(self) -> None:
        super().__init__()
        self.cntr_type = CntrType.Cfg
        # data
        self.cfg_data: List[np.ndarray] = None
        # path
        self.bin_file = f"{FileName.cfg_name}.bin"

    # Public
    def save(self):
        self._save_to_bin()

    # Private
    def _save_to_bin(self):
        cfg_data = np.concatenate(self.cfg_data)
        cfg_data.tofile(self.bin_file)

    # Base-add-api
    def add_cfg_data(self, cfg_data: np.ndarray):
        if self.cfg_data is None:
            self.cfg_data = []
        self.cfg_data.append(cfg_data)


class InstCNTR(Container):

    def __init__(self, params: ParamsCNTR) -> None:
        super().__init__()
        self.cntr_type = CntrType.Inst
        # data
        self.head_file: List[str] = None
        self.macro_define: List[str] = None
        self.var_define: List[str] = None
        self.func_define: List[str] = None

        self.main_args: List[str] = None
        self.main_head: List[str] = None
        self.main_func: List[str] = None
        self.main_tail: List[str] = None
        # file
        self.cpp_file: str = f"{FileName.inst_name}.c"
        self.test_file: str = FileName.inst_name
        self.bin_file: str = f"{FileName.inst_name}.bin"
        # init
        self._load_params_info(params)
        self._init_inst_info()

    # Public
    def save(self):
        self._save_to_file()

    def add_op_code(self, op_name: str, func_define: str = None, func_call: str = None):
        if func_define is not None:
            self.add_func_define(func_define)

        if func_call is not None:
            start_code = f"PROFILER_START_OP(op_id);//{op_name}\n"
            end_code = "PROFILER_STOP_OP(op_id);\n"
            id_code = "op_id = op_id==127?1:op_id+1;\n"
            self.add_main_func(start_code + func_call + end_code + id_code)

        if func_define is None and func_call is None:
            start_code = f"PROFILER_START_OP(op_id);//{op_name}\n"
            end_code = "PROFILER_STOP_OP(op_id);\n"
            id_code = "op_id = op_id==127?1:op_id+1;\n"
            self.add_main_func(start_code + end_code + id_code)

    # Private
    def _load_params_info(self, params: ParamsCNTR):
        self.is_dyna = params.hparams.is_dyna
        self.tile_env = params.cparams.tile_env
        self.tile_num = params.cparams.tile_num
        self.tile_map = params.cparams.tile_map

    def _init_inst_info(self):
        self._init_head_file()
        self._init_macro_define()
        self._init_var_define()
        self._init_func_define()
        self._init_main_args()
        self._init_main_head()
        self._init_main_func()
        self._init_main_tail()

    def _save_to_file(self):
        with open(self.cpp_file, 'w') as f:
            if self.head_file:
                f.write('\n'.join(self.head_file) + "\n\n")
            if self.macro_define:
                f.write('\n'.join(self.macro_define) + "\n\n")
            if self.var_define:
                f.write('\n'.join(self.var_define) + "\n\n")
            if self.func_define:
                f.write('\n'.join(self.func_define) + "\n\n")

            if self.main_args is None:
                f.write("int main(void) {\n")
            else:
                main_args = ', '.join(self.main_args)
                f.write(f"int main({main_args}) {{\n")

            if self.main_head:
                f.write('\n'.join(self.main_head) + "\n\n")
            if self.main_func:
                f.write('\n'.join(self.main_func) + "\n\n")
            if self.main_tail:
                f.write('\n'.join(self.main_tail) + "\n\n")

            f.write("}\n")

        command = "clang-format -i -style='{CommentPragmas: \".*\", ColumnLimit: 360}' " + f" {self.cpp_file}"
        subprocess.run(command, shell=True)
        self._gen_inst_file()

    def _gen_inst_file(self, mode: str = "norm"):
        for file_name in [self.test_file, self.bin_file]:
            if os.path.isfile(file_name):
                subprocess.run(f"rm {file_name}", shell=True)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        default_db500_root = os.path.join(current_dir, '..', '..')
        default_db500_root = os.path.abspath(default_db500_root)  # 转换为绝对路径
        RiscvInstCMD = os.path.join(os.getenv('DB500_ROOT', default_db500_root), f'codegen/base/gen_inst.sh {mode}')
        return_status = subprocess.run(f"{RiscvInstCMD}", shell=True)
        if return_status.returncode != 0:
            assert False, f"Please check {self.cpp_file}"
        assert os.path.getsize(self.bin_file) <= Max_INST_Size

    def _init_head_file(self):
        self.add_head_file("#include <stdio.h>")
        self.add_head_file("#include \"custom_inst.h\"")

    def _init_macro_define(self):
        pass

    def _init_var_define(self):
        self.add_var_define(
            f"int32_t {TCMOffset.Inst}, {TCMOffset.Config}, {TCMOffset.Offline}, {TCMOffset.Online}, {TCMOffset.KVcache}, {TCMOffset.Custom};")
        self.add_var_define(
            f"int32_t {TCMOffset.Scalar_RW_Offline_Offset}, {TCMOffset.Scalar_RW_Online_Offset}, {TCMOffset.Scalar_RW_KVcache_Offset}, {TCMOffset.Scalar_RW_Custom_Offset};"
        )
        self.add_var_define("int8_t lid;")

    def _init_func_define(self):
        pass

    def _init_main_args(self):
        # self.add_main_args("uint8_t* ring_map")
        pass

    def _init_main_head(self):
        self.add_main_head(f"{TCMOffset.Inst} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.Inst});")
        self.add_main_head(f"{TCMOffset.Config} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.Config});")
        self.add_main_head(f"{TCMOffset.Offline} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.Offline});")
        self.add_main_head(f"{TCMOffset.Online} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.Online});")
        self.add_main_head(f"{TCMOffset.KVcache} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.KVcache});")
        self.add_main_head(f"{TCMOffset.Custom} = reg32(SYSREG_ADDR_BASE+{TCMSysAddr.Custom});")
        self.add_main_head(f"{TCMOffset.Scalar_RW_Offline_Offset} = {TCMOffset.Offline} - {TCMOffset.Inst};")
        self.add_main_head(f"{TCMOffset.Scalar_RW_Online_Offset} = {TCMOffset.Online} - {TCMOffset.Inst};")
        self.add_main_head(f"{TCMOffset.Scalar_RW_KVcache_Offset} = {TCMOffset.KVcache} - {TCMOffset.Inst};")
        self.add_main_head(f"{TCMOffset.Scalar_RW_Custom_Offset} = {TCMOffset.Custom} - {TCMOffset.Inst};")
        
        tile_map_list = [hex(int(self.tile_map[i], 16)) for i in range(self.tile_num)]
        self.add_main_head(f"uint8_t ring_map[{self.tile_num}] = {{ {', '.join(tile_map_list)} }};")
        self.add_main_head("lid = GET_LOGIC_ID();")
        self.add_main_head("int32_t op_id = 1;")
        self.add_main_head(f"SET_ADDR_ID(15, ring_map[(lid+{self.tile_num}-1)%{self.tile_num}]);")
        self.add_main_head(f"SET_ADDR_ID(0,  ring_map[(lid+{self.tile_num}  )%{self.tile_num}]);")
        self.add_main_head(f"SET_ADDR_ID(1,  ring_map[(lid+{self.tile_num}+1)%{self.tile_num}]);")
        self.add_main_head(f"SET_ADDR_ID(12, ring_map[(lid+{self.tile_num}-4)%{self.tile_num}]);")
        self.add_main_head(f"SET_ADDR_ID(4,  ring_map[(lid+{self.tile_num}+4)%{self.tile_num}]);")
        self.add_main_head(f"SET_ADDR_ID(5,  ring_map[0]);")
        self.add_main_head(f"SET_ADDR_ID(6,  0x7f);")
        self.add_main_head(f"if (lid%2==0) {{SET_ADDR_ID(2,  ring_map[(lid+{self.tile_num}+1)%{self.tile_num}]);}}")
        self.add_main_head(f"else          {{SET_ADDR_ID(2,  ring_map[(lid+{self.tile_num}-1)%{self.tile_num}]);}}")
        self.add_main_head(f"SET_INTER_BARRIER_SEMAPHORE(15, {self.tile_num-1});")

    def _init_main_func(self):
        self.add_main_func("")

    def _init_main_tail(self):
        if self.tile_env > 1:
            self.add_main_tail("if (lid != 0) {")
            self.add_main_tail("    SET_SCALAR_ADDR_ID(5);")
            self.add_main_tail("    SCALAR_REPORT_ERR_STAT();")
            self.add_main_tail("    SCALAR_SET_INTER_BARRIER(0x8000);")
            self.add_main_tail("}")
            self.add_main_tail("else {")
            self.add_main_tail("    SCALAR_WAIT(0x8000, true);")
            self.add_main_tail("}")
        self.add_main_tail("EXIT();\nreturn 0;")

    # Base-add-api
    def add_head_file(self, content: str):
        if self.head_file is None:
            self.head_file = []
        self.head_file.append(content)

    def add_macro_define(self, content: str):
        if self.macro_define is None:
            self.macro_define = []
        self.macro_define.append(content)

    def add_var_define(self, content: str):
        if self.var_define is None:
            self.var_define = []
        self.var_define.append(content)

    def add_func_define(self, content: str):
        if self.func_define is None:
            self.func_define = []
        self.func_define.append(content)

    def add_main_args(self, content: str):
        if self.main_args is None:
            self.main_args = []
        if content not in self.main_args:
            self.main_args.append(content)

    def add_main_head(self, content: str):
        if self.main_head is None:
            self.main_head = []
        self.main_head.append(content)

    def add_main_func(self, content: str):
        if self.main_func is None:
            self.main_func = []
        self.main_func.append(content)

    def add_main_tail(self, content: str):
        if self.main_tail is None:
            self.main_tail = []
        self.main_tail.append(content)
