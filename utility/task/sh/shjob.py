from typing import List, Dict, Union
import os
import enum
from copy import deepcopy
from AGOPS.utility.hardware_info import L2
from AGOPS.utility.task.block import Block, CFGBlock, FLOWBlock, LISTBlock
from AGOPS.utility.task.vision import build_vision
from AGOPS.utility.task.modify import ModifyManager
from AGOPS.utility.task.expression import Var, Expr, Array, RegBracketExpr
from AGOPS.utility.addr_generator import AddrGenerator, TensorGenerator
from AGOPS.utility.task.sh.sh_type import SHType2CType, map_of_bytes_width, CType
from AGOPS.utility.hardware_info import TCMRegion, Region2ScalarOffset


class JobType(enum.Enum):
    NormOpJob = enum.auto()
    LoopOpJob = enum.auto()
    SpcJob = enum.auto()
    EmpJob = enum.auto()


class Job:

    def __init__(self, type: JobType = None) -> None:
        self.type: JobType = type
        self.loop_info: List[dict] = None
        self.run_block: Block = None
        self.vars_info: Dict[Union[Var, Array], int] = {}
        self.reuse_strategy = "DynaTree"

    # Base-set/update-api
    def set_type(self, type: JobType):
        assert self.type is None
        self.type = type

    def update_type(self, type: JobType):
        assert self.type is not None
        self.type = type

    def set_loop_info(self, loop_info: list):
        assert self.loop_info is None
        self.loop_info = loop_info

    def update_loop_info(self, loop_info: list):
        assert self.loop_info is not None
        self.loop_info = loop_info

    # Base-job-api
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            raise exc_type(exc_value).with_traceback(traceback)
        if self.run_block.parent_block.__class__.__name__ == 'FLOWBlock' and self.run_block.parent_block.task_in:
            if self.run_block.parent_block is None:
                parent_block = LISTBlock()
                self._set_parent_son_block(parent_block, self.run_block)
            self = self._skip_parent_node(self)
            self.run_block.task_in = False
            return self

    def _for(self, iter: Var, iter_value: int, condition: Expr, stride: int, gen_modify: bool = True):
        extend_type = "for"
        cond = f"{SHType2CType[iter.dtype]} {iter.label} = {iter_value};{condition};{iter.label}+={stride}"
        return self._if_for_core(extend_type, cond, gen_modify)

    def _initial_for(self, iter: Var, condition: Expr, stride: int, gen_modify: bool = True):
        extend_type = "for"
        cond = f"{iter.label};{condition};{iter.label}+={stride}"
        return self._if_for_core(extend_type, cond, gen_modify)

    def _if(self, condition: Expr):
        extend_type = "if"
        if not isinstance(condition, Expr):
            condition = int(condition)
        return self._if_for_core(extend_type, str(condition))

    def _elif(self, condition: Expr):
        extend_type = "else if"
        if not isinstance(condition, Expr):
            condition = int(condition)
        return self._if_for_core(extend_type, str(condition))

    def _else(self):
        extend_type = "else"
        return self._if_for_core(extend_type, "")

    def _if_for_core(self, extend_type: str, condition: str, gen_modify: bool = True):
        if self.run_block is None:
            self.run_block = FLOWBlock(extend_type, condition, gen_modify)
        elif self.run_block.__class__.__name__ == 'CFGBlock' or \
                (self.run_block.__class__.__name__ == 'FLOWBlock' and not self.run_block.task_in):
            if self.run_block.parent_block is None:
                parent_block = LISTBlock()
                self._set_parent_son_block(parent_block, self.run_block)
            parent_block = self.run_block.parent_block
            cur_block = FLOWBlock(extend_type, condition, gen_modify)
            self._set_parent_son_block(parent_block, cur_block)
            self.run_block = cur_block
        else:
            cur_block = FLOWBlock(extend_type, condition, gen_modify)
            self._set_parent_son_block(self.run_block, cur_block)
            self.run_block = cur_block
        self.run_block.task_in = True
        return self

    def _fn(self, kernel):
        if self.run_block is None:
            self.run_block = CFGBlock()
        elif self.run_block.__class__.__name__ == "FLOWBlock":
            if not self.run_block.task_in:
                if self.run_block.parent_block is None:
                    parent_block = LISTBlock()
                    self._set_parent_son_block(parent_block, self.run_block)
                self = self._skip_parent_node(self)
            cur_block = CFGBlock()
            self._set_parent_son_block(self.run_block, cur_block)
            self.run_block = cur_block
        elif self.run_block.__class__.__name__ == 'LISTBlock':
            cur_block = CFGBlock()
            self._set_parent_son_block(self.run_block, cur_block)
            self.run_block = cur_block
        self.run_block.add_kernel(kernel)
        return self

    def _job(self, job):
        job = deepcopy(job)
        assert job.run_block is not None
        while job.run_block.parent_block is not None:
            job = self._skip_parent_node(job)
        if self.run_block is None:
            self.run_block = job.run_block
        elif self.run_block.__class__.__name__ == 'CFGBlock':
            if self.run_block.parent_block is None:
                parent_block = LISTBlock()
                self._set_parent_son_block(parent_block, self.run_block)
            parent_block = self.run_block.parent_block
            self.run_block = self._block_add_block(parent_block, job.run_block)
        elif self.run_block.__class__.__name__ == "FLOWBlock":
            if not self.run_block.task_in:
                if self.run_block.parent_block is None:
                    parent_block = LISTBlock()
                    self._set_parent_son_block(parent_block, self.run_block)
                self = self._skip_parent_node(self)
            self.run_block = self._block_add_block(self.run_block, job.run_block)
        else:
            self.run_block = self._block_add_block(self.run_block, job.run_block)

        if self.vars_info is None:
            self.vars_info = job.vars_info
        elif job.vars_info is not None:
            for var_name, var_cls in job.vars_info.items():
                if var_name not in self.vars_info:
                    self.vars_info[var_name] = var_cls
                else:
                    assert self.vars_info[var_name] is job.vars_info[var_name]
        return self

    def _block_add_block(self, block1, block2):
        assert block1.__class__.__name__ in ["FLOWBlock", "LISTBlock"]
        if block2.__class__.__name__ == "LISTBlock":
            for son_block in block2.son_block:
                self._set_parent_son_block(block1, son_block)
            return son_block
        else:
            self._set_parent_son_block(block1, block2)
            return block2

    def _skip_parent_node(self, job):
        assert job.run_block.parent_block is not None
        job.run_block = job.run_block.parent_block
        return job

    def _set_parent_son_block(self, parent_block, son_block):
        son_block.set_parent_block(parent_block)
        parent_block.set_son_block(son_block)


class SHJob(Job):

    def __init__(self, type: JobType = None) -> None:
        super().__init__(type)

    def loading_variable(self, var_list: List[Var], var_address: List[int] = []):
        self.vars_info = {}
        for var in var_list:
            assert var.__class__.__name__ == 'Var'
            self.vars_info[var.label] = var

    def set_addr_generator(self, addr_generator: AddrGenerator):
        TYPE = addr_generator.engine_type
        frist = int(addr_generator.is_first)
        id = addr_generator.id
        base_addr = addr_generator.base_addr
        length = addr_generator.length
        stride = addr_generator.stride
        self._fn(f"SET_DMA_BASE_FIRST({TYPE},{id},{frist});")
        self._fn(f"SET_DMA_BASE_ADDR({TYPE},{id},{base_addr});")
        if len(length) % 2 != 0:
            length.append(1)
            stride.append(0)
        self._fn(f"SET_DMA_BASE_LEN01({TYPE},{id},{length[0]},{length[1]});")
        if len(length) // 2 == 2:
            self._fn(f"SET_DMA_BASE_LEN23({TYPE},{id},{length[2]},{length[3]});")
        for i, base_str in enumerate(stride):
            self._fn(f"SET_DMA_BASE_STR{i}({TYPE},{id},{base_str});")

    def set_tensor_generator(self, tensor_generator: TensorGenerator):
        self._fn(f"SET_TENSOR_WT_STRIDE({tensor_generator.wt_stride},{tensor_generator.first_id});")
        if tensor_generator.cast_stride or tensor_generator.bias_stride:
            self._fn(f"SET_TENSOR_PARAM_STRIDE({tensor_generator.cast_stride},{tensor_generator.bias_stride});")

    # SET_MODIFY_DATA(TYPE, reg_addr, idx0, value0, idx1, value1)
    def SET_MODIFY_DATA(self, TYPE, reg_addr, value):
        ...

    def scalar_wait(self, is_inter: bool, barrier: List[int]):
        """ set scalar wait stmt to test.c file at current region.

            Args:
                is_inter: bool. 1b0 wait inner barrier. 1b1 wait inter barrier.
                barrier: List[int]. barrier number that u want wait.
        """
        if barrier:
            is_inter_c = 'true' if is_inter else 'false'
            scalar_inst = f"SCALAR_WAIT({hex(self.barrier_list2id(barrier))}, {is_inter_c});"
            self._fn(scalar_inst)

    def scalar_set(self, barrier: List[int]):
        if barrier:
            scalar_inst = f"SCALAR_SET({hex(self.barrier_list2id(barrier))});"
            self._fn(scalar_inst)

    def set_scalar_addr_id(self, addr_id: int):
        scalar_inst = f"SET_SCALAR_ADDR_ID({addr_id&0xf});\n"
        self._fn(scalar_inst)

    def scalar_set_inter_barrier(self, barrier: List[int]):
        scalar_inst = f"SCALAR_SET_INTER_BARRIER({hex(self.barrier_list2id(barrier))});"
        self._fn(scalar_inst)

    def scalar_set_dnoc_inter_barrier(self, barrier: List[int]):
        scalar_inst = f"SCALAR_DNOC_SET_INTER_BARRIER({hex(self.barrier_list2id(barrier))});"
        self._fn(scalar_inst)

    def set_inter_barrier_semaphore(self, id: int, cnt: int):
        scalar_inst = f"SET_INTER_BARRIER_SEMAPHORE({hex(id)}, {hex(cnt)});"
        self._fn(scalar_inst)

    def memset_l2_buffer(self, val: int = 0):
        scalar_inst = f"memset((uint8_t*) 0xf0400000, {val}, 1024*1024);"
        self._fn(scalar_inst)

    def set_cross_die(self, addr_id_list: List[int]):
        scalar_inst = f"SET_CROSS_DIE({bin(self.barrier_list2id(addr_id_list))});\n"
        self._fn(scalar_inst)

    def set_broad_info(self, addr_list, tile_num):
        scalar_inst = f"if ((lid == {addr_list[0]})"
        for aid in addr_list[1:]:
            scalar_inst += f"| (lid == {aid})"
        scalar_inst += "){\n"
        scalar_inst += "    MDF_NOC_ROUTER_BMCAST_MASK_OR(0x1);\n}\n"
        scalar_inst += "else{\n"
        scalar_inst += f"    SET_NOC_NIU_BROADCAST_NUM({tile_num - 1});\n"
        scalar_inst += "}\n"
        self._fn(scalar_inst)

    def load_config(self):
        import json, os
        config_path = os.path.join(os.getenv('DB500_CONFIG_ROOT'), "compiler_config.json")
        with open(config_path, "r") as f:
            config_info = json.load(f)
        return config_info

    def debug_dump_file(self, addr, size, offset):
        self._fn(f"DEBUG_DUMP_FILE({addr},{size},{offset});\n")

    def sync_inter_barrier(self, barrier: List[int] = None, tile_num: int = None, last_op=False):
        if barrier is not None:
            self.scalar_wait(False, barrier)
        # config_info = self.load_config()
        # tile_env = int(os.getenv('TILE_NUM'))
        # tile_num = config_info['tile'][f'tile_env_{tile_env}']["tile_num"]
        sync_inst = f"if (lid == 0) "
        sync_inst += "{\n"
        sync_inst += "    SET_SCALAR_ADDR_ID(6);\n"
        sync_inst += "    SCALAR_WAIT(0x8000, true);\n"
        sync_inst += "    SCALAR_SET_INTER_BARRIER(0x4000);\n"
        sync_inst += "}\n"
        if isinstance(tile_num, int):
            sync_inst += f"else if (lid < {tile_num}) "
        else:
            sync_inst += "else "
        sync_inst += "{\n"
        sync_inst += "    SET_SCALAR_ADDR_ID(5);\n"
        if last_op:
            sync_inst += "    SCALAR_REPORT_ERR_STAT();\n"
        sync_inst += "    SCALAR_SET_INTER_BARRIER(0x8000);\n"
        sync_inst += "    SCALAR_WAIT(0x4000, true);\n"
        sync_inst += "}\n"
        self._fn(sync_inst)

    def global_sync(self, barrier: List[int] = None, tile_num: int = None):
        self.sync_inter_barrier(barrier, tile_num)

    def barrier_list2id(self, barrier_list):
        barrier_id = 0
        if not barrier_list:
            return barrier_id
        for barrier in barrier_list:
            barrier_id += (1 << barrier)
        return barrier_id

    def _var(self, label: str, dtype: str, value) -> Var:
        """Define a variable in this regine."""
        v = Var(label, dtype)
        c_inst_str = f'{label} = {value};'
        self._fn(c_inst_str)
        return v

    def _group_init(self, group=None):
        code = ""
        code += f"int group_size = {group};\n"
        code += "int group_no = lid / group_size;\n"
        code += "int group_offset = lid % group_size;\n"
        code += "uint8_t* array = &ring_map[group_no * group_size];\n"
        code += "SET_ADDR_ID(8,  *(array + (group_offset + group_size + 1) % group_size));\n"
        code += "SET_ADDR_ID(9,  *(array + (group_offset + group_size - 1) % group_size));\n"
        self._fn(code)

    def _re_group(self, group=None):
        code = ""
        code += f"int re_group_size = {group};\n"
        code += "int re_group_no = lid / re_group_size;\n"
        code += "int re_group_offset = lid % re_group_size;\n"
        code += "uint8_t* re_array = &ring_map[re_group_no * re_group_size];\n"
        code += "SET_ADDR_ID(13,  *(re_array + (re_group_offset + re_group_size + 1) % re_group_size));\n"
        code += "SET_ADDR_ID(14,  *(re_array + (re_group_offset + re_group_size - 1) % re_group_size));\n"
        self._fn(code)

    def _addr_init(
            self,
            var,  #: Var, 
            base_addr,  #: int, 
            index=0,  #: int = 0
            reg_region=TCMRegion.Online):
        ctype = SHType2CType[var.dtype]
        code = f"{ctype} {var.label} = {RegBracketExpr(base_addr + index * 4, reg_region=reg_region)};\n"
        self._fn(code)

    def _gen_ptr_assign(
            self,
            var,  #: Var, 
            base_addr,  #: int, 
            index=0):
        ctype = SHType2CType[var.dtype]
        if isinstance(base_addr, Expr):
            code = f"{ctype} {var.label} = {base_addr.label}[{index}];\n"
        else:
            code = f"{ctype} {var.label} = {base_addr} + {index} * {map_of_bytes_width[var.dtype]};\n"
        self._fn(code)

    def _addr_write(
            self,
            value,  #: Value, 
            base_addr,  #: int, 
            index=0,  #: int = 0
            ele_bytes=4,
            reg_region=TCMRegion.Online):
        if ele_bytes == 4:
            reg_type = 'reg32'
        else:
            reg_type = 'reg16'
        code = f"{RegBracketExpr(base_addr + index * ele_bytes, reg_region=reg_region, reg_type=reg_type)} = {value};\n"
        self._fn(code)

    def _get_noc_bmask(self, var1: Var, var2: Var):
        ctype1 = SHType2CType[var1.dtype]
        ctype2 = SHType2CType[var1.dtype]
        code = f"{ctype1} {var1.label} = GET_NOC_DROUTER_BMCAST_MASK();\n"
        code += f"{ctype2} {var2.label} = GET_NOC_CROUTER_BMCAST_MASK();\n"
        self._fn(code)

    def _set_noc_bmask(self, var1: Var, var2: Var):
        code = f"SET_NOC_DROUTER_BMCAST_MASK({var1.label});\n"
        code += f"SET_NOC_CROUTER_BMCAST_MASK({var2.label});\n"
        self._fn(code)

    def _restore_map(self, tile_num):
        code = ""
        code += f"SET_ADDR_ID(15, ring_map[(lid+{tile_num}-1)%{tile_num}]);\n"
        code += f"SET_ADDR_ID(0,  ring_map[(lid + {tile_num})%{tile_num}]);\n"
        code += f"SET_ADDR_ID(1,  ring_map[(lid+{tile_num}+1)%{tile_num}]);\n"
        code += f"SET_ADDR_ID(12, ring_map[(lid+{tile_num}-4)%{tile_num}]);\n"
        code += f"SET_ADDR_ID(4,  ring_map[(lid+{tile_num}+4)%{tile_num}]);\n"
        code += f"SET_ADDR_ID(5,  ring_map[0]);\n"  # for other tile write id:0 tile .
        code += f"SET_ADDR_ID(6,  0x7f);\n"  # for broadcast
        code += f"SET_ADDR_ID(7,  ring_map[8]);\n"  # for global sync
        code += f"if (lid%2==0) {{SET_ADDR_ID(2,  ring_map[(lid+{tile_num}+1)%{tile_num}]);}}\n"
        code += f"else          {{SET_ADDR_ID(2,  ring_map[(lid+{tile_num}-1)%{tile_num}]);}}\n"
        self._fn(code)

    def _set_addr_id_map(self, key, value):
        code = f"SET_ADDR_ID({key},  ring_map[{value}]);\n"
        self._fn(code)

    def _var_init(
            self,
            label,  #: str, 
            dtype,  #: str, 
            value=None):
        v = Var(label, dtype)
        if value is None:
            c_inst_str = f'{SHType2CType[dtype]} {label};'
        else:
            c_inst_str = f'{SHType2CType[dtype]} {label} = {value};'

        self._fn(c_inst_str)
        return v
    
    def _var_assgin(
            self,
            label,  #: str, 
            value=None):
        c_inst_str = f'{label} += {value};'
        self._fn(c_inst_str)

    def build(self, cfg_addr=None):
        if cfg_addr is not None:
            Block.set_cfg_addr(cfg_addr)
        assert self.run_block is not None
        while self.run_block.parent_block is not None:
            self = self._skip_parent_node(self)
        assert self.run_block.parent_block is None
        assert self.run_block is not None
        cfg_data, task_code = self.__build(self.run_block)
        return cfg_data, task_code

    def build_modify(self):
        assert self.run_block is not None
        while self.run_block.parent_block is not None:
            self = self._skip_parent_node(self)
        assert self.run_block.parent_block is None
        assert self.run_block is not None
        if os.getenv("VISION_ENABLE"):
            graph_vision = build_vision(self.run_block)
            graph_vision.graph_attr['ratio'] = '0.5'
            graph_vision.render(filename="job_vision", directory="./", format='png')
        self.modify_mgr = ModifyManager(self.reuse_strategy)
        self.__build_modify(self.run_block)

    def __build_modify(self, block, level=0, gen_modify=True, modify_inst=None):
        modify_inst = []
        if block.son_block is not None:
            for son_block in block.son_block:
                if son_block.__class__.__name__ == 'CFGBlock':
                    assert son_block.son_block is None
                    for event in son_block.events:
                        if event.modify_info:
                            reg_inst = self.modify_mgr.parse_modify_info(event, level, gen_modify)
                            if reg_inst:
                                modify_inst.append(reg_inst)
                else:
                    if son_block.__class__.__name__ == 'FLOWBlock':
                        modify_inst += self.__build_modify(son_block, level + 1, son_block.gen_modify)
                        if not son_block.gen_modify:
                            son_block.add_modify_inst(modify_inst)
                            modify_inst = []
                    else:
                        modify_inst += self.__build_modify(son_block, level + 1)
        else:
            if block.__class__.__name__ == 'CFGBlock':
                assert block is not None
                for event in block.events:
                    if event.modify_info:
                        reg_inst = self.modify_mgr.parse_modify_info(event, level, gen_modify)
                        if reg_inst:
                            modify_inst.append(reg_inst)
        self.modify_mgr.free_modify_info(level)
        return modify_inst

    def _load_from_tensor(
            self,
            var,  # Var: variable to store the loaded value
            tensor,  # SHTensor: tensor to load from
            index=0,  # int or Var: index offset
            reg_region=TCMRegion.Online):
        """Load a value from tensor address into a variable.
        
        Generates code like:
            cur_stage_flag = reg32(stage_flag.addr + Scalar_RW_Online_Offset);
        or with dynamic index:
            cur_stage_flag = reg32(stage_flag.addr + b * 4 + Scalar_RW_Online_Offset);
        
        Args:
            var: Var object to store the loaded value
            tensor: SHTensor object whose address will be used
            index: Index offset (int for static, Var for dynamic), multiplied by 4 bytes
            reg_region: Memory region (Online, Offline, etc.)
        """
        ctype = SHType2CType[var.dtype]
        # Use tensor.addr as base address
        if hasattr(tensor, 'addr'):
            base_addr = tensor.addr
        else:
            base_addr = 0
        
        scalar_offset = Region2ScalarOffset.get(reg_region, 'Scalar_RW_Online_Offset')
        
        if isinstance(index, int):
            # Static index
            code = f"{ctype} {var.label} = reg32({hex(base_addr + index * 4)} + {scalar_offset});\n"
        else:
            # Dynamic index (Var)
            if isinstance(base_addr, int):
                if base_addr == 0:
                    code = f"{ctype} {var.label} = reg32({index.label} * 4 + {scalar_offset});\n"
                else:
                    code = f"{ctype} {var.label} = reg32({hex(base_addr)} + {index.label} * 4 + {scalar_offset});\n"
            else:
                # Dynamic addr (Var)
                code = f"{ctype} {var.label} = reg32({base_addr} + {index.label} * 4 + {scalar_offset});\n"
        self._fn(code)

    def _load_scalar_from_l2(self, var, l2_addr, core_id = 0):
        L2_base_addr = 0xf0400000
        core_offset = core_id * L2.CORE_STRIDE
        ctype = CType.int32
        code = f"{ctype} {var.label} = reg32({int(L2_base_addr) + core_offset} + {l2_addr});\n"
        self._fn(code)

    def __build(self, block):
        if block.son_block is not None:
            for son_block in block.son_block:
                if son_block.__class__.__name__ == 'CFGBlock':
                    assert son_block.son_block is None
                    block.add_block_data(*son_block.build())
                else:
                    block.add_block_data(*self.__build(son_block))
        return block.build()

    def sync_inter_barrier_deriv(self, barrier: List[int] = None, last_op=False):
        if barrier is not None:
            self.scalar_wait(False, barrier)
        sync_inst = f"if (lid != 0) \n "
        sync_inst += "{\n"
        sync_inst += "    SET_SCALAR_ADDR_ID(5);\n"
        sync_inst += "    SCALAR_REPORT_ERR_STAT();\n"
        sync_inst += "    SCALAR_SET_INTER_BARRIER(0x8000);\n"
        sync_inst += "    SCALAR_WAIT(0x4000, true);\n"
        sync_inst += "    if(GET_EXCHANGE_REG()) {"
        sync_inst += "      EXIT();\n"
        sync_inst += "     }"
        sync_inst += "}\n"
        sync_inst += "else {\n"
        sync_inst += "    SET_SCALAR_ADDR_ID(6);\n"
        sync_inst += "    SCALAR_WAIT(0x8000, true);\n"
        sync_inst += "    int err_stat = GET_TILES_ERR_STAT();"
        sync_inst += "    if(err_stat){"
        sync_inst += "      SCALAR_SET_INTER_EXCHANGE(1);\n"
        sync_inst += "    }"
        sync_inst += "    SCALAR_SET_INTER_BARRIER(0x4000);\n"
        sync_inst += "    if(err_stat){"
        sync_inst += "      EXIT();\n"
        sync_inst += "    }"
        sync_inst += "}\n"
        self._fn(sync_inst)

    def enable_float(self):
        #enable float
        code_f = "void enable_float(){\n"
        code_f += "  asm volatile(\"addi t2, x0, 0x1\");\n"
        code_f += "  asm volatile(\"slli t2, t2, 13\");\n"
        code_f += "  asm volatile(\"csrrw t1, mstatus, x0\");\n"
        code_f += "  asm volatile(\"or t1, t1, t2\");\n"
        code_f += "  asm volatile(\"csrrs x0, mstatus, t1\");\n"
        code_f += "}\n"
        code_f += "enable_float();\n"
        self._fn(code_f)
