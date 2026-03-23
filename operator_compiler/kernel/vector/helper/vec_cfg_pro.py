from typing import Union, Dict, Tuple, List, Any

from AGOPS.utility import VectorConfig, ConfigRegs, SHTensor, SHType, L2, BracketExpr, logger, Expr
from AGOPS.operator_compiler.kernel.vector.helper.l1_block import L1Block
from AGOPS.operator_compiler.kernel.vector.helper.instruction import Instruction

SHType2VecType = {SHType.int8: 0, SHType.fp16: 1, SHType.bf16: 2, SHType.fp32: 3, SHType.uint8: 4}

# map of load field that according to idx.
map_of_l1_len_cfgregs = {0: ConfigRegs.Vector.load.l1_len[0], 1: ConfigRegs.Vector.load.l1_len[1], 2: ConfigRegs.Vector.load.l1_len[2]}

map_of_total_len_cfgregs = {0: ConfigRegs.Vector.load.total_len[0], 1: ConfigRegs.Vector.load.total_len[1], 2: ConfigRegs.Vector.load.total_len[2]}

map_of_l2_addr_cfgregs = {0: ConfigRegs.Vector.load.l2_addr[0], 1: ConfigRegs.Vector.load.l2_addr[1], 2: ConfigRegs.Vector.load.l2_addr[2]}

map_of_w_len = [{0: ConfigRegs.Vector.store.len0, 1: ConfigRegs.Vector.store.len1, 2: ConfigRegs.Vector.store.len2, 3: ConfigRegs.Vector.store.len3}]
map_of_w_stride = [{
    0: ConfigRegs.Vector.store.str0,
    1: ConfigRegs.Vector.store.str1,
    2: ConfigRegs.Vector.store.str2,
    3: ConfigRegs.Vector.store.str3
}]
map_of_r_len = [{
    0: ConfigRegs.Vector.load.len0[0],
    1: ConfigRegs.Vector.load.len1[0],
    2: ConfigRegs.Vector.load.len2[0],
    3: ConfigRegs.Vector.load.len3[0]
}, {
    0: ConfigRegs.Vector.load.len0[1],
    1: ConfigRegs.Vector.load.len1[1],
    2: ConfigRegs.Vector.load.len2[1],
    3: ConfigRegs.Vector.load.len3[1]
}, {
    0: ConfigRegs.Vector.load.len0[2],
    1: ConfigRegs.Vector.load.len1[2],
    2: ConfigRegs.Vector.load.len2[2],
    3: ConfigRegs.Vector.load.len3[2]
}]
map_of_r_stride = [{
    0: ConfigRegs.Vector.load.str0[0],
    1: ConfigRegs.Vector.load.str1[0],
    2: ConfigRegs.Vector.load.str2[0],
    3: ConfigRegs.Vector.load.str3[0]
}, {
    0: ConfigRegs.Vector.load.str0[1],
    1: ConfigRegs.Vector.load.str1[1],
    2: ConfigRegs.Vector.load.str2[1],
    3: ConfigRegs.Vector.load.str3[1]
}, {
    0: ConfigRegs.Vector.load.str0[2],
    1: ConfigRegs.Vector.load.str1[2],
    2: ConfigRegs.Vector.load.str2[2],
    3: ConfigRegs.Vector.load.str3[2]
}]


class VectorConfigPro(object):
    """_summary_

        examples:
            1. __init__ with cfg's name.
            2. set_run_mode()
            3. load data
            4. store data
            5. compute  (vvv/vv/vs)
            6. lower
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.cfg = VectorConfig(name)
        # mn compute mode
        self.mn_mode = False
        # prefetch mode
        self.pp_mode = False
        self.reg_group: Dict[SHTensor, L1Block] = {}
        self.len_sync = 0
        # compute inst recoder
        self.compute_inst_index = 0
        # parameter inst recoder.
        self.parameter_index = 0
        self.modify_map = {}
        # dynamic instruction index
        self.dynamic_inst_idx = []
        # dynamic instruction value
        self.dynamic_inst_value = None
        # dynamic parameter index
        self.dynamic_param_idx = []
        # dynamic parameter value
        self.dynamic_param_value = None

    def set_len_sync(self, len_sync):
        self.len_sync = len_sync

    def set_reg_table(self, reg_table):
        self.reg_group = reg_table

    def set_run_mode(self, mn: int = 0, pp: int = 0, mdf_en=0):
        """Set this cfg's run mode.
        
          By default, no mn mode and ping pang mode. The pad data is zero.

        Args:
            mn (int, optional): Defaults to 0. 1 is mn mode, 0 is length mode.
            pp (int, optional): Defaults to 0. ping pang mode's stride,unit is bank, max num is 16.
        """

        # record run mode in this cfg.
        self.mn_mode = True if mn == 1 else False
        self.pp_mode = pp
        # set mode to cfg.
        self.cfg.set_mn_mode(mn)
        self.cfg.set_pp_stride(pp)
        self.cfg.set_mdf_inst_en(int(mdf_en))
        # set length sync en.
        self.cfg.set_len_sync_en(int(self.len_sync))

    def store(self, src_addr: Union[int, SHTensor], cast_bypass: int = 0, store_at_last_tilling=0, remap_en: int = 0):
        """Store data from l1 to l2.

           On the mn mode. The N is aligned at 16(on fp32 compute is 64 B, just one raw on l1 bank.).Need pay more
           attention on the unit of each parameter.

        Args:
            src_addr (int): L1 address. 8 bits. The unit is 64 B.
            dst_addr (int): L2 address. 16 bits. The unit is 16 B.
            cast_bypass (int, optional): Defaults to 0. 1 is enable when cast_bypass is open,will no quant and cast.
            store_at_last_tilling (int): 1b0 close 1b1 open
            remap_en (int): enable remap, remap info use src tensor's stride.
        """
        self.cfg.set_out_dma_en(1)
        self.cfg.set_out_l1_addr(self.reg_group[src_addr].addr)
        if not isinstance(src_addr.addr, Expr):
            self.cfg.set_out_l2_addr(src_addr.addr // L2.VECTOR_UNITS)
        else:
            self.modify_map[ConfigRegs.Vector.store.l2_addr] = src_addr.addr / L2.VECTOR_UNITS
        self.cfg.set_out_type(SHType2VecType[src_addr.dtype])

        if not self.len_sync:
            self.set_in_out_length(src_addr, 'LtoG')

        self.cfg.set_out_cast_bypass(cast_bypass)
        self.cfg.set_out_store_at_last(int(store_at_last_tilling))

        if src_addr.strides is not None:
            self.cfg.set_out_remap(1)
            self.__set_rw_remap_info(False, src_addr.strides)

    def set_w_len(self, idx: int, len: List[int]):
        # To unify with "set_r_len".
        self.cfg.set_w_len(len)

    def set_w_str(self, idx: int, len: List[int]):
        # To unify with "set_r_str".
        self.cfg.set_w_str(len)

    def __set_rw_remap_info(self, rw: bool, strides, which=0):

        def get_rw_func(rw: bool):
            return [self.cfg.set_r_len, self.cfg.set_r_str] if rw else [self.set_w_len, self.set_w_str]

        def get_rw_key(rw: bool):
            return [map_of_r_len, map_of_r_stride] if rw else [map_of_w_len, map_of_w_stride]

        set_func = get_rw_func(rw)
        dy_len, static_len = self.__staticize_stride(strides[0])
        dy_stride, static_stride = self.__staticize_stride(strides[1])
        # set static strides.
        set_func[0](which, static_len)
        set_func[1](which, static_stride)
        # set dynamic strides.
        for i, v in dy_len:
            self.modify_map[get_rw_key(rw)[0][which][i]] = v

        for i, v in dy_stride:
            self.modify_map[get_rw_key(rw)[1][which][i]] = v

    @staticmethod
    def __staticize_stride(stride) -> Tuple[List[Tuple[int, Any]], List[int]]:
        v_list = []
        i_list = []
        for i, v in enumerate(stride):
            if not isinstance(v, Expr):
                v_list.append(v)
            else:
                v_list.append(1)
                i_list.append((i, v))

        return i_list, v_list

    def load(self, which: int, dst_addr: SHTensor, cast_bypass: int = 0, scale: int = 1, shift_q: int = 0):
        """Load data from l2 to l1.

            On the mn mode. The N is align to 16(on fp32 compute is 64 B, just one raw on l1 bank.).Need pay more 
            attention on the unit of each parameter.
            Remap function can only run on the mn mode.
            Vector can load three block of data on one cfg. use which to decide which start,if u don't assign default
            is closed.

        Args:
            which (int): Vector can load three block of data in one cfg. u need to decide which u want.
              from 1 to 3.
            dst_addr (int): L1 address. 8 bits. The unit is 64B.
            cast_bypass (int, optional): Defaults to 0.1 is enable when cast_bypass is open,will no quant and cast.
            scale (int, optional): Defaults to 1.The quant data. Defaults to 1.
            shift_q (int, optional): Defaults to 1.The qaunt data. Defaults to 0.
        """
        if dst_addr.strides is not None:
            self.cfg.set_in_remap(which, 1)
            self.__set_rw_remap_info(True, dst_addr.strides, which)

        self.cfg.set_in_dma_en(which, 1)
        self.cfg.set_in_l1_addr(which, self.reg_group[dst_addr].addr)
        # if not self.len_sync or (self.len_sync and which == 0):
        if not isinstance(dst_addr.addr, Expr):
            self.cfg.set_in_l2_addr(which, dst_addr.addr // L2.VECTOR_UNITS)
        else:
            self.modify_map[map_of_l2_addr_cfgregs[which]] = dst_addr.addr / L2.VECTOR_UNITS

        self.cfg.set_in_load_type(which, SHType2VecType[dst_addr.dtype])
        self.cfg.set_in_cast_bypass(which, cast_bypass)
        self.cfg.set_in_shift_q(which, shift_q)
        self.cfg.set_in_scale(which, scale)
        if not self.len_sync or which == 0:
            self.set_in_out_length(dst_addr, 'GtoL', which)

    def set_in_out_length(self, tensor, kind, which=0):

        def set_l1_lenght(kind, which, l1_length):
            if kind == 'GtoL':
                self.cfg.set_in_l1_len(which, l1_length)
            else:
                self.cfg.set_out_l1_len(l1_length)

        def set_total_length(kind, which, total_len):
            if kind == 'GtoL':
                self.cfg.set_in_total_len(which, total_len)
            else:
                self.cfg.set_out_total_len(total_len)

        def mdf_l1_length(kind, which, l1_length):
            if kind == 'GtoL':
                self.modify_map[map_of_l1_len_cfgregs[which]] = BracketExpr(l1_length)
            else:
                self.modify_map[ConfigRegs.Vector.store.l1_len] = BracketExpr(l1_length)

        def mdf_total_length(kind, which, total_len):
            if kind == 'GtoL':
                self.modify_map[map_of_total_len_cfgregs[which]] = BracketExpr(total_len)
            else:
                self.modify_map[ConfigRegs.Vector.store.total_len] = BracketExpr(total_len)

        reg = self.reg_group[tensor]

        if isinstance(reg.layout, tuple):  # mn mode.
            if isinstance(reg.layout[0], Expr) or isinstance(reg.layout[1], Expr):
                l1_length = BracketExpr(BracketExpr(reg.layout[0]) << 8) + BracketExpr(reg.layout[1])
            else:
                l1_length = (reg.layout[0] << 8) + reg.layout[1]
        else:  # length mode.
            l1_length = self.reg_group[tensor].layout

        total_length = self.reg_group[tensor].length

        if isinstance(l1_length, Expr):  # l1_length is dynamic
            mdf_l1_length(kind, which, l1_length)
        else:  # mn is static.
            set_l1_lenght(kind, which, l1_length)

        if isinstance(total_length, Expr):  # total len is dynamic.
            mdf_total_length(kind, which, total_length)
        else:  # total m is static.
            set_total_length(kind, which, total_length)

    def change_layout_to_length(self, layout):
        if isinstance(layout, tuple):  # mn mode.
            l1_length = BracketExpr(BracketExpr(layout[0]) << 8) + BracketExpr(layout[1])
        else:
            l1_length = layout
        return l1_length

    def compute(self, instruction: Instruction, last_en=False):
        """Generate vector compute instruction.

        Args:
            instruction (Instruction): set vector compute instruction from Instruction class.
        """
        # set head.
        # self.cfg.set_last_en(self.compute_inst_index, instruction.last_en)
        self.cfg.set_op_code(self.compute_inst_index, instruction.op_code)
        self.cfg.set_wait_return(self.compute_inst_index, instruction.wait_return)
        self.cfg.set_reduce_combine(self.compute_inst_index, int(instruction.reduce_combine))
        self.cfg.set_op0_rely_load(self.compute_inst_index, instruction.op0_rely_load)
        # set data layout.
        if not isinstance(instruction.op0_length, Expr):  # static
            self.cfg.set_op0_len(self.compute_inst_index, instruction.op0_length)
        else:
            self.dynamic_inst_idx.append(self.compute_inst_index)
            self.dynamic_inst_value = self.change_layout_to_length(instruction.op0_length)
            # self.dynamic_inst_value = instruction.op0_length
            # self.cfg.set_mn(self.compute_inst_index, 16, 1)
            self.cfg.set_op0_len(self.compute_inst_index, 0)  # set op0_len to default value.
        self.cfg.set_op0_addr(self.compute_inst_index, instruction.op0_addr)
        self.cfg.set_op1_len_sel(self.compute_inst_index, instruction.op1_length_sel)
        self.cfg.set_op1_addr(self.compute_inst_index, instruction.op1_addr)
        self.cfg.set_ret_addr(self.compute_inst_index, instruction.ret_addr)
        # set compute mode.
        self.cfg.set_math_mode(self.compute_inst_index, instruction.math_mode)
        if instruction.opsel_addr == 0:
            self.cfg.set_comp_mode(self.compute_inst_index, instruction.comp_mode)
            self.cfg.set_mul_mode(self.compute_inst_index, instruction.mul_mode)
        else:
            self.cfg.set_opsel_addr(self.compute_inst_index, instruction.opsel_addr)

        if instruction.opsel_length == 0:
            self.cfg.set_add_mode(self.compute_inst_index, instruction.add_mode)
        else:
            self.cfg.set_opsel_length(self.compute_inst_index, instruction.opsel_length)

        if last_en:
            self.cfg.set_last_en(self.compute_inst_index, 1)

        self.cfg.set_softmax_pipe(self.compute_inst_index, int(instruction.softmax_pipe))

        self.compute_inst_index += 1

    def set_parameter(self, param):
        if isinstance(param.value, int):
            self.cfg.set_code_parameter(self.compute_inst_index, param.value)
        else:
            self.dynamic_param_idx.append(self.compute_inst_index)
            self.dynamic_param_value = param.value

        self.cfg.set_from_l1(self.compute_inst_index, int(param.from_l1))
        self.cfg.set_l1_addr(self.compute_inst_index, param.l1_addr)
        self.cfg.set_para_sel(self.compute_inst_index, param.par_sel)
        self.cfg.set_l1_sel(self.compute_inst_index, param.l1_sel)
        self.cfg.set_not_nop(self.compute_inst_index, param.not_nop)
        self.compute_inst_index += 1

    def lower(self, store_last: int = 0) -> VectorConfig:
        """ Store Instruction in the config.
            
            Store instruction in the where on the compute_val(list), the order is the linner of list.

        Args:
            store_last (int): Dafult is disable, if store_last enable will make last instruction store data from l1 to b2.

        Return:
            _ (VectorConfig): Return a config that after configuration complete.
        """
        return self.cfg

    def set_head_addr_id(self, id: int):
        self.cfg.set_head_addr_id(id)
