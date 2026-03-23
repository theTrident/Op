from typing import Union, List
from AGOPS.utility import TernaryOp, VectorAttrs, SHTensor, Expr
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import Instruction, L1Block, ParSel, Parameter


class ReduceKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.mn_mode = True
        self.in_remap = None
        self.out_remap = None

    def check_run_mode(self, bank_num: int):
        if isinstance(self.tensor_in_list[0].shape[-1], int) and isinstance(self.tensor_in_list[0].shape[-2], int):  # n is static.
            if self.tensor_in_list[0].shape[-1] * min(16, self.tensor_in_list[0].shape[-2]) > bank_num * 256 and \
                 'axis' not in self.attrs:
                # need use length mode for tilling reduce.
                return False
        elif isinstance(self.tensor_in_list[0].shape[-2], Expr) and isinstance(self.tensor_in_list[0].shape[-1], int):
            if self.tensor_in_list[0].shape[-1] > bank_num * 16:
                return False

        else:  # n is dynamic.
            # n is dynamic and no explicit declaration n larger than l1 size.
            # n is static and less than l1 size.
            if 'mn_mode' in self.attrs:  # This key used for dynamic n.
                return self.attrs['mn_mode']

        return True

    def ck_len_sync(self):
        return 0

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.mn_mode = self.check_run_mode(14)
        self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
        self.tensor_out_list[0] = self.split_core_axis(self.tensor_out_list[0])
        self.set_core_id()

    def set_block_len(self, block: L1Block, tensor: SHTensor, bank_num: int, max_m=None):

        def get_layout_m():
            if tensor.is_dynamic_shape():
                return TernaryOp(tensor.shape[-2], max_m, '<')
            else:
                return min(tensor.shape[-2], max_m)

        if max_m is not None:  # mn mode.
            block.layout = (get_layout_m(), tensor.shape[-1] // 16)
            block.length = tensor.shape[-2]
        else:  # length mode.
            if tensor.is_dynamic_shape():  # dynamic shape
                block.layout = (TernaryOp(tensor.shape[-2], max_m, '<'), tensor.shape[-1] // 16)
            else:  # static shape.
                ...

    def alloc(self):

        def mn_mode_l1_n():
            if self.tensor_in_list[0].is_dynamic_shape():  # n is static.
                return TernaryOp(input_shape[-2], max_m, '<')
            else:
                return min(input_shape[-2], max_m)

        input_shape = self.tensor_in_list[0].shape
        lop_block = L1Block([i for i in range(14)])
        res_block = L1Block([14, 15])
        m = self.tensor_in_list[0].shape[-2]
        n = self.tensor_in_list[0].shape[-1]

        max_m = self.get_max_m(14, self.tensor_in_list[0].shape[-1])
        # TODO support reduce m, use reduce m.
        if "axis" in self.attrs and self.attrs['axis'] == -2:  # reduce m.
            max_n = 14 * 256 // self.tensor_in_list[0].shape[-2]
            max_n = 16
            if 'valid_len' in self.attrs:
                # TODO only used in rms global sum.
                real_n = self.attrs['valid_len']
                ele_width = self.tensor_in_list[0].ele_bytes
                in_remap = [[real_n * ele_width // 32, m, 1, 1], [1, n * ele_width // 32, 0, 0]]
                self.tensor_in_list[0].strides = in_remap
                lop_block.layout = (m, real_n // 16)
                lop_block.length = m

                res_block.layout = (1, real_n // 16)
                res_block.length = 1
            else:
                if "tile_n" in self.attrs and self.attrs["tile_n"] == 1:
                    tile_n = True
                else:
                    tile_n = False

                if isinstance(self.tensor_in_list[0].shape[-1], int):
                    if max_n < self.tensor_in_list[0].shape[-1]:
                        tile_n = True
                if tile_n:  # need tile n.
                    ele_bytes = self.tensor_in_list[0].ele_bytes
                    # max_n_align_32 = max_n // 32 * 32
                    max_n_align_32 = 16
                    in_remap = [
                        [
                            max_n_align_32 * ele_bytes // 32,
                            m,
                            # 64,
                            (n + (max_n_align_32 - 1)) // max_n_align_32,
                            # 2,
                            1
                        ],
                        [1, n * ele_bytes // 32, max_n_align_32 * ele_bytes // 32, 0]
                    ]
                    self.tensor_in_list[0].strides = in_remap
                    lop_block.layout = (m, max_n_align_32 // 16)
                    lop_block.length = (n + (max_n_align_32 - 1)) // max_n_align_32 * m

                    res_block.layout = (1, max_n_align_32 // 16)
                    res_block.length = (self.tensor_in_list[0].shape[-1] + (max_n_align_32 - 1)) // max_n_align_32
                    # self.tensor_in_list[0].shape[-2]
                    # res_block.length = 2
                else:  # no need tile.
                    lop_block.layout = (self.tensor_in_list[0].shape[-2], self.tensor_in_list[0].shape[-1] // 16)
                    lop_block.length = self.tensor_in_list[0].shape[-2]

                    res_block.layout = (1, self.tensor_in_list[0].shape[-1] // 16)
                    res_block.length = 1
        else:
            if not self.mn_mode:  # length mode.
                lop_block.layout = min(input_shape[-1], 14 * 256)
                lop_block.length = input_shape[-1] * input_shape[-2]

                res_block.layout = (input_shape[-2] + 15) // 16 * 16
                res_block.length = res_block.layout  # use store at last tilling.
            else:
                if not isinstance(max_m, Expr):
                    if max_m > 16:
                        max_m = max_m // 16 * 16
                else:
                    max_m = TernaryOp(max_m, 16, '<', max_m, max_m // 16 * 16)

                self.set_block_len(lop_block, self.tensor_in_list[0], 14, max_m)
                res_block.layout = (1, (mn_mode_l1_n() + 15) // 16)
                res_block.length = (input_shape[-2] + (mn_mode_l1_n() - 1)) // mn_mode_l1_n()

        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

    def set_valid_len(self):
        if 'valid_len' in self.attrs:
            valid_length = self.attrs['valid_len']
        else:
            return

        if valid_length != self.tensor_in_list[0].shape[-1]:
            param = Parameter()
            param.par_sel = ParSel.mn_tail
            param.value = valid_length % 32 + 2**31
            self.cfg.set_parameter(param)

    def _lowering(self, inst: Instruction, param: Union[ParSel, None] = None, store: bool = True):

        def check_mdf_state():
            if isinstance(self.reg_table[self.tensor_in_list[0]].layout, int):
                if not isinstance(self.reg_table[self.tensor_in_list[0]].layout, int):
                    return True
            else:
                if not isinstance(self.reg_table[self.tensor_in_list[0]].layout[0], int):
                    return True
                if not isinstance(self.reg_table[self.tensor_in_list[0]].layout[1], int):
                    return True

            return False

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=int(self.mn_mode), mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, self.tensor_in_list[0])
        if not self.mn_mode:  # set length mode length
            _param = Parameter()
            _param.par_sel = ParSel.reduce_length
            _param.value = (self.tensor_in_list[0].shape[-2] << 16) + (self.tensor_in_list[0].shape[-1] + 31) // 32
            self.cfg.set_parameter(_param)

        if param is not None:  # for reduce mean scalar value.
            self.cfg.set_parameter(param)

        self.set_valid_len()
        self.cfg.compute(inst, last_en=True)
        if store:  # some task need save result at l1.
            self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=not self.mn_mode)

        self.modify_info = self.cfg.modify_map

        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        if self.cfg.dynamic_param_idx:
            self.cfg.modify_map[VectorAttrs.inst_param] = [self.cfg.dynamic_param_idx, self.cfg.dynamic_param_value]

        return [self.cfg.cfg]
