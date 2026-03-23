from typing import List
from AGOPS.utility import SHTensor, TernaryOp, Expr
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, ReduceSumInst, Parameter, ParSel
from AGOPS.utility.task.sh.sh_type import VectorAttrs


class RMSPowReduceKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8
        self.length_mode = False

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            core_map = self.tensor_in_list[0].core_map
            tile_axis = self.tensor_in_list[0].core_map.axis
            tile_shape = list(self.tensor_in_list[0].shape)
            tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
            tile_shape = tile_shape[1:]
            if len(tile_shape) == 1:
                tile_shape = [1, tile_shape[0]]
            self.tensor_in_list[0].shape = tile_shape
            self.tensor_out_list[0].shape = tile_shape
            self.set_core_id()

    def ck_len_sync(self):
        return 0

    def ck_modify_en(self):
        if self.tensor_in_list[0].is_dynamic_shape():
            return 1
        else:
            return 0

    def alloc(self, tensors: List[SHTensor]):
        input_shape = self.tensor_in_list[0].shape
        lop_block = L1Block([i for i in range(3)])
        pow_res_block = L1Block([i + 3 for i in range(3)])
        res_block = L1Block([14, 15])

        max_m = (3 * 256 // self.tensor_in_list[0].shape[-1] + 31) // 32 * 32  # m aligned at 32
        # max_m = self.get_max_m(3, self.tensor_in_list[0].shape[-1])
        if 'axis' in self.attrs and self.attrs['axis'] == -2:
            m, n = self.tensor_in_list[0].shape
            max_n = 16

            if "tile_n" in self.attrs and self.attrs["tile_n"] == 1:
                tile_n = True
            else:
                tile_n = False

            if isinstance(n, int):
                if max_n < n:
                    tile_n = True

            if tile_n:  # need tile n.
                ele_bytes = self.tensor_in_list[0].ele_bytes
                # max_n_align_32 = max_n // 32 * 32
                max_n_align_32 = 16
                in_remap = [[max_n_align_32 * ele_bytes // 32, m, (n + (max_n_align_32 - 1)) // max_n_align_32, 1],
                            [1, n * ele_bytes // 32, max_n_align_32 * ele_bytes // 32, 0]]
                self.tensor_in_list[0].strides = in_remap
                lop_block.layout = (m, max_n_align_32 // 16)
                lop_block.length = (n + (max_n_align_32 - 1)) // max_n_align_32 * m

                pow_res_block.layout = lop_block.layout
                pow_res_block.length = lop_block.length

                res_block.layout = (1, max_n_align_32 // 16)
                res_block.length = (self.tensor_in_list[0].shape[-1] + (max_n_align_32 - 1)) // max_n_align_32 * \
                                   self.tensor_in_list[0].shape[-2]
        else:
            if self.tensor_in_list[0].is_dynamic_shape():
                if not isinstance(self.tensor_in_list[0].shape[-1], Expr) and input_shape[-1] > 3 * 256:
                    self.length_mode = True
                    lop_block.layout = min(input_shape[-1], 3 * 256)
                    lop_block.length = input_shape[-1] * input_shape[-2]

                    pow_res_block.layout = lop_block.layout
                    pow_res_block.length = lop_block.length

                    res_block.layout = (input_shape[-2] + 15) // 16 * 16
                    res_block.length = res_block.layout
                else:
                    lop_block.length = input_shape[-2]
                    lop_block.layout = (TernaryOp(lop_block.length, max_m, '<'), input_shape[-1] // 16)  # m, n

                    pow_res_block.layout = lop_block.layout
                    pow_res_block.length = lop_block.length

                    res_block.layout = (1, (TernaryOp(input_shape[-2], max_m, '<')) // 16)
                    res_block.length = (input_shape[-2] + (TernaryOp(input_shape[-2], max_m, '<') - 1)) // TernaryOp(input_shape[-2], max_m, '<')
            else:
                if not isinstance(self.tensor_in_list[0].shape[-1], Expr) and input_shape[-1] > 3 * 256:
                    self.length_mode = True
                    lop_block.layout = min(input_shape[-1], 3 * 256)
                    lop_block.length = input_shape[-1] * input_shape[-2]

                    pow_res_block.layout = lop_block.layout
                    pow_res_block.length = lop_block.length

                    res_block.layout = (input_shape[-2] + 15) // 16 * 16
                    res_block.length = res_block.layout
                else:
                    lop_block.length = input_shape[-2]
                    lop_block.layout = (min(lop_block.length, max_m), input_shape[-1] // 16)

                    pow_res_block.layout = lop_block.layout
                    pow_res_block.length = lop_block.length
                    res_block.layout = (1, (min(input_shape[-2], max_m) + 15) // 16)
                    res_block.length = (input_shape[-2] + (min(input_shape[-2], max_m) - 1)) // (min(input_shape[-2], max_m))

        self.reg_table[tensors[0]] = lop_block
        self.reg_table[tensors[1]] = pow_res_block
        self.reg_table[tensors[-1]] = res_block

    def lowering(self) -> list:
        self.cfg.set_reg_table(self.reg_table)
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        if not self.length_mode:
            self.cfg.set_run_mode(mn=1, pp=self.pp_stride, mdf_en=self.ck_modify_en())
        else:
            self.cfg.set_run_mode(pp=self.pp_stride, mdf_en=self.ck_modify_en())

        self.cfg.load(0, self.tensor_in_list[0])
        mul_inst = MulInst(self.reg_table[tensors[0]], self.reg_table[tensors[0]], self.reg_table[tensors[1]])
        # mul_inst.build()

        if self.length_mode:
            _param = Parameter()
            _param.par_sel = ParSel.reduce_length
            _param.value = (self.tensor_in_list[0].shape[-2] << 16) + (self.tensor_in_list[0].shape[-1] + 31) // 32
            self.cfg.set_parameter(_param)

        reduce_sum_inst = ReduceSumInst(self.reg_table[tensors[1]], self.reg_table[tensors[2]])
        mul_reduce = mul_inst + reduce_sum_inst
        if 'axis' in self.attrs and self.attrs['axis'] == -2:
            mul_reduce.enable_reduce_m()
            mul_reduce.reduce_combine = 0
            # reduce_sum_inst.build(0)
        else:
            mul_reduce.reduce_combine = 1
            mul_reduce.build()

        # self.cfg.compute(mul_inst)

        self.cfg.compute(mul_reduce, True)
        if self.length_mode:
            self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=1)
        else:
            self.cfg.store(self.tensor_out_list[0])

        self.modify_info = self.cfg.modify_map
        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
