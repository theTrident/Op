from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, RecInst, L1Block, ParSel, MulsInst
from AGOPS.utility import SHTensor, L2, VectorAttrs, find_largest_divisor
import numpy as np


class DivMulsKernel(VecKernel):

    def __init__(self, name: str):
        super().__init__(name)

    def ck_len_sync(self):
        return 0

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs=...):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        for i in range(2):
            core_map = self.tensor_in_list[i].core_map
            tile_axis = self.tensor_in_list[i].core_map.axis
            tile_shape = list(self.tensor_in_list[i].shape)
            tile_shape[tile_axis] = tile_shape[tile_axis] // core_map.tile_num
            self.tensor_in_list[i] = self.tensor_in_list[i].clone(shape=tile_shape)
            self.set_core_id()

        core_map = self.tensor_out_list[0].core_map
        tile_axis = self.tensor_out_list[0].core_map.axis
        tile_shape = list(self.tensor_out_list[0].shape)
        tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=tile_shape)
        self.set_core_id()

    def gen_str_mn(self, ele_bytes, m_, n_, n, m_times):
        return [[n_ * ele_bytes // L2.VECTOR_UNITS, m_, (n + (n_ - 1)) // n_, m_times],
                [1, n * ele_bytes // L2.VECTOR_UNITS, n_ * ele_bytes // L2.VECTOR_UNITS, m_ * n * ele_bytes // L2.VECTOR_UNITS]]

    def gen_str_m1(self, ele_bytes, m_, n_, n, m_times):
        return [[m_ * ele_bytes // L2.VECTOR_UNITS, (n + (n_ - 1)) // n_, m_times, 1], [1, 0, m_ * ele_bytes // L2.VECTOR_UNITS, 0]]

    def alloc(self, tensors: List[SHTensor]):
        '''in0 in1 rec tmp_res res'''
        m, n = self.tensor_in_list[0].shape
        in0_block = L1Block([i for i in range(4)])
        in1_block = L1Block([4])
        rec_block = L1Block([5])
        tmp_res_block = L1Block([i + 6 for i in range(4)])
        res_block = L1Block([i + 10 for i in range(4)])
        if self.tensor_in_list[0].is_dynamic_shape() or np.ceil(m / 16) * 16 * n > 4 * 256:
            m_ = 16
            n_ = min(4 * 256 // m_, n)
            n_ = find_largest_divisor(n, n_)

            in0_block.layout = (m_, n_ // 16)
            m_times = (m + (m_ - 1)) // m_
            in0_block.length = m_times * m_ * ((n + (n_ - 1)) // n_)

            tmp_res_block.layout = in0_block.layout
            tmp_res_block.length = in0_block.length
            res_block.layout = in0_block.layout
            res_block.length = in0_block.length

            in1_block.layout = (1, 1)
            in1_block.length = m_times * ((n + (n_ - 1)) // n_)
            rec_block.layout = in1_block.layout
            rec_block.length = in1_block.length

            _in0_width = self.tensor_in_list[0].ele_bytes
            _in1_width = self.tensor_in_list[1].ele_bytes
            _res_width = self.tensor_out_list[0].ele_bytes

            strides_mn_in = self.gen_str_mn(_in0_width, m_, n_, n, m_times)
            strides_m1_in = self.gen_str_m1(_in1_width, m_, n_, n, m_times)
            strides_mn_out = self.gen_str_mn(_res_width, m_, n_, n, m_times)

            tensors[0] = self.tensor_in_list[0].clone(strides=strides_mn_in)
            tensors[1] = self.tensor_in_list[1].clone(strides=strides_m1_in)
            tensors[-1] = self.tensor_out_list[0].clone(strides=strides_mn_out)

        else:
            in0_block.layout = (16, n // 16)
            in0_block.length = int(np.ceil(m / 16) * 16)
            in1_block.layout = (1, 1)
            in1_block.length = int(np.ceil(m / 16))
            rec_block.layout = in1_block.layout
            rec_block.length = in1_block.length
            tmp_res_block.layout = in0_block.layout
            tmp_res_block.length = in0_block.length
            res_block.layout = in0_block.layout
            res_block.length = in1_block.length

        self.reg_table[tensors[0]] = in0_block
        self.reg_table[tensors[1]] = in1_block
        self.reg_table[tensors[2]] = rec_block
        self.reg_table[tensors[3]] = tmp_res_block
        self.reg_table[tensors[4]] = res_block

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(1)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])
        rec_inst = RecInst(self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]])

        if 'broadcast' in self.attrs:
            if self.attrs['broadcast'] == 'm_packed':
                mul_inst.m1_closed = True
            elif self.attrs['broadcast'] == 'n':
                mul_inst.n = True

        param = self.build_param(self.tensor_in_list[2].scalar, ParSel.mul_par)
        self.cfg.set_parameter(param)
        muls_inst = MulsInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[4]])

        rec_inst.build()
        # rec_inst.wait_return = 1
        mul_inst.build()
        # mul_inst.wait_return = 1
        muls_inst.build()
        # muls_inst.wait_return = 1
        self.cfg.compute(rec_inst, False)
        self.cfg.compute(mul_inst, False)
        self.cfg.compute(muls_inst, True)
        self.cfg.store(tensor_list[4])

        if tensor_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        return [self.cfg.cfg]
