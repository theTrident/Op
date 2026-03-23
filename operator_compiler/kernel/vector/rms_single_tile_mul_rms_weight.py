from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst

from AGOPS.utility import SHTensor, find_largest_divisor, L2
import numpy as np


class RMSMulMul(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.b_inner = None

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_shape)

            self.tensor_in_list[0] = tensors[0]
            self.tensor_in_list[1] = tensors[1]
            self.tensor_out_list[0] = tensors[-1]
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list

            # self.core_id = [i for i in range(4)]
        else:
            self.core_id = [i for i in range(4)]

    def alloc(self):
        input_shape = self.tensor_in_list[0].shape
        # breakpoint()
        width = self.tensor_in_list[0].ele_bytes
        b_input = L1Block([0, 1])
        b_inner = L1Block([2, 3])
        b_output = L1Block([5, 6])
        b_weight = L1Block([4])
        b_rms = L1Block([14, 15])
        b_input.layout = (input_shape[-2], input_shape[-1] // 16)
        b_input.length = input_shape[-2]
        b_output.layout = b_input.layout
        b_output.length = b_input.length
        b_inner.layout = b_input.layout
        b_inner.length = b_input.length
        self.b_inner = b_inner
        b_weight.layout = (1, (self.tensor_in_list[2].shape[-1] + 15) // 16)
        b_weight.length = 1
        b_rms.layout = (1, 1)
        b_rms.length = 1

        self.reg_table[self.tensor_in_list[0]] = b_input
        self.reg_table[self.tensor_in_list[1]] = b_rms
        self.reg_table[self.tensor_in_list[2]] = b_weight
        self.reg_table[self.tensor_out_list[0]] = b_output

    def alloc_new(self):
        _, m, n = self.tensor_in_list[0].shape
        in_block = L1Block([i for i in range(4)])  # m n
        inner_block = L1Block([i + 4 for i in range(4)])  # m, n
        out_block = L1Block([i + 8 for i in range(4)])  # m, n
        weight_block = L1Block([i + 12 for i in range(2)])  # 1, n
        rms_block = L1Block([i + 14 for i in range(2)])  # m, 1

        if np.ceil(m / 16) * 16 * n > 4 * 256:
            m_ = 16
            n_ = min(4 * 256 // m_, n)
            n_ = find_largest_divisor(n, n_)

            in_block.layout = (m_, n_ // 16)
            m_times = (m + m_ - 1) // m_
            n_times = ((n + n_ - 1) // n_)
            in_block.length = m_times * m_ * n_times
            inner_block.layout = in_block.layout
            inner_block.length = in_block.length
            out_block.layout = in_block.layout
            out_block.length = in_block.length

            rms_block.layout = (1, 1)
            rms_block.length = m_times * n_times

            weight_block.layout = (1, n_ // 16)
            weight_block.length = m_times * n_times

            in_width = self.tensor_in_list[0].ele_bytes
            out_width = self.tensor_out_list[0].ele_bytes

            strides_mn = [[n_ * in_width // L2.VECTOR_UNITS, m_, n_times, m_times],
                          [1, n * in_width // L2.VECTOR_UNITS, n_ * in_width // L2.VECTOR_UNITS, m_ * n * in_width // L2.VECTOR_UNITS, 0]]

            strides_m1 = [[m_ * in_width // L2.VECTOR_UNITS, n_times, m_times, 1], [1, 0, m_ * in_width // L2.VECTOR_UNITS, 0]]

            strides_1n = [[n_ * in_width // L2.VECTOR_UNITS, m_times, n_times, 1], [1, 0, n_ * in_width // L2.VECTOR_UNITS, 0]]

            strides_out = [[n_ * out_width // L2.VECTOR_UNITS, m_, n_times, m_times],
                           [1, n * out_width // L2.VECTOR_UNITS, n_ * out_width // L2.VECTOR_UNITS, m_ * n * out_width // L2.VECTOR_UNITS, 0]]

            self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=strides_mn)
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=strides_m1)
            self.tensor_in_list[2] = self.tensor_in_list[2].clone(strides=strides_1n)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=strides_out)
        else:
            in_block.layout = (16, n // 16)
            in_block.length = m_times = (m + 15) // 16
            inner_block.layout = in_block.layout
            inner_block.length = in_block.length
            out_block.layout = in_block.layout
            out_block.length = in_block.length
            rms_block.layout = (1, m // 16)
            rms_block.length = 1
            weight_block = (1, n // 16)
            weight_block = 1
        self.b_inner = inner_block
        self.reg_table[self.tensor_in_list[0]] = in_block
        self.reg_table[self.tensor_in_list[1]] = rms_block
        self.reg_table[self.tensor_in_list[2]] = weight_block
        self.reg_table[self.tensor_out_list[0]] = out_block

    def ck_len_sync(self):
        return 0

    def lowering(self) -> list:
        self.cfg.set_reg_table(self.reg_table)
        if 'alloc_new' in self.attrs and self.attrs['alloc_new'] == 1:
            self.alloc_new()
            self.cfg.set_run_mode(mn=1, pp=0)
        else:
            self.alloc()
            self.cfg.set_run_mode(mn=1, pp=7)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])
        self.cfg.load(2, self.tensor_in_list[2])
        mul_rms_inst = MulInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[1]], self.b_inner)
        mul_rms_inst.m1_closed = True
        mul_rms_inst.build()
        mul_weight_inst = MulInst(self.b_inner, self.reg_table[self.tensor_in_list[2]], self.reg_table[self.tensor_out_list[0]])
        mul_weight_inst.n = True
        mul_weight_inst.build()
        self.cfg.compute(mul_rms_inst, False)
        self.cfg.compute(mul_weight_inst, True)
        self.cfg.store(self.tensor_out_list[0])
        return [self.cfg.cfg]
