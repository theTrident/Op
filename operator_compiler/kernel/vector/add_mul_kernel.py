from typing import List
from AGOPS.utility import SHTensor, VectorAttrs, Expr, L2, Vector_L1, find_largest_divisor, ceil
import numpy as np
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, L1Block, AddInst


class AddMulKernel(VecKernel):

    def __init__(self, name: str):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        for i in range(3):
            core_map = self.tensor_in_list[i].core_map
            tile_axis = self.tensor_in_list[i].core_map.axis
            tile_shape = list(self.tensor_in_list[i].shape)
            tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
            self.tensor_in_list[i] = self.tensor_in_list[i].clone(shape=tile_shape)
            self.set_core_id()

        core_map = self.tensor_out_list[0].core_map
        tile_axis = self.tensor_out_list[0].core_map.axis
        tile_shape = list(self.tensor_out_list[0].shape)
        tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=tile_shape)
        self.set_core_id()

    def alloc(self, tensors: List[SHTensor]):
        '''op0, op1, op2, tmp, res'''
        bank_addr_per_block = [0, 3, 6, 9, 12]
        bank_num_per_block = [3, 3, 3, 3, 3]
        m, n = tensors[0].shape

        def split_n_alloc(m_, n):
            n_ = min(3 * Vector_L1.L1_BANK_OF_FP32 // m_, n)
            n_ = find_largest_divisor(n, n_)
            m_times = ceil(m, m_)

            blocks = []
            for i, t in enumerate(tensors):
                block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
                self.reg_table[t] = block
                if i != 2:
                    block.layout = (m_, n_ // Vector_L1.L1_N_UNITS)
                    block.length = ceil(m, m_, True) * (ceil(n, n_))
                else:
                    block.layout = (1, m_ // Vector_L1.L1_N_UNITS)
                    block.length = m_times * (ceil(n, n_))
                blocks.append(block)
            # set input and output strides.
            _width = self.tensor_in_list[0].ele_bytes
            _max_width = self.tensor_in_list[2].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            input_strides = [[n_ * _width // L2.VECTOR_UNITS, m_, (ceil(n, n_)), m_times],
                             [1, n * _width // L2.VECTOR_UNITS, n_ * _width // L2.VECTOR_UNITS, m_ * n * _width // L2.VECTOR_UNITS]]
            max_strides = [[m_ * _max_width // L2.VECTOR_UNITS, (ceil(n, n_)), m_times, 1], [1, 0, m_ * _max_width // L2.VECTOR_UNITS, 0]]
            output_strides = [[n_ * _o_width // L2.VECTOR_UNITS, m_, (ceil(n, n_)), m_times],
                              [1, n * _o_width // L2.VECTOR_UNITS, n_ * _o_width // L2.VECTOR_UNITS, m_ * n * _o_width // L2.VECTOR_UNITS]]
            tensors[0] = tensors[0].clone(strides=input_strides)
            tensors[1] = tensors[1].clone(strides=input_strides)
            tensors[2] = tensors[2].clone(strides=max_strides)
            tensors[-1] = tensors[-1].clone(strides=output_strides)
            self.reg_table[tensors[0]] = blocks[0]
            self.reg_table[tensors[1]] = blocks[1]
            self.reg_table[tensors[2]] = blocks[2]
            self.reg_table[tensors[-1]] = blocks[-1]

        if isinstance(m, Expr):
            m_ = Vector_L1.L1_N_UNITS
            split_n_alloc(m_, n)
        else:
            if np.ceil(m / Vector_L1.L1_N_UNITS) * Vector_L1.L1_N_UNITS * n > 3 * Vector_L1.L1_BANK_OF_FP32:
                m_ = Vector_L1.L1_N_UNITS
                split_n_alloc(m_, n)
            else:
                for i, t in enumerate(tensors):
                    block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
                    self.reg_table[t] = block
                    m, n = t.shape
                    if n == 1:
                        block.layout = (1, 1)
                        block.length = int(np.ceil(m / Vector_L1.L1_N_UNITS))
                    else:
                        block.layout = (Vector_L1.L1_N_UNITS, t.shape[-1] // Vector_L1.L1_N_UNITS)
                        if m < Vector_L1.L1_N_UNITS:
                            block.length = Vector_L1.L1_N_UNITS
                        else:
                            block.length = m

    def ck_len_sync(self):
        if len(self.tensor_in_list) == 1:
            return True
        else:
            return False

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(1)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])
        self.cfg.load(2, tensor_list[2])

        add_inst = AddInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[3]])
        add_inst.build()
        add_inst.wait_return = 1

        mul_inst = MulInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[2]], self.reg_table[tensor_list[4]])
        mul_inst.m1_closed = True
        mul_inst.build()
        mul_inst.wait_return = 1

        for inst in [add_inst, mul_inst]:
            last_en = True if inst == mul_inst else False
            self.cfg.compute(inst, last_en)

        self.cfg.store(tensor_list[4])

        self.modify_info = self.cfg.modify_map

        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[2]].layout)

            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
