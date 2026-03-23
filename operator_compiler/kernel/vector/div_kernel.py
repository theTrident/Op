from AGOPS.operator_compiler.kernel.vector.vvv_kernel_old import VVVKernelOld
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, RecInst, L1Block
from AGOPS.utility import L2, VectorAttrs, find_largest_divisor, TernaryOp, BracketExpr
import numpy as np


class DivKernel(VVVKernelOld):

    def ck_len_sync(self):
        return 0

    def alloc_elemwise(self, tensor_list):
        """Alloc for element-wise mode, supporting dynamic expressions

        For 4D shape (tile_num, k1, M, K16), Task layer flattens it to (k1*M, K16).
        This method needs to correctly handle dynamic dimension k1*M (M may be a Var).
        """
        # 4 tensors: in0, in1, rec, out
        # Allocation: in0(0-2), in1(3-5), rec(6-8), out(9-11), reserve tmp(12-14)
        bank_addr_per_block = [0, 3, 6, 9]
        bank_num_per_block = [3, 3, 3, 3]

        for i, t in enumerate(tensor_list):
            block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
            self.reg_table[t] = block

            # get dimensions (m may be a Var or k1*Var expression)
            m = t.shape[-2]
            n = t.shape[-1]

            if t.is_dynamic_shape():
                # dynamic shape: m may be k1*Var expression
                # use TernaryOp to generate conditional expression
                max_m = 1  # conservative strategy: process 1 row at a time
                block.layout = (
                    TernaryOp(BracketExpr(m), max_m, '<'),
                    (n + 15) // 16
                )
                block.length = BracketExpr(m)
            else:
                # static shape
                max_m = 1
                block.layout = (min(max_m, m), int(np.ceil(n / 16)))
                block.length = m

    def alloc_broadcast(self, tensor_list):
        """Alloc for broadcast mode, keeping original logic"""
        input_shape = self.tensor_in_list[0].shape
        input_block = L1Block([i for i in range(7)])
        output_block = L1Block([i + 7 for i in range(7)])
        vector_block = L1Block([14])
        rec_block = L1Block([15])
        m = input_shape[-2]
        n = input_shape[-1]

        if self.tensor_in_list[0].is_dynamic_shape():
            m_ = 16
            n_ = min(7 * 256 // m_, n)
            n_ = find_largest_divisor(n, n_)

            input_block.layout = (m_, n_ // 16)
            input_block.length = ((m + (m_ - 1)) / m_) * 16 * ((n + (n_ - 1)) // n_)
            output_block.layout = input_block.layout
            output_block.length = input_block.length

            m_times = (m + (m_ - 1)) // m_

            # Broadcast mode: vector and rec use special layout
            vector_block.layout = (1, m_ // 16)
            vector_block.length = (m_times) * ((n + (n_ - 1)) // n_)
            rec_block.layout = (1, m_ // 16)
            rec_block.length = (m_times) * ((n + (n_ - 1)) // n_)

            # set input and output strides.
            _width = self.tensor_in_list[0].ele_bytes
            _max_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            input_strides = [[n_ * _width // L2.VECTOR_UNITS, m_, (n + (n_ - 1)) // n_, m_times],
                             [1, n * _width // L2.VECTOR_UNITS, n_ * _width // L2.VECTOR_UNITS, m_ * n * _width // L2.VECTOR_UNITS]]

            vec_strides = [[m_ * _max_width // L2.VECTOR_UNITS, (n + (n_ - 1)) // n_, m_times, 1], [1, 0, m_ * _max_width // L2.VECTOR_UNITS, 0]]

            output_strides = [[n_ * _o_width // L2.VECTOR_UNITS, m_, (n + (n_ - 1)) // n_, m_times],
                              [1, n * _o_width // L2.VECTOR_UNITS, n_ * _o_width // L2.VECTOR_UNITS, m_ * n * _o_width // L2.VECTOR_UNITS]]
            tensor_list[0] = self.tensor_in_list[0].clone(strides=input_strides)
            tensor_list[1] = self.tensor_in_list[1].clone(strides=vec_strides)
            tensor_list[3] = self.tensor_out_list[0].clone(strides=output_strides)
        else:
            if np.ceil(m / 16) * 16 * n > 7 * 256:
                # split n.
                m_ = 16
                n_ = min(7 * 256 // m_, n)
                n_ = find_largest_divisor(n, n_)
                input_block.layout = (m_, n_ // 16)
                input_block.length = int(np.ceil(m / 16)) * 16 * ((n + (n_ - 1)) // n_)
                output_block.layout = input_block.layout
                output_block.length = input_block.length

                m_times = (m + (m_ - 1)) // m_

                # Broadcast mode: vector and rec use special layout
                vector_block.layout = (1, m_ // 16)
                vector_block.length = (m_times) * ((n + (n_ - 1)) // n_)
                rec_block.layout = (1, m_ // 16)
                rec_block.length = (m_times) * ((n + (n_ - 1)) // n_)

                # set input and output strides.
                _width = self.tensor_in_list[0].ele_bytes
                _max_width = self.tensor_in_list[1].ele_bytes
                _o_width = self.tensor_out_list[0].ele_bytes
                input_strides = [[n_ * _width // L2.VECTOR_UNITS, m_, (n + (n_ - 1)) // n_, m_times],
                                 [1, n * _width // L2.VECTOR_UNITS, n_ * _width // L2.VECTOR_UNITS, m_ * n * _width // L2.VECTOR_UNITS]]

                vec_strides = [[m_ * _max_width // L2.VECTOR_UNITS, (n + (n_ - 1)) // n_, m_times, 1], [1, 0, m_ * _max_width // L2.VECTOR_UNITS, 0]]

                output_strides = [[n_ * _o_width // L2.VECTOR_UNITS, m_, (n + (n_ - 1)) // n_, m_times],
                                  [1, n * _o_width // L2.VECTOR_UNITS, n_ * _o_width // L2.VECTOR_UNITS, m_ * n * _o_width // L2.VECTOR_UNITS]]
                tensor_list[0] = self.tensor_in_list[0].clone(strides=input_strides)
                tensor_list[1] = self.tensor_in_list[1].clone(strides=vec_strides)
                tensor_list[3] = self.tensor_out_list[0].clone(strides=output_strides)
            else:
                # Small data: compute directly
                input_block.layout = (16, n // 16)
                input_block.length = int(np.ceil(m / 16) * 16)
                output_block.layout = input_block.layout
                output_block.length = input_block.length

                # Broadcast mode: vector and rec layout is (1, 1)
                vector_block.layout = (1, 1)
                vector_block.length = int(np.ceil(m / 16))
                rec_block.layout = (1, 1)
                rec_block.length = int(np.ceil(m / 16))

        # enroll
        self.reg_table[tensor_list[0]] = input_block
        self.reg_table[tensor_list[1]] = vector_block
        self.reg_table[tensor_list[2]] = rec_block
        self.reg_table[tensor_list[3]] = output_block

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(1)

        # Select alloc mode based on attrs
        is_broadcast_mode = 'broadcast' in self.attrs
        if is_broadcast_mode:
            self.alloc_broadcast(tensor_list)
        else:
            self.alloc_elemwise(tensor_list)

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])

        rec_inst = RecInst(self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]])

        # Set broadcast mode based on attrs
        if is_broadcast_mode:
            if self.attrs['broadcast'] == 'm_packed':
                mul_inst.m1_closed = True
            elif self.attrs['broadcast'] == 'n':
                mul_inst.n = True
        # else: elem_wise mode, keep defaults (m1_closed=False, n=False)

        rec_inst.build()
        mul_inst.build()

        rec_inst.wait_return = 1
        mul_inst.wait_return = 1

        self.cfg.compute(rec_inst, False)
        self.cfg.compute(mul_inst, True)
        self.cfg.store(tensor_list[3])

        self.modify_info = self.cfg.modify_map

        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
