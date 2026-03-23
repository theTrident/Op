# from termios import VLNEXT
from typing import List
from AGOPS.utility import SHTensor, Expr, L2, find_largest_divisor
from AGOPS.utility.task.sh.sh_type import VectorAttrs
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ExpInst, SubInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
import numpy as np


class SubExpKernel(VecKernel):
    """Custom kernel, only used for softmax at sora. """

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            # split core axis
            self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
            self.tensor_in_list[1] = self.split_core_axis(self.tensor_in_list[1])
            self.tensor_out_list[0] = self.split_core_axis(self.tensor_out_list[0])
            # shape norm
            input_shape = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(input_shape[1], self.prod(input_shape[2:])))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=(input_shape[1], self.prod(input_shape[2:])))
            self.set_core_id()

    def ck_len_sync(self):
        return 0

    def special_alloc(self, input_block, output_block, max_block, m, n):
        m_ = 16
        n_ = min(7 * 256 // m_, n)
        if 'align_enable' in self.attrs and self.attrs['align_enable'] == True:
            n_ = int(np.floor(n_ / 64)) * 64
            if isinstance(n, int) and n % 64 != 0:
                n_ = 16
        if m * n_ < 256 * 7 and n == 1:
            input_block.layout = (m, n_ // 16)
            input_block.length = m * ((n + (n_ - 1)) // n_)
            output_block.layout = input_block.layout
            output_block.length = input_block.length

            max_block.layout = (1, int(np.ceil(m / 16)))
            max_block.length = (m // m_) * ((n + (n_ - 1)) // n_)

            # set input and output strides.
            _width = self.tensor_in_list[0].ele_bytes
            _max_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            input_strides = [[n_ * _width // 32, m, (n + (n_ - 1)) // n_, 1], [1, n * _width // 32, n_ * _width // 32, 0]]
            max_strides = [[int(np.ceil(m / 16)) * 16 * _max_width // 32, (n + (n_ - 1)) // n_, m // m_, 1], [1, 0, m * _max_width // 32, 0]]
            output_strides = [[n_ * _o_width // 32, m, (n + (n_ - 1)) // n_, 1], [1, n * _o_width // 32, n_ * _o_width // 32, 0]]
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=input_strides)
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=max_strides)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=output_strides)
        else:
            input_block.layout = (16, n_ // 16)
            m_times = int(np.ceil(m / m_))
            input_block.length = m_times * 16 * ((n + (n_ - 1)) // n_)
            output_block.layout = input_block.layout
            output_block.length = input_block.length

            max_block.layout = (1, 1)
            max_block.length = m_times * ((n + (n_ - 1)) // n_)

            # set input and output strides.
            _width = self.tensor_in_list[0].ele_bytes
            _max_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            input_strides = [[n_ * _width // 32, m_, (n + (n_ - 1)) // n_, m_times], [1, n * _width // 32, n_ * _width // 32, m_ * n * _width // 32]]
            max_strides = [[m_ * _max_width // 32, (n + (n_ - 1)) // n_, m_times, 1], [1, 0, m_ * _max_width // 32, 0]]
            output_strides = [[n_ * _o_width // 32, m_, (n + (n_ - 1)) // n_, m_times],
                              [1, n * _o_width // 32, n_ * _o_width // 32, m_ * n * _o_width // 32]]
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=input_strides)
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=max_strides)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=output_strides)

    def get_tensor_strides(self, ele_width, M, N, m, n):
        m_times = (M + (m - 1)) // m
        return [[n * ele_width // L2.VECTOR_UNITS, m, (N + (n - 1)) // n, m_times],
                [1, N * ele_width // L2.VECTOR_UNITS, n * ele_width // L2.VECTOR_UNITS, m * N * ele_width // L2.VECTOR_UNITS]]

    def get_vec_strides(self, ele_width, M, N, m, n):
        m_times = (M + (m - 1)) // m
        return [[m * ele_width // L2.VECTOR_UNITS, (N + (n - 1)) // n, m_times, 1], [1, 0, m * ele_width // L2.VECTOR_UNITS, 0]]

    def alloc(self):
        input_shape = self.tensor_in_list[0].shape
        input_block = L1Block([i for i in range(7)])
        output_block = L1Block([i + 7 for i in range(7)])
        max_block = L1Block([14, 15])

        m = input_shape[-2]
        n = input_shape[-1]
        if isinstance(m, Expr) and isinstance(n, int):
            m_ = 16
            n_ = min(7 * 256 // m_, n)
            if n == 1:
                n_ = 16
            else:
                n_ = find_largest_divisor(n, n_)

            m_times = (m + (m_ - 1)) // m_
            Tlayout = (m_, n_ // 16)
            Tlength = m_times * m_ * ((n + (n_ - 1)) // n_)
            Vlayout = (1, m_ // 16)
            Vlength = m_times * ((n + (n_ - 1)) // n_)
            _i_width = self.tensor_in_list[0].ele_bytes
            _m_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            max_block.layout = Vlayout
            max_block.length = Vlength
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=self.get_vec_strides(_m_width, m, n, m_, n_))
            if n == 1:
                input_block.layout = Vlayout
                input_block.length = Vlength
                output_block.layout = Vlayout
                output_block.length = Vlength
                self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=self.get_vec_strides(_i_width, m, n, m_, n_))
                self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=self.get_vec_strides(_o_width, m, n, m_, n_))
            else:
                input_block.layout = Tlayout
                input_block.length = Tlength
                output_block.layout = Tlayout
                output_block.length = Tlength
                self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=self.get_tensor_strides(_i_width, m, n, m_, n_))
                self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=self.get_tensor_strides(_o_width, m, n, m_, n_))
        elif isinstance(m, int) and isinstance(n, Expr):
            n_ = 16
            m_ = max(m, 16)
            while m_ > 7 * 256 // n_:
                m_ = int((np.ceil(m_ / 2) + 15) // 16 * 16)

            m_times = (m + (m_ - 1)) // m_
            Tlayout = (m_, n_ // 16)
            Tlength = m_times * m_ * ((n + (n_ - 1)) // n_)
            Vlayout = (1, m_ // 16)
            Vlength = m_times * ((n + (n_ - 1)) // n_)
            _i_width = self.tensor_in_list[0].ele_bytes
            _m_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            max_block.layout = Vlayout
            max_block.length = Vlength
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=self.get_vec_strides(_m_width, m, n, m_, n_))
            input_block.layout = Tlayout
            input_block.length = Tlength
            output_block.layout = Tlayout
            output_block.length = Tlength
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=self.get_tensor_strides(_i_width, m, n, m_, n_))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=self.get_tensor_strides(_o_width, m, n, m_, n_))
        elif isinstance(m, Expr) and isinstance(n, Expr):
            m_ = 16
            n_ = 16
            m_times = (m + (m_ - 1)) // m_
            Tlayout = (m_, n_ // 16)
            Tlength = m_times * 16 * ((n + (n_ - 1)) // n_)
            Vlayout = (1, m_ // 16)
            Vlength = m_times * ((n + (n_ - 1)) // n_)
            _i_width = self.tensor_in_list[0].ele_bytes
            _m_width = self.tensor_in_list[1].ele_bytes
            _o_width = self.tensor_out_list[0].ele_bytes
            max_block.layout = Vlayout
            max_block.length = Vlength
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=self.get_vec_strides(_m_width, m, n, m_, n_))

            input_block.layout = Tlayout
            input_block.length = Tlength
            output_block.layout = Tlayout
            output_block.length = Tlength
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=self.get_tensor_strides(_i_width, m, n, m_, n_))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=self.get_tensor_strides(_o_width, m, n, m_, n_))
        else:
            if m * n > 7 * 256:
                # split n.
                m_ = 16
                n_ = min(7 * 256 // m_, n)
                if 'align_enable' in self.attrs and self.attrs['align_enable'] == True:
                    n_ = int(np.floor(n_ / 64)) * 64
                    if isinstance(n, int) and n % 64 != 0:
                        n_ = 16
                elif 'align_enable' in self.attrs and self.attrs['align_enable'] == False:
                    n_ = 16
                input_block.layout = (m_, n_ // 16)
                input_block.length = m * ((n + (n_ - 1)) // n_)
                output_block.layout = input_block.layout
                output_block.length = input_block.length

                max_block.layout = (1, m_ // 16)
                max_block.length = (m // m_) * ((n + (n_ - 1)) // n_)
                if m % m_ != 0:
                    self.special_alloc(input_block, output_block, max_block, m, n)
                else:
                    # set input and output strides.
                    _width = self.tensor_in_list[0].ele_bytes
                    _max_width = self.tensor_in_list[1].ele_bytes
                    _o_width = self.tensor_out_list[0].ele_bytes
                    input_strides = [[n_ * _width // 32, m_, (n + (n_ - 1)) // n_, m // m_],
                                     [1, n * _width // 32, n_ * _width // 32, m_ * n * _width // 32]]
                    max_strides = [[m_ * _max_width // 32, (n + (n_ - 1)) // n_, m // m_, 1], [1, 0, m_ * _max_width // 32, 0]]
                    output_strides = [[n_ * _o_width // 32, m_, (n + (n_ - 1)) // n_, m // m_],
                                      [1, n * _o_width // 32, n_ * _o_width // 32, m_ * n * _o_width // 32]]
                    self.tensor_in_list[0] = self.tensor_in_list[0].clone(strides=input_strides)
                    self.tensor_in_list[1] = self.tensor_in_list[1].clone(strides=max_strides)
                    self.tensor_out_list[0] = self.tensor_out_list[0].clone(strides=output_strides)
            else:
                if n // 16 == 0:
                    input_block.layout = (1, m // 16)
                    if m % 16 != 0:
                        input_block.layout = (1, int(np.ceil(m / 16)))
                    input_block.length = 1
                else:
                    input_block.layout = (m, n // 16)
                    input_block.length = m
                output_block.layout = input_block.layout
                output_block.length = input_block.length
                max_block.layout = (1, int(np.ceil(m / 16)))
                max_block.length = 1
        # enroll
        self.reg_table[self.tensor_in_list[0]] = input_block
        self.reg_table[self.tensor_in_list[1]] = max_block
        self.reg_table[self.tensor_out_list[0]] = output_block

    def lowering(self) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])
        sub_inst = SubInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[1]], self.reg_table[self.tensor_out_list[0]])
        input_shape = self.tensor_in_list[0].shape
        m = input_shape[-2]
        n = input_shape[-1]
        if n != 1:
            sub_inst.m1_closed = True

        exp_inst = ExpInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        sub_exp = sub_inst + exp_inst
        sub_exp.build()
        self.cfg.compute(sub_exp, True)
        self.cfg.store(self.tensor_out_list[0])

        input_shape = self.tensor_in_list[0].shape
        for _ in input_shape:
            if isinstance(_, Expr):
                self.modify_info = self.cfg.modify_map

                if self.cfg.dynamic_inst_idx:
                    op0_expr = self.cfg.change_layout_to_length(self.reg_tabel[self.tensor_in_list[0]].layout)
                    self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
                break
        return [self.cfg.cfg]
