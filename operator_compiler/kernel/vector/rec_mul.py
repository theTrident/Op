from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, RecInst, MulInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel


class RecMulKernel(VecKernel):

    def __init__(self, name):
        """Custom kernel, only used for softmax for lora."""
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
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

    def alloc(self, tensors: List[SHTensor]):
        input_shape = tensors[0].shape
        input_block = L1Block([i for i in range(7)])
        output_block = L1Block([i + 7 for i in range(7)])
        sum_block = L1Block([14])
        rec_block = L1Block([15])
        m = input_shape[-2]
        n = input_shape[-1]
        if m * n > 7 * 256:
            # split n.
            m_ = 16
            n_ = min(7 * 256 // m_, n)
            input_block.layout = (m_, n_ // 16)
            input_block.length = m * ((n + (n_ - 1)) // n_)
            output_block.layout = input_block.layout
            output_block.length = input_block.length

            sum_block.layout = (1, m_ // 16)
            sum_block.length = input_block.length
            rec_block.layout = sum_block.layout
            rec_block.length = sum_block.length

            # set input and output strides.
            _width = self.tensor_in_list[0].ele_bytes
            _max_width = self.tensor_in_list[1].ele_bytes
            _out_width = self.tensor_out_list[0].ele_bytes
            input_strides = [[n_ * _width // 32, m_, (n + (n_ - 1)) // n_, m // m_], [1, n * _width // 32, n_ * _width // 32, m_ * n * _width // 32]]

            max_strides = [[m_ * _max_width // 32, (n + (n_ - 1)) // n_, m // m_, 1], [1, 0, m_ * _max_width // 32, 0]]

            output_strides = [[n_ * _out_width // 32, m_, (n + (n_ - 1)) // n_, m // m_],
                              [1, n * _out_width // 32, n_ * _out_width // 32, m_ * n * _out_width // 32]]

            tensors[0] = self.tensor_in_list[0].clone(strides=input_strides)
            tensors[1] = self.tensor_in_list[1].clone(strides=max_strides)
            tensors[-1] = self.tensor_out_list[0].clone(strides=output_strides)
        else:
            input_block.layout = (m, n // 16)
            input_block.length = m
            output_block.layout = input_block.layout
            output_block.length = input_block.length
            m_pack = (m + 15) // 16
            sum_block.layout = (1, m_pack)
            sum_block.length = 1
            rec_block.layout = sum_block.layout
            rec_block.length = sum_block.length
        # enroll
        self.reg_table[tensors[0]] = input_block
        self.reg_table[tensors[1]] = sum_block
        self.reg_table[tensors[2]] = rec_block
        self.reg_table[tensors[-1]] = output_block

    def lowering(self) -> list:
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1)
        self.cfg.load(0, tensors[0])
        self.cfg.load(1, tensors[1])
        rec_inst = RecInst(self.reg_table[tensors[1]], self.reg_table[tensors[2]])
        mul_inst = MulInst(self.reg_table[tensors[0]], self.reg_table[tensors[2]], self.reg_table[tensors[-1]])
        mul_inst.m1_closed = True
        rec_inst.build()
        mul_inst.build()

        self.cfg.compute(rec_inst)
        self.cfg.compute(mul_inst, True)
        self.cfg.store(tensors[-1])

        return [self.cfg.cfg]
