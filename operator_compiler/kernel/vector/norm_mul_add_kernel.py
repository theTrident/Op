from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, AddInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel


class NormMulAddKernel(VecKernel):
    """used for normalization mul weight add bias."""

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
            self.tensor_out_list[0] = self.split_core_axis(self.tensor_out_list[0])
            self.set_core_id()
        else:
            self.set_core_id()

    def alloc(self, tensors: List[SHTensor]):
        input_shape = self.tensor_in_list[0].shape
        in_block = L1Block([i for i in range(4)])
        ph_block = L1Block([i + 4 for i in range(4)])
        res_block = L1Block([i + 8 for i in range(4)])

        weight_block = L1Block([14])
        bias_block = L1Block([15])

        max_m = self.get_max_m(7, input_shape[-1])
        in_block.length = input_shape[-2]
        in_block.layout = (min(max_m, input_shape[-2]), input_shape[-1] // 16)

        ph_block.length = in_block.length
        ph_block.layout = in_block.layout

        weight_block.length = 1
        weight_block.layout = (1, input_shape[-1] // 16)

        bias_block.length = weight_block.length
        bias_block.layout = weight_block.layout

        res_block.length = in_block.length
        res_block.layout = in_block.layout

        self.reg_table[tensors[0]] = in_block
        self.reg_table[tensors[1]] = weight_block
        self.reg_table[tensors[2]] = bias_block
        self.reg_table[tensors[3]] = ph_block
        self.reg_table[tensors[4]] = res_block

    def ck_len_sync(self):
        return 0

    def lowering(self) -> list:
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1)
        self.cfg.load(0, tensors[0])
        self.cfg.load(1, tensors[1])
        self.cfg.load(2, tensors[2])

        mul_inst = MulInst(self.reg_table[tensors[0]], self.reg_table[tensors[1]], self.reg_table[tensors[3]])
        mul_inst.n = True
        mul_inst.build()

        add_inst = AddInst(self.reg_table[tensors[3]], self.reg_table[tensors[2]], self.reg_table[tensors[4]])
        add_inst.n = True
        add_inst.build()

        self.cfg.compute(mul_inst)
        self.cfg.compute(add_inst, True)

        self.cfg.store(tensors[-1])

        self.modify_info = self.cfg.modify_map

        return [self.cfg.cfg]
