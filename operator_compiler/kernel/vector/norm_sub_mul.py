from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ParSel, SubsInst, MulsInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel


class SubMulKernel(VecKernel):
    """use for normalization sub mean mul var."""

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

    def ck_len_sync(self):
        return 0

    def alloc(self, tensors: List[SHTensor]):
        input_shape = self.tensor_in_list[0].shape
        in_block = L1Block([i for i in range(7)])
        res_block = L1Block([i + 7 for i in range(7)])
        var_block = L1Block([14])
        mean_block = L1Block([15])
        max_m = self.get_max_m(7, input_shape[-1])
        in_block.length = input_shape[-2]
        in_block.layout = (min(max_m, input_shape[-2]), input_shape[-1] // 16)

        var_block.length = 1
        var_block.layout = (1, 1)

        res_block.length = in_block.length
        res_block.layout = in_block.layout

        mean_block.length = var_block.length
        mean_block.layout = var_block.layout

        self.reg_table[tensors[0]] = in_block
        self.reg_table[tensors[1]] = mean_block
        self.reg_table[tensors[2]] = var_block
        self.reg_table[tensors[3]] = res_block

    def lowering(self) -> list:
        tensors = [*self.tensor_in_list, *self.tensor_out_list]
        self.alloc(tensors)

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1)
        self.cfg.load(0, tensors[0])
        self.cfg.load(1, tensors[1])
        self.cfg.load(2, tensors[2])

        mean_param = self.build_param(0, ParSel.add_par, 1, self.reg_table[tensors[1]].addr)
        self.cfg.set_parameter(mean_param)

        var_param = self.build_param(0, ParSel.mul_par, 1, self.reg_table[tensors[2]].addr)
        self.cfg.set_parameter(var_param)

        subs_inst = SubsInst(self.reg_table[tensors[0]], self.reg_table[tensors[-1]])
        mul_inst = MulsInst(self.reg_table[tensors[-1]], self.reg_table[tensors[-1]])
        subs_mul_inst = subs_inst + mul_inst
        subs_mul_inst.build()
        self.cfg.compute(subs_mul_inst, True)
        self.cfg.store(tensors[-1])
        self.modify_info = self.cfg.modify_map

        return [self.cfg.cfg]
