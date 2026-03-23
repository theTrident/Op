from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, RsqrtInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel


class RsqrtKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        self.core_id = tensor_in_list[0].core_map.tile_id_list
        return super().construct(tensor_in_list, tensor_out_list, attrs)

    def alloc(self):
        assert not self.tensor_in_list[0].is_dynamic_shape()
        block_num = 2
        bank_num_per_block = self.pp_stride // block_num
        lop_block = L1Block([i for i in range(bank_num_per_block)])
        res_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)])

        lop_block.layout = min(bank_num_per_block * 256, self.tensor_in_list[0].num)
        lop_block.length = self.tensor_in_list[0].num

        res_block.layout = lop_block.layout
        res_block.length = lop_block.length
        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

    def lowering(self) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(pp=self.pp_stride)
        self.cfg.load(0, self.tensor_in_list[0])

        rsqrt_inst = RsqrtInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        rsqrt_inst.build()

        self.cfg.compute(rsqrt_inst, True)
        self.cfg.store(self.tensor_out_list[0])

        return [self.cfg.cfg]
