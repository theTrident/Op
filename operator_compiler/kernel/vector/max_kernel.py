from typing import List
from AGOPS.utility import SHTensor, VectorAttrs
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MaxInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
# import numpy as np


class MaxKernel(VecKernel):
    """Custom kernel, only used for softmax at sora. """

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        for i in range(2):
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
        '''op0, op1, res'''
        bank_addr_per_block = [0, 5, 10]
        bank_num_per_block = [5, 5, 5]
        for i, t in enumerate(tensors):
            block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
            self.reg_table[t] = block
            t_shape_axis_0_align = (t.shape[-2] + 15) // 16
            block.layout = (1, t_shape_axis_0_align)
            block.length = t_shape_axis_0_align

    def ck_len_sync(self):
        if len(self.tensor_in_list) == 1:
            return True
        else:
            return False

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(0)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])

        max_inst = MaxInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        max_inst.build()
        max_inst.wait_return = 1

        for inst in [max_inst]:
            last_en = True if inst == max_inst else False
            self.cfg.compute(inst, last_en)

        self.cfg.store(tensor_list[2])

        if tensor_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
