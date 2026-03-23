from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ReduceMaxInst, MaxInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
import numpy as np


class UpdateGlobalMaxKernel(VecKernel):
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
        '''op0, op1, op2, res'''
        bank_addr_per_block = [0, 13, 14, 15]
        bank_num_per_block = [13, 1, 1, 1]
        for i, t in enumerate(tensors):
            block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
            self.reg_table[t] = block
            if i == 0:
                if isinstance(t.shape[-2], (int, np.integer)):
                    block.layout = (min(16, t.shape[-2]), t.shape[-1] // 16)
                else:
                    # Dynamic length: use full 16 rows, length handled separately
                    block.layout = (16, t.shape[-1] // 16)
                block.length = t.shape[-2]
            else:
                block.layout = (1, 1)
                if isinstance(t.shape[-2], (int, np.integer)):
                    block.length = int(np.ceil(t.shape[-2] / 16))
                else:
                    # Dynamic length: compute ceil(len / 16) symbolically
                    block.length = (t.shape[-2] + 15) // 16

    def ck_len_sync(self):
        if len(self.tensor_in_list) == 1:
            return True
        else:
            return False

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(1)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])

        reduce_max_inst = ReduceMaxInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]])
        reduce_max_inst.build()

        max_inst = MaxInst(self.reg_table[tensor_list[2]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[3]])
        max_inst.build()
        max_inst.wait_return = 1

        for inst in [reduce_max_inst, max_inst]:
            last_en = True if inst == max_inst else False
            self.cfg.compute(inst, last_en)

        self.cfg.store(tensor_list[3])
        return [self.cfg.cfg]
