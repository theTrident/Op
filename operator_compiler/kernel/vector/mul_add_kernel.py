from typing import List
from AGOPS.utility import SHTensor, TernaryOp, VectorAttrs
import numpy as np
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, L1Block, AddInst
from AGOPS.utility import BracketExpr


class MulAddKernel(VecKernel):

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
        for i, t in enumerate(tensors):
            block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
            self.reg_table[t] = block
            if t.is_dynamic_shape():
                max_m = 1
                block.layout = (TernaryOp(BracketExpr(t.shape[-2]), max_m, '<'), (t.shape[0] + 15) / 16)
                block.length = BracketExpr(t.shape[-2])  # total m
            else:
                max_m = 1
                block.layout = (min(max_m, t.shape[-2]), int(np.ceil(t.shape[0] / 16)))
                block.length = 1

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

        mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[3]])
        mul_inst.build()
        mul_inst.wait_return = 1

        add_inst = AddInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[2]], self.reg_table[tensor_list[4]])
        add_inst.build()
        add_inst.wait_return = 1

        for inst in [mul_inst, add_inst]:
            last_en = True if inst == add_inst else False
            self.cfg.compute(inst, last_en)

        self.cfg.store(tensor_list[4])

        self.modify_info = self.cfg.modify_map

        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[2]].layout)

            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
