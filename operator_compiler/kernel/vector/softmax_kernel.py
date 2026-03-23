from typing import List
from AGOPS.utility import SHTensor, TernaryOp, VectorAttrs

from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, ReduceMaxInst, SubInst, ExpInst, L1Block, ParSel, MulsInst, AddInst
from AGOPS.utility import Vector_L1 as L1, BracketExpr


class SoftmaxKernel(VecKernel):

    def __init__(self, name: str):
        super().__init__(name)
        self.valid_len = None
        self.fused = False  # the switch for fused muls_add.
        self.scalar = False

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if len(tensor_in_list) != 1:
            self.scalar = True
            if len(tensor_in_list) == 3:
                self.fused = True
        self.valid_len = attrs[VectorAttrs.valid_len] if VectorAttrs.valid_len in attrs else \
            self.tensor_in_list[0].shape[-1]
        if self.tensor_in_list[0].core_map:
            core_map = self.tensor_in_list[0].core_map
            tile_axis = self.tensor_in_list[0].core_map.axis
            tile_shape = list(self.tensor_in_list[0].shape)
            tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=tile_shape)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=tile_shape)

            if len(self.tensor_in_list) != 1:
                if len(self.tensor_in_list) == 3:
                    tile_shape = list(self.tensor_in_list[2].shape)
                    tile_axis = self.tensor_in_list[2].core_map.axis
                    tile_shape[tile_axis] = tile_shape[tile_axis] // core_map.tile_num
                    self.tensor_in_list[2] = self.tensor_in_list[2].clone(shape=tile_shape)
            self.set_core_id()

    def alloc(self, tensors: List[SHTensor]):
        block_num = len(tensors)
        bank_num_per_block = L1.L1_BANK_NUM // block_num
        for i, t in enumerate(tensors):
            block = L1Block([j + bank_num_per_block * i for j in range(bank_num_per_block)])
            self.reg_table[t] = block
            if t.is_placeholder:
                continue
            if t.is_dynamic_shape():
                max_m = bank_num_per_block * 256 / BracketExpr(BracketExpr(BracketExpr(t.shape[-1]) + 31) // 32 * 32)
                block.layout = (TernaryOp(BracketExpr(t.shape[-2]), max_m, '<'), BracketExpr(t.shape[-1]) // 16)
                block.length = BracketExpr(t.shape[-2])  # total m
            else:
                max_m = min(bank_num_per_block * 256 // ((t.shape[-1] + 31) // 32 * 32), 64)
                block.layout = (min(max_m, t.shape[-2]), t.shape[-1] // 16)
                block.length = t.shape[-2]

    def ck_len_sync(self):
        if len(self.tensor_in_list) == 1:
            return True
        else:
            return False

    def lowering(self) -> list:
        if self.scalar:
            scalar = self.tensor_in_list[1]
      

        if self.fused:
            scalar = self.tensor_in_list[1]
            bias = self.tensor_in_list[2]
            self.tensor_in_list = [self.tensor_in_list[0], self.tensor_in_list[2]]

        tensor_list = self.get_all_tensor(1)
        ph = L1Block([0])
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, tensor_list[0])

        if self.fused:
            self.cfg.load(1, tensor_list[1])

        if self.scalar:
            _param = self.build_param(scalar.scalar, ParSel.mul_par)
            self.cfg.set_parameter(_param)
            self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[0]].layout
            muls_inst = MulsInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[3]])
            muls_inst.build()
            self.cfg.compute(muls_inst)


        if self.fused:
            _param = self.build_param(scalar.scalar, ParSel.mul_par)
            self.cfg.set_parameter(_param)
            self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[0]].layout
            add_inst = AddInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
            if self.tensor_in_list[0].is_dynamic_shape():
                if 'broadcast' in self.attrs:
                    add_inst.n = True
            else:
                if self.tensor_in_list[1].shape[-2] != self.tensor_in_list[0].shape[-2]:
                    add_inst.n = True
            add_inst.build()
            self.cfg.compute(add_inst)

        # set valid length param.
        if not (self.valid_len == self.tensor_in_list[0].shape[-1]):
            restore_valid_len = self.build_param(0, ParSel.mn_tail)
            valid_len_param = self.build_param(self.valid_len % 32 + 2**31, ParSel.mn_tail)
        if not (self.valid_len == self.tensor_in_list[0].shape[-1]):
            self.cfg.set_parameter(valid_len_param)
        # reduce max.
        if self.fused:
            # self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[0]].layout
            reduce_max_inst = ReduceMaxInst(self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]])
        elif not self.fused and self.scalar:
            reduce_max_inst = ReduceMaxInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[2]])
        else:
            reduce_max_inst = ReduceMaxInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[-1]])
        reduce_max_inst.build()
        self.cfg.compute(reduce_max_inst)

        # restore valid length.
        if not (self.valid_len == self.tensor_in_list[0].shape[-1]):
            self.cfg.set_parameter(restore_valid_len)
        # softmax pipe sub -> exp -> reducesum -> rec
        # set valid length first.
        if not (self.valid_len == self.tensor_in_list[0].shape[-1]):
            self.cfg.set_parameter(valid_len_param)
        if self.fused:
            # self.reg_table[tensor_list[0]].layout = (1, self.reg_table[tensor_list[0]].layout[0] // 16)
            self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[-1]].layout
            sub_inst = SubInst(self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]], ph)
            sub_inst.m1_closed = True
            sub_inst.softmax_pipe = 1
            exp_inst = ExpInst(ph, self.reg_table[tensor_list[0]])
        elif not self.fused and self.scalar:
            # self.reg_table[tensor_list[3]].layout = (1, self.reg_table[tensor_list[3]].layout[0] / 16)
            self.reg_table[tensor_list[3]].layout = self.reg_table[tensor_list[-1]].layout
            sub_inst = SubInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[2]], ph)
            sub_inst.m1_closed = True
            sub_inst.softmax_pipe = 1
            exp_inst = ExpInst(ph, self.reg_table[tensor_list[0]])      
        else:
            self.reg_table[tensor_list[2]].layout = (1, self.reg_table[tensor_list[2]].layout[0] / 16)
            self.reg_table[tensor_list[1]].layout = self.reg_table[tensor_list[0]].layout
            sub_inst = SubInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]], ph)
            sub_inst.m1_closed = True
            sub_inst.softmax_pipe = 1
            exp_inst = ExpInst(ph, self.reg_table[tensor_list[1]])


        sub_exp = sub_inst + exp_inst
        sub_exp.build()
        self.cfg.compute(sub_exp)

        # restore valid length.
        if not (self.valid_len == self.tensor_in_list[0].shape[-1]):
            self.cfg.set_parameter(restore_valid_len)
        if self.fused or self.scalar:
            # self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[0]].layout
            # self.reg_table[tensor_list[0]].layout = self.reg_table[tensor_list[0]].layout
            mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[0]], self.reg_table[tensor_list[3]])
            mul_inst.m1_closed = True
            mul_inst.softmax_pipe = 1
            mul_inst.build()
            mul_inst.wait_return = 1
        else:
            self.reg_table[tensor_list[2]].layout = self.reg_table[tensor_list[1]].layout
            mul_inst = MulInst(self.reg_table[tensor_list[1]], self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]])
            mul_inst.m1_closed = True
            mul_inst.softmax_pipe = 1
            mul_inst.build()
            mul_inst.wait_return = 0
        self.cfg.compute(mul_inst, last_en=True)

  

        if self.fused or self.scalar:
            self.cfg.store(tensor_list[3])
    
        else:
            self.cfg.store(tensor_list[2])

        self.modify_info = self.cfg.modify_map

        if self.cfg.dynamic_inst_idx:
            if self.fused or self.scalar:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[3]].layout)
            else:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[2]].layout)

            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]

