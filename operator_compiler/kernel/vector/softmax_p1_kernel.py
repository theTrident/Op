from typing import List
from AGOPS.utility import SHTensor, VectorAttrs, TernaryOp

from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ParSel, Parameter, SubInst, ExpInst


class SoftmaxP1Kernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.mn_mode = True

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        # self.mn_mode =
        self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
        self.tensor_out_list[0] = self.split_core_axis(self.tensor_out_list[0])
        self.set_core_id()

    def alloc(self, tensors: List[SHTensor]):
        lop_block = L1Block([i for i in range(7)])
        res_block = L1Block([i + 7 for i in range(7)])
        max_block = L1Block([14])

        n = tensors[0].shape[-1]
        if self.tensor_in_list[0].is_dynamic_shape():
            lop_block.layout = TernaryOp(n, 7 * 256, '<')
            lop_block.length = n
        else:
            lop_block.layout = min(n, 7 * 256)
            lop_block.length = n

        res_block.layout = lop_block.layout
        res_block.length = lop_block.length

        max_block.layout = 1
        max_block.layout = 1

        self.reg_table[tensors[0]] = lop_block
        self.reg_table[tensors[-1]] = res_block
        self.reg_table[tensors[1]] = max_block

    def lowering(self):
        tensors = self.get_all_tensor(1)
        ph = L1Block([0])
        self.alloc(tensors)

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=0, mdf_en=self.tensor_in_list[0].is_dynamic_shape())
        self.cfg.load(0, self.tensor_in_list[0])
        # set reduce length.
        _param = Parameter()
        _param.par_sel = ParSel.reduce_length
        _param.value = (1 << 16) + (self.tensor_in_list[0].shape[-1] + 31) // 32
        self.cfg.set_parameter(_param)
        # set max value
        _param.par_sel = ParSel.add_par
        _param.from_l1 = True
        _param.l1_addr = self.reg_table[tensors[1]].addr
        _param.value = 0
        self.cfg.set_parameter(_param)
        # softmax pipeline.
        sub_inst = SubInst(self.reg_table[tensors[0]], self.reg_table[tensors[1]], ph)
        sub_inst.m1_closed = True
        sub_inst.softmax_pipe = 1
        exp_inst = ExpInst(ph, self.reg_table[tensors[-1]])
        sub_exp = sub_inst + exp_inst
        sub_exp.build()
        sub_exp.add_mode = 5  # subs
        sub_exp.wait_return = 0

        self.cfg.compute(sub_exp, last_en=True)
        self.cfg.store(self.tensor_out_list[0])
        self.modify_info = self.cfg.modify_map
        if self.cfg.dynamic_inst_idx or self.cfg.dynamic_param_idx:
            if self.cfg.dynamic_inst_idx and self.cfg.dynamic_param_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0_param] = [[self.cfg.dynamic_inst_idx, op0_expr],
                                                                   [self.cfg.dynamic_param_idx, self.cfg.dynamic_param_value]]
            elif self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
            elif self.cfg.dynamic_param_idx:
                self.cfg.modify_map[VectorAttrs.inst_param] = [self.cfg.dynamic_param_idx, self.cfg.dynamic_param_value]

        return [self.cfg.cfg]
