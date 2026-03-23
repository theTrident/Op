from typing import List
from AGOPS.utility import SHTensor, TernaryOp, Expr
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.utility.task.sh.sh_type import VectorAttrs


class PowKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list
            self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
        else:
            self.core_id = [i for i in range(4)]

    def ck_modify_en(self):
        """Check if dynamic shape, return whether to enable dynamic modification"""
        if self.tensor_in_list[0].is_dynamic_shape():
            return 1
        else:
            return 0

    def alloc(self):
        block_num = 2
        bank_num_per_block = self.pp_stride // block_num
        lop_block = L1Block([i for i in range(bank_num_per_block)])
        res_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)])

        input_tensor = self.tensor_in_list[0]
        max_layout = bank_num_per_block * 256

        if input_tensor.is_dynamic_shape():
            # Dynamic shape: use TernaryOp for conditional expression
            tensor_num = input_tensor.num
            lop_block.layout = TernaryOp(tensor_num, max_layout, '<')
            lop_block.length = tensor_num
        else:
            # Static shape
            lop_block.layout = min(max_layout, input_tensor.num)
            lop_block.length = input_tensor.num

        res_block.layout = lop_block.layout
        res_block.length = lop_block.length

        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

    def lowering(self) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(pp=self.pp_stride, mdf_en=self.ck_modify_en())
        self.cfg.load(0, self.tensor_in_list[0])

        pow_inst = MulInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])

        pow_inst.build()
        self.cfg.compute(pow_inst, True)
        self.cfg.store(self.tensor_out_list[0])

        # Handle dynamic shape modify map
        self.modify_info = self.cfg.modify_map
        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
