from AGOPS.operator_compiler.kernel.vector.vvv_kernel_old import VVVKernelOld
from AGOPS.operator_compiler.kernel.vector.helper import MulsInst, AddInst, ParSel, L1Block


class MulsAddKernel(VVVKernelOld):

    def alloc(self):
        block_num = 2 + 1
        bank_num_per_block = self.pp_stride // block_num
        lop_block = L1Block([i for i in range(bank_num_per_block)])
        lop_block.length = self.tensor_in_list[0].num
        self.set_block_len(lop_block, self.tensor_in_list[0], bank_num_per_block)

        rop_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)])
        rop_block.length = self.tensor_in_list[1].num
        self.set_block_len(rop_block, self.tensor_in_list[1], bank_num_per_block)

        res_block = L1Block([i + bank_num_per_block * 2 for i in range(bank_num_per_block)])
        res_block.length = self.tensor_out_list[0].num
        self.set_block_len(res_block, self.tensor_out_list[0], bank_num_per_block)

        # enroll
        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_in_list[1]] = rop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

    def lowering(self) -> list:
        self.alloc()
        # set mul scalar.
        param = self.build_param(self.tensor_in_list[2].scalar, ParSel.mul_par)
        self.cfg.set_parameter(param)
        ph = L1Block([0])
        muls_inst = MulsInst(self.reg_table[self.tensor_in_list[0]], ph)
        add_inst = AddInst(ph, self.reg_table[self.tensor_in_list[1]], self.reg_table[self.tensor_out_list[0]])
        muls_add_inst = muls_inst + add_inst
        muls_add_inst.build()
        return super()._lowering(muls_add_inst)
