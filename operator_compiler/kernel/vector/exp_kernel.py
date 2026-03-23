from AGOPS.operator_compiler.kernel.vector.helper import ExpInst
from AGOPS.operator_compiler.kernel.vector.vv_kernel import VvKernel


class ExpKernel(VvKernel):

    def lowering(self) -> list:
        self.alloc()
        exp_inst = ExpInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])

        exp_inst.build()

        return super().lowering(exp_inst)
