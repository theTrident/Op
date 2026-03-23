from AGOPS.operator_compiler.kernel.vector.vv_kernel import VvKernel
from AGOPS.operator_compiler.kernel.vector.helper import RecInst


class RecKernel(VvKernel):

    def lowering(self) -> list:
        self.alloc()
        rec_inst = RecInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])

        rec_inst.build()

        return super().lowering(rec_inst)
