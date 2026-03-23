from AGOPS.operator_compiler.kernel.vector.vs_kernel import VSKernel
from AGOPS.operator_compiler.kernel.vector.helper import AddsInst, ParSel


class AddsKernel(VSKernel):

    def lowering(self) -> list:
        self.alloc()
        adds_inst = AddsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        adds_inst.build()

        param = self.build_param(self.tensor_in_list[1].scalar, ParSel.add_par)
        return super()._lowering(adds_inst, param)
