from AGOPS.operator_compiler.kernel.vector.vs_kernel import VSKernel
from AGOPS.operator_compiler.kernel.vector.helper import SubsInst, ParSel


class SubsKernel(VSKernel):

    def lowering(self) -> list:
        self.alloc()
        subs_inst = SubsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        subs_inst.build()

        if self.from_l1:
            addr = self.reg_table[self.tensor_in_list[1]].addr
            param = self.build_param(self.tensor_in_list[1].scalar, ParSel.add_par, from_l1=True, l1_addr=addr, l1_sel=self.l1_sel)
        else:
            param = self.build_param(self.tensor_in_list[1].scalar, ParSel.add_par)
        return super()._lowering(subs_inst, param)
