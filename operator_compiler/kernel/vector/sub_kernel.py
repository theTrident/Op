from AGOPS.operator_compiler.kernel.vector.vvv_kernel_old import VVVKernelOld
from AGOPS.operator_compiler.kernel.vector.helper import SubInst


class SubKernel(VVVKernelOld):

    def lowering(self) -> list:
        self.alloc()
        sub_inst = SubInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[1]], self.reg_table[self.tensor_out_list[0]])
        if 'broadcast' in self.attrs:
            if self.attrs['broadcast'] == 'm_packed':
                sub_inst.m1_closed = True
            elif self.attrs['broadcast'] == 'n':
                sub_inst.n = True

        sub_inst.build()

        return super()._lowering(sub_inst)
