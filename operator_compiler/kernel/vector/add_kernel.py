from AGOPS.operator_compiler.kernel.vector.vvv_kernel_old import VVVKernelOld
from AGOPS.operator_compiler.kernel.vector.helper import AddInst


class AddKernel(VVVKernelOld):

    def lowering(self) -> list:
        if 'alloc_new' in self.attrs:
            return self.lower()
        else:   
            self.alloc()
            add_inst = AddInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[1]], self.reg_table[self.tensor_out_list[0]])

            if 'broadcast' in self.attrs:
                if self.attrs['broadcast'] == 'm_packed':
                    add_inst.m1_closed = True
                elif self.attrs['broadcast'] == 'n':
                    add_inst.n = True

            add_inst.build()

            return super()._lowering(add_inst)
