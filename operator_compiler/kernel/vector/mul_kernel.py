from AGOPS.operator_compiler.kernel.vector.vvv_kernel_old import VVVKernelOld
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, OpLength


class MulKernel(VVVKernelOld):

    def lowering(self) -> list:
        if 'alloc_new' in self.attrs:
            return self.lower()
        else:
            self.alloc()
            mul_inst = MulInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_in_list[1]],
                               self.reg_table[self.tensor_out_list[0]])
            if 'broadcast' in self.attrs:
                if self.attrs['broadcast'] == 'm_packed':
                    mul_inst.m1_closed = True
                elif self.attrs['broadcast'] == 'n':
                    mul_inst.n = True
            elif 'softmax_pipe' in self.attrs:
                mul_inst.softmax_pipe = True

            mul_inst.build()
            if 'softmax_pipe' in self.attrs:
                mul_inst.op1_length_sel = OpLength.m1_close_packed
            return super()._lowering(mul_inst)
