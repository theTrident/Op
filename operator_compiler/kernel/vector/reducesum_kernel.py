from AGOPS.operator_compiler.kernel.vector.reduce_kernel import ReduceKernel
from AGOPS.operator_compiler.kernel.vector.helper import ReduceSumInst


class ReduceSumKernel(ReduceKernel):

    def lowering(self) -> list:
        self.alloc()
        reduce_sum_inst = ReduceSumInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        if 'axis' in self.attrs and self.attrs['axis'] == -2:
            reduce_sum_inst.enable_reduce_m()
            reduce_sum_inst.build(0)
        else:
            reduce_sum_inst.build()

        return super()._lowering(reduce_sum_inst)
