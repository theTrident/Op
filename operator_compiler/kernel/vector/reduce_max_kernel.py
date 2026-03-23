from AGOPS.operator_compiler.kernel.vector.reduce_kernel import ReduceKernel
from AGOPS.operator_compiler.kernel.vector.helper import ReduceMaxInst


class ReduceMaxKernel(ReduceKernel):

    def lowering(self) -> list:
        self.alloc()
        sotre = False if 'softmax_pipe' in self.attrs else True

        reduce_max_inst = ReduceMaxInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        reduce_max_inst.build()
        return super()._lowering(reduce_max_inst, store=sotre)
