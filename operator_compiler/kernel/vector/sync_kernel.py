from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import Parameter, ParSel


class SyncKernel(VecKernel):

    def lowering(self) -> list:
        self.cfg.set_run_mode()
        self.core_id = [0, 1, 2, 3]
        param = Parameter()
        param.value = 0
        param.par_sel = ParSel.add_par
        self.cfg.set_parameter(param)
        if 'addr_id' in self.attrs:
            self.cfg.set_head_addr_id(self.attrs['addr_id'])

        return [self.cfg.cfg]
