from AGOPS.operator_compiler.kernel.vector.vs_kernel import VSKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulsInst, ParSel


class DivsKernel(VSKernel):
    """Divs Kernel - uses VSKernel's dynamic support.

    VSKernel already handles:
    - alloc(): TernaryOp for dynamic layout
    - _lowering(): mdf_en=1 and modify_map
    """

    def lowering(self) -> list:
        self.alloc()
        muls_inst = MulsInst(
            self.reg_table[self.tensor_in_list[0]],
            self.reg_table[self.tensor_out_list[0]]
        )
        muls_inst.build()

        # Divs = Muls(1/scalar)
        scalar = self.tensor_in_list[1].scalar
        inv_scalar = 1.0 / scalar

        if self.from_l1:
            addr = self.reg_table[self.tensor_in_list[1]].addr
            param = self.build_param(inv_scalar, ParSel.mul_par, from_l1=True, l1_addr=addr, l1_sel=self.l1_sel)
        else:
            param = self.build_param(inv_scalar, ParSel.mul_par)

        # VSKernel._lowering() handles dynamic shape automatically
        return super()._lowering(muls_inst, param)
