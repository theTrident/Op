from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.utility import SHTensor, VectorAttrs
from AGOPS.operator_compiler.kernel.vector.helper import ParSel, TopInst, L1Block


class KTop16(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.set_core_id()

    def alloc(self):
        b_in = L1Block([i for i in range(4)])
        b_out = L1Block([i + 4 for i in range(4)])
        b_in.layout = min(4 * 256, self.tensor_in_list[0].num)
        b_in.length = self.tensor_in_list[0].num

        # b_in.layout = 32
        # b_in.length = 32

        k = self.attrs[VectorAttrs.K]
        align_k = ((k + 15) // 16) * 16 if isinstance(k, int) else 16
        b_out.layout = align_k * 2
        b_out.length = align_k * 2
        # b_out.layout = 256 * 4
        # b_out.length = 256 * 4

        self.reg_table[self.tensor_in_list[0]] = b_in
        self.reg_table[self.tensor_out_list[0]] = b_out

    def ck_len_sync(self):
        return False

    # TODO: try ping-pang mode.
    def lowering(self) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(pp=0)
        self.cfg.load(0, self.tensor_in_list[0])
        _k_param = (self.attrs[VectorAttrs.K] << 16) + self.tensor_in_list[0].num
        k_len_param = self.build_param(_k_param, ParSel.top_k, is_float=False)
        top_inst = TopInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        top_inst.op0_rely_load = 0
        top_inst.build()
        self.cfg.set_parameter(k_len_param)
        self.cfg.compute(top_inst, True)
        self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=True, cast_bypass=1)

        return [self.cfg.cfg]
