from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, AddInst
from AGOPS.utility import SHTensor


class DitFusedGateAddKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis]
                    tensors[i] = t.clone(t.name, shape=_shape)
            self.tensor_in_list[0] = tensors[0]
            self.tensor_in_list[1] = tensors[1]
            self.tensor_in_list[2] = tensors[2]
            self.tensor_out_list[0] = tensors[-1]
            self.set_core_id()
        else:
            assert False

    def ck_len_sync(self):
        return False

    def alloc(self, tensors: List[SHTensor]):
        m, n = self.tensor_in_list[0].shape[-2:]
        b_in = L1Block([i for i in range(3)])
        b_new = L1Block([i + 3 for i in range(3)])
        b_gate = L1Block([14, 15])
        b_out = L1Block([i + 6 for i in range(3)])
        b_temp = L1Block([i + 9 for i in range(3)])

        b_in.layout = (min(3 * 256 // n, m), n // 16)
        b_in.length = m
        b_new.layout = b_in.layout
        b_new.length = b_in.length
        b_gate.layout = (1, 1)
        b_gate.length = 1
        b_out.layout = b_in.layout
        b_out.length = b_in.length
        b_temp.layout = b_in.layout
        b_temp.length = b_in.length

        self.reg_table[tensors[0]] = b_in
        self.reg_table[tensors[1]] = b_new
        self.reg_table[tensors[2]] = b_gate
        self.reg_table[tensors[3]] = b_temp
        self.reg_table[tensors[4]] = b_out

    def lowering(self) -> list:
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=0)
        in_1 = tensors[0]
        new = tensors[1]
        gate = tensors[2]
        temp = tensors[3]
        out = tensors[4]

        self.cfg.load(0, in_1)
        self.cfg.load(1, new)
        self.cfg.load(2, gate)
        mul_inst = MulInst(self.reg_table[new], self.reg_table[gate], self.reg_table[temp])
        mul_inst.n = True
        mul_inst.build()

        add_inst = AddInst(self.reg_table[temp], self.reg_table[in_1], self.reg_table[out])
        add_inst.build()

        self.cfg.compute(mul_inst)
        self.cfg.compute(add_inst, True)
        self.cfg.store(out)

        return [self.cfg.cfg]
