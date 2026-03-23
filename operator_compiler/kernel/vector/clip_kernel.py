from typing import List
from AGOPS.utility import SHTensor, VectorAttrs
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MaxsInst, MinsInst, ParSel


class ClipKernel(VecKernel):

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_shape)
            self.tensor_in_list[0] = tensors[0]
            self.tensor_out_list[0] = tensors[-1]
            self.set_core_id()
        else:
            assert False

    def alloc(self, tensors):
        b_in = L1Block([i for i in range(5)])
        b_temp = L1Block([(i + 5) for i in range(5)])
        b_out = L1Block([(i + 5 * 2) for i in range(5)])
        b_in.layout = min(self.tensor_in_list[0].shape[-1], 5 * 256)
        b_in.length = self.tensor_in_list[0].shape[-1]
        b_temp.layout = b_in.layout
        b_temp.length = b_in.length
        b_out.layout = b_in.layout
        b_out.length = b_in.length
        self.reg_table[tensors[0]] = b_in
        self.reg_table[tensors[1]] = b_temp
        self.reg_table[tensors[2]] = b_out

    def lowering(self) -> list:
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        maxs_inst = MaxsInst(self.reg_table[tensors[0]], self.reg_table[tensors[1]])
        mins_inst = MinsInst(self.reg_table[tensors[1]], self.reg_table[tensors[2]])
        maxs_inst.build()
        mins_inst.build()
        lower_bounder = self.build_param(self.attrs[VectorAttrs.min_value], ParSel.comp_par)
        upper_bounder = self.build_param(self.attrs[VectorAttrs.max_value], ParSel.comp_par)

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=0, mdf_en=0)
        self.cfg.load(0, tensors[0])
        self.cfg.set_parameter(lower_bounder)
        self.cfg.compute(maxs_inst)
        self.cfg.set_parameter(upper_bounder)
        self.cfg.compute(mins_inst, True)
        self.cfg.store(tensors[-1])

        return [self.cfg.cfg]
