from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import (
    MulsInst, SubsInst, AddsInst, ConditionBypassInst, L1Block, ParSel
)
from AGOPS.utility import VectorAttrs, SHTensor, TernaryOp


class VSVKernel(VecKernel):

    def __init__(self, name: str):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs=...):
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
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list
        else:
            self.core_id = [i for i in range(4)]

    def ck_len_sync(self):
        return 0

    def alloc(self):
        bank_num = 8
        lop_block = L1Block([i for i in range(bank_num)])
        res_block = L1Block([i + bank_num for i in range(bank_num)])

        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

        tensors = [*self.tensor_in_list, *self.tensor_out_list]

        if tensors[0].is_dynamic_shape():
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.get_tensor_num()
                    self.reg_table[t].layout = TernaryOp(t.get_tensor_num(), bank_num * 256, "<")
        else:
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.num
                    self.reg_table[t].layout = min(bank_num * 256, t.num)

    def lowering(self):
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        scalar_val = self.tensor_in_list[1].scalar
        has_dynamic_scalar = scalar_val is not None and not isinstance(scalar_val, (int, float))
        mdf_en = 1 if self.tensor_in_list[0].is_dynamic_shape() or has_dynamic_scalar else 0
        self.cfg.set_run_mode(mdf_en=mdf_en)
        self.cfg.load(0, self.tensor_in_list[0])
        if 'vsv_op' in self.attrs:
            if self.attrs['vsv_op'] == 'Muls':
                par_sel = ParSel.mul_par
            elif self.attrs['vsv_op'] == 'Bypass':
                # Route parameter to condition module for bypass operation
                # condition_mode=0 (scalar=0.0) disables condition logic → pure passthrough
                par_sel = ParSel.condition_mode
            else:
                par_sel = ParSel.add_par
        else:
            AttributeError

        param = self.build_param(self.tensor_in_list[1].scalar, par_sel=par_sel)
        self.cfg.set_parameter(param)

        op_inst = None
        if 'vsv_op' in self.attrs:
            if self.attrs['vsv_op'] == 'Muls':
                op_inst = MulsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
            elif self.attrs['vsv_op'] == 'Adds':
                op_inst = AddsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
            elif self.attrs['vsv_op'] == 'Subs':
                op_inst = SubsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
            elif self.attrs['vsv_op'] == 'Bypass':
                op_inst = ConditionBypassInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        else:
            AttributeError
        op_inst.build()
        self.cfg.compute(op_inst, True)
        self.cfg.store(self.tensor_out_list[0])

        if self.tensor_in_list[0].is_dynamic_shape() or self.cfg.dynamic_param_idx:
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
            if self.cfg.dynamic_param_idx:
                self.cfg.modify_map[VectorAttrs.inst_param] = [self.cfg.dynamic_param_idx, self.cfg.dynamic_param_value]
        return [self.cfg.cfg]
