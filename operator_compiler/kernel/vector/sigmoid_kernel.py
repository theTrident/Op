from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ExpInst, SubsInst, MulsInst, RecInst, MulInst, ParSel
from AGOPS.utility import SHTensor, TernaryOp, VectorAttrs


class SigmoidKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs={}):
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
            self.tensor_in_list[1] = tensors[1]
            self.tensor_out_list[0] = tensors[-1]
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list
        else:
            self.core_id = [i for i in range(4)]

    def ck_len_sync(self):
        return 0

    def alloc(self, tensors):
        bank_num_per_block = 2
        in0_block = L1Block([i for i in range(bank_num_per_block)])
        muls_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)])
        exp_block = L1Block([i + bank_num_per_block * 2 for i in range(bank_num_per_block)])
        subs_block = L1Block([i + bank_num_per_block * 3 for i in range(bank_num_per_block)])
        rec_block = L1Block([i + bank_num_per_block * 4 for i in range(bank_num_per_block)])
        mul_block = L1Block([i + bank_num_per_block * 5 for i in range(bank_num_per_block)])

        self.reg_table[tensors[0]] = in0_block
        self.reg_table[tensors[2]] = muls_block
        self.reg_table[tensors[3]] = exp_block
        self.reg_table[tensors[4]] = subs_block
        self.reg_table[tensors[5]] = rec_block
        if self.attrs['act_fn'] == 'swish':
            self.reg_table[tensors[6]] = mul_block

        if self.tensor_in_list[0].is_dynamic_shape():
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.get_tensor_num()
                    self.reg_table[t].layout = TernaryOp(t.get_tensor_num(), bank_num_per_block * 256, '<')
        else:
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.num
                    self.reg_table[t].layout = min(bank_num_per_block * 256, t.num)

    def lowering(self) -> list:
        temp_space_num = 3 if self.attrs['act_fn'] == 'sigmoid' else 4
        tensor_list = self.get_all_tensor(temp_space_num)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, self.tensor_in_list[0])
        param = self.build_param(tensor_list[1].scalar, ParSel.mul_par)
        self.cfg.set_parameter(param)

        muls_inst = MulsInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[2]])
        muls_inst.build()
        self.cfg.compute(muls_inst, False)

        exp_inst = ExpInst(self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]])
        exp_inst.build()
        self.cfg.compute(exp_inst, False)

        param = self.build_param(tensor_list[1].scalar, ParSel.add_par)
        self.cfg.set_parameter(param)
        subs_inst = SubsInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[4]])
        subs_inst.build()
        self.cfg.compute(subs_inst, False)

        rec_inst = RecInst(self.reg_table[tensor_list[4]], self.reg_table[tensor_list[5]])
        rec_inst.build()
        last_en = 1 if self.attrs['act_fn'] == 'sigmoid' else 0
        self.cfg.compute(rec_inst, last_en=last_en)

        if self.attrs['act_fn'] == 'swish':
            mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[5]], self.reg_table[tensor_list[6]])
            mul_inst.build()
            self.cfg.compute(mul_inst, True)

        self.cfg.store(tensor_list[-1])

        if tensor_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        return [self.cfg.cfg]
