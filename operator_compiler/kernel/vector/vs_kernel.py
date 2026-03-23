from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import Instruction, L1Block, Parameter
from AGOPS.utility import TernaryOp, VectorAttrs, SHTensor


class VSKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8
        self.modify_info = []
        self.from_l1 = False
        self.l1_sel = 0

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs={}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.from_l1 = True if 'from_l1' in self.attrs else False
        self.l1_sel = self.attrs['l1_sel'] if 'l1_sel' in self.attrs else 0
        if self.from_l1:
            self.pp_stride = 7

        if self.tensor_in_list[0].core_map:
            core_map = self.tensor_in_list[0].core_map
            _axis = core_map.axis
            _shape = list(self.tensor_in_list[0].shape)
            _shape[_axis] = _shape[_axis] // core_map.tile_num
            self.tensor_in_list[0] = self.tensor_in_list[0].clone('vs_in', shape=_shape)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone('vs_out', shape=_shape)
            self.core_id = core_map.tile_id_list
            if self.from_l1:
                _core_map = self.tensor_in_list[0].core_map
                _shape = list(self.tensor_in_list[1].shape)
                _shape[_core_map.axis] = _shape[_core_map.axis] // core_map.tile_num
                self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=_shape)
        else:
            self.core_id = [i for i in range(4)]

    def alloc(self):
        block_num = 2
        bank_num_per_block = self.pp_stride // block_num
        lop_block = L1Block([i for i in range(bank_num_per_block)])
        res_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)])

        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_out_list[0]] = res_block
        if self.from_l1:
            tensors = [self.tensor_in_list[0], *self.tensor_out_list]
        else:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]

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
            if self.from_l1:
                scalar_block = L1Block([14, 15])
                scalar_block.length = 16
                scalar_block.layout = 16
                self.reg_table[self.tensor_in_list[1]] = scalar_block

    def ck_len_sync(self):
        return False

    def _lowering(self, inst: Instruction, param: Parameter) -> list:
        self.cfg.set_reg_table(self.reg_table)
        if self.tensor_in_list[0].is_dynamic_shape():
            self.cfg.set_run_mode(mdf_en=1)
        else:
            self.cfg.set_run_mode()
        self.cfg.load(0, self.tensor_in_list[0])
        if self.from_l1:
            self.cfg.load(1, self.tensor_in_list[1])
        self.cfg.set_parameter(param)
        self.cfg.compute(inst, True)
        self.cfg.store(self.tensor_out_list[0])
        if self.cfg.dynamic_inst_idx:
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, self.cfg.dynamic_inst_value]

        self.modify_info = self.cfg.modify_map
        # self.core_id = [0, 1, 2, 3]

        return [self.cfg.cfg]
