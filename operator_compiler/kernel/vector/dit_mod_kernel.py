from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, AddInst
from AGOPS.utility import SHTensor, VectorAttrs
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ParSel, AddsInst, MulInst, AddInst
from AGOPS.utility.task.expression import TernaryOp, BracketExpr


class DitModLoadKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_shape)
            self.tensor_in_list[0] = tensors[0]
            self.tensor_in_list[1] = tensors[1]
            self.set_core_id()
        else:
            assert False

    def ck_len_sync(self):
        return False

    def alloc(self):
        b_in1 = L1Block([14])
        b_in2 = L1Block([15])

        b_in1.layout = (1, 1)
        b_in1.length = 1
        b_in2.layout = b_in1.layout
        b_in2.length = b_in1.length

        self.reg_table[self.tensor_in_list[0]] = b_in1
        self.reg_table[self.tensor_in_list[1]] = b_in2

    def lowering(self) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=0)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])

        param = self.build_param(1.0, ParSel.add_par)
        self.cfg.set_parameter(param)
        return [self.cfg.cfg]


class DitModKernel(VecKernel):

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
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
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
        m, n = tensors[0].shape[-2:]

        b_in1 = L1Block([i for i in range(4)])
        b_in2 = L1Block([i + 4 for i in range(4)])
        b_out = L1Block([i + 8 for i in range(4)])
        b_in3 = L1Block([14])
        b_in4 = L1Block([15])

        # Dynamic shape support: Use TernaryOp instead of min() for Var/Expr
        if tensors[0].is_dynamic_shape():
            max_m = 4 * 256 // n  # Static upper limit (64 when n=16)
            b_in1.layout = (TernaryOp(BracketExpr(m), max_m, '<'), n // 16)
            b_in1.length = BracketExpr(m)
        else:
            b_in1.layout = (min(4 * 256 // n, m), n // 16)
            b_in1.length = m

        b_in2.layout = b_in1.layout
        b_in2.length = b_in1.length
        b_in3.layout = (1, 1)
        b_in3.length = 1
        b_in4.layout = b_in3.layout
        b_in4.length = b_in3.length
        b_out.layout = b_in1.layout
        b_out.length = b_in1.length

        self.reg_table[tensors[0]] = b_in1
        self.reg_table[tensors[1]] = b_in3
        self.reg_table[tensors[2]] = b_in4
        self.reg_table[tensors[3]] = b_in2
        self.reg_table[tensors[4]] = b_out

    def lowering(self) -> list:
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        self.cfg.set_reg_table(self.reg_table)

        # Enable mdf_en for dynamic shapes
        _mdf_en = 1 if tensors[0].is_dynamic_shape() else 0
        self.cfg.set_run_mode(mn=1, mdf_en=_mdf_en)

        in1 = self.tensor_in_list[0]
        in2 = self.tensor_in_list[1]
        in3 = self.tensor_in_list[2]

        self.cfg.load(0, in1)

        adds_inst = AddsInst(self.reg_table[tensors[1]], self.reg_table[tensors[4]])
        mul_inst = MulInst(self.reg_table[tensors[0]], self.reg_table[tensors[4]], self.reg_table[tensors[3]])
        mul_inst.n = True
        add_inst = AddInst(self.reg_table[tensors[3]], self.reg_table[tensors[2]], self.reg_table[tensors[4]])
        add_inst.n = True
        adds_inst.build()
        mul_inst.build()
        add_inst.build()

        self.cfg.compute(adds_inst)
        self.cfg.compute(mul_inst)
        self.cfg.compute(add_inst, True)
        self.cfg.store(tensors[4])

        # Set modify_info for dynamic shapes
        self.modify_info = self.cfg.modify_map
        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensors[4]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
