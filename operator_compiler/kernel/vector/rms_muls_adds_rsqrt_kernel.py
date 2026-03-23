import struct
from typing import List
from AGOPS.utility import SHTensor, TernaryOp, VectorAttrs
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, Parameter, ParSel, MulsInst, AddsInst, RsqrtInst


class RMSMulsAddsRsqrtKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.is_muls = True

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if 'is_muls' in attrs:
            self.is_muls = False

        if self.tensor_in_list[0].core_map:
            core_map = self.tensor_in_list[0].core_map
            tile_axis = self.tensor_in_list[0].core_map.axis
            tile_shape = list(self.tensor_in_list[0].shape)
            tile_shape[core_map.axis] = tile_shape[tile_axis] // core_map.tile_num
            # tile_shape = tile_shape[1:]
            self.tensor_in_list[0] = tensor_in_list[0].clone(name='rms_input', shape=tile_shape)
            self.tensor_out_list[0] = tensor_out_list[0].clone(name='rms_output', shape=tile_shape)
            self.set_core_id()

    def alloc(self, tensors: List[SHTensor]):
        input = tensors[0]
        lop_block = L1Block([i for i in range(8)])
        res_block = L1Block([i + 8 for i in range(8)])
        # TODO
        max_len = 8 * 256
        if self.tensor_in_list[0].is_dynamic_shape():
            lop_block.layout = TernaryOp(input.num, max_len, '<')
            res_block.layout = TernaryOp(tensors[1].num, max_len, '<')

            lop_block.length = input.num
            res_block.length = input.num
        else:
            lop_block.layout = min(input.num, max_len)
            res_block.layout = min(tensors[1].num, max_len)

            lop_block.length = input.num
            res_block.length = input.num

        self.reg_table[tensors[0]] = lop_block
        self.reg_table[tensors[1]] = res_block

    def lowering(self) -> list:
        self.cfg.set_reg_table(self.reg_table)
        _mdf_en = 1 if self.tensor_in_list[0].is_dynamic_shape() else 0
        self.cfg.set_run_mode(mdf_en=_mdf_en)
        tensors = [self.tensor_in_list[0], self.tensor_out_list[0]]
        self.alloc(tensors)
        self.cfg.load(0, tensors[0])
        if self.is_muls:
            _param = Parameter()
            _param.value = struct.unpack('I', struct.pack('f', self.tensor_in_list[1].scalar))[0]
            _param.par_sel = ParSel.mul_par
            self.cfg.set_parameter(_param)
        _param = Parameter()
        _param.value = struct.unpack('I', struct.pack('f', self.tensor_in_list[2].scalar))[0]
        _param.par_sel = ParSel.add_par
        self.cfg.set_parameter(_param)
        if self.is_muls:
            muls_inst = MulsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
            adds_inst = AddsInst(self.reg_table[self.tensor_out_list[0]], self.reg_table[self.tensor_in_list[0]])
        else:
            adds_inst = AddsInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        # muls_inst.build()
        # adds_inst.build()
        muls_adds_inst = muls_inst + adds_inst if self.is_muls else adds_inst
        # muls_adds_inst = muls_inst + adds_inst
        rsqrt_inst = RsqrtInst(self.reg_table[self.tensor_in_list[0]], self.reg_table[self.tensor_out_list[0]])
        # rsqrt_inst.build()
        muls_adds_rsqrt = muls_adds_inst + rsqrt_inst
        muls_adds_rsqrt.build()
        # self.cfg.compute(muls_inst)

        self.cfg.compute(muls_adds_rsqrt, True)
        # self.cfg.compute(rsqrt_inst, True)

        self.cfg.store(tensors[-1])
        self.modify_info = self.cfg.modify_map
        if self.cfg.dynamic_inst_idx:
            op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
            self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
