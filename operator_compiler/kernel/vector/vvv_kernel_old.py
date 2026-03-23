from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, Instruction, VVVTilling
from AGOPS.utility import Vector_L1 as L1
from AGOPS.utility import TernaryOp, VectorAttrs, SHTensor, BracketExpr, L2
import numpy as np
from AGOPS.utility.data.common import find_largest_divisor
from AGOPS.operator_compiler.kernel.vector.helper import MulInst,AddInst


class VVVKernelOld(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 8
        self.modify_kv = []
        self.mn_mode = 0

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
            self.tensor_out_list[0] = tensors[-1]
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list

            # self.core_id = [i for i in range(4)]
        else:
            self.core_id = [i for i in range(4)]

    def alloc(self):
        l = self.tensor_in_list[0]
        r = self.tensor_in_list[1]
        o = self.tensor_out_list[0]

        block_num = len(self.tensor_in_list) + len(self.tensor_out_list)
        bank_num_per_block = self.pp_stride // block_num
        lop_block = L1Block([i for i in range(bank_num_per_block)], l.shape, self.tensor_in_list[0].ele_bytes)
        rop_block = L1Block([i + bank_num_per_block for i in range(bank_num_per_block)], r.shape, self.tensor_in_list[1].ele_bytes)
        res_block = L1Block([i + bank_num_per_block * 2 for i in range(bank_num_per_block)], o.shape, self.tensor_out_list[0].ele_bytes)
        if 'softmax_pipe' in self.attrs:
            lop_block = L1Block([i for i in range(4)])
            res_block = L1Block([i + 4 for i in range(4)])

        self.reg_table[self.tensor_in_list[0]] = lop_block
        self.reg_table[self.tensor_in_list[1]] = rop_block
        self.reg_table[self.tensor_out_list[0]] = res_block

        if self.tensor_in_list[0].is_dynamic_shape():
            if 'broadcast' in self.attrs:
                self.mn_mode = 1
                self.pp_stride = 0
                input_1 = self.tensor_in_list[0]
                input_2 = self.tensor_in_list[1]
                output = self.tensor_out_list[0]
                max_m = max(2 * 256 // input_1.shape[-1] // 32, 1) * 32
                self.reg_table[input_1].layout = (TernaryOp(input_1.shape[-2], max_m, '<'), BracketExpr(input_1.shape[-1]) // 16)
                self.reg_table[input_1].length = input_1.shape[-2]
                if self.attrs['broadcast'] == 'n':
                    self.reg_table[input_2].layout = (1, (input_1.shape[-1]) // 16)
                    self.reg_table[input_2].length = 1
                elif self.attrs['broadcast'] == 'm_packed':
                    t = VVVTilling([lop_block, rop_block], res_block, self.attrs)
                    t.tilling()
                    self.reg_table[input_1] = t.l
                    self.reg_table[input_2] = t.r
                    if t.l.strides:
                        input_1.strides = t.l.strides
                        input_2.strides = t.r.strides
                        output.strides = t.o.strides
                    # self.reg_table[input_2].layout = (1, BracketExpr(BracketExpr(TernaryOp(input_1.shape[-2], max_m, '<')) + 15) // 16)
                    # self.reg_table[input_2].length = 1
                else:
                    raise NotImplementedError

                self.reg_table[output].layout = self.reg_table[input_1].layout
                self.reg_table[output].length = self.reg_table[input_1].length
            else:
                for t in [*self.tensor_in_list, *self.tensor_out_list]:
                    self.reg_table[t].length = t.get_tensor_num()
                    self.reg_table[t].layout = TernaryOp(t.num, 2 * 256, '<')

        else:
            if 'broadcast' in self.attrs:
                self.mn_mode = 1
                self.pp_stride = 0
                input_1 = self.tensor_in_list[0]
                input_2 = self.tensor_in_list[1]
                output = self.tensor_out_list[0]
                max_m = max(2 * 256 // input_1.shape[-1] // 32, 1) * 32
                self.reg_table[input_1].layout = (min(input_1.shape[-2], max_m), input_1.shape[-1] // 16)
                self.reg_table[input_1].length = input_1.shape[-2]             
                if self.attrs['broadcast'] == 'n':
                    if 2 * 256 // input_1.shape[-1] < 32:
                        self.reg_table[input_1].layout = (min(2 * 256 // input_1.shape[-1], input_1.shape[-2]), input_1.shape[-1] // 16)
                        self.reg_table[input_1].length = input_1.shape[-2]
                    self.reg_table[input_2].layout = (1, max(input_1.shape[-1] // 16, 1))
                    self.reg_table[input_2].length = 1
                elif self.attrs['broadcast'] == 'm_packed':
                    t = VVVTilling([lop_block, rop_block], res_block, self.attrs)
                    t.tilling()
                    rop_block.length = int(np.ceil(lop_block.length / lop_block.layout[0]))
                    self.reg_table[input_1] = t.l
                    self.reg_table[input_2] = t.r
                    if t.l.strides:
                        input_1.strides = t.l.strides
                        input_2.strides = t.r.strides
                        output.strides = t.o.strides


#                    if 2 * 256 // input_1.shape[-1] < 16: # need tile n.
#                        ...
#                    else:
#                        self.reg_table[input_2].layout = (1, ((min(input_1.shape[-2], max_m)) + 15) // 16)
#                        self.reg_table[input_2].length = 1
                else:
                    raise NotImplementedError

                self.reg_table[output].layout = self.reg_table[input_1].layout
                self.reg_table[output].length = self.reg_table[input_1].length
            else:
                for t in [*self.tensor_in_list, *self.tensor_out_list]:
                    self.reg_table[t].length = t.num
                    self.reg_table[t].layout = min(self.reg_table[t].bank_num * L1.L1_BANK_SZ // 4, t.num)

    def ck_len_sync(self):
        return 1 if 'broadcast' not in self.attrs else 0

    def _lowering(self, inst: Instruction) -> list:
        self.cfg.set_reg_table(self.reg_table)
        _mdf_en = 1 if self.tensor_in_list[0].is_dynamic_shape() else 0
        self.cfg.set_run_mode(mn=self.mn_mode, mdf_en=_mdf_en, pp=self.pp_stride)
        self.cfg.load(0, self.tensor_in_list[0])
        if 'softmax_pipe' not in self.attrs:
            self.cfg.load(1, self.tensor_in_list[1])
        self.cfg.compute(inst, True)
        self.cfg.store(self.tensor_out_list[0])
        # if self.cfg.dynamic_inst_idx:
        #     self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, self.cfg.dynamic_inst_value]

        self.modify_info = self.cfg.modify_map
        if 'reuse' in self.attrs:
            self.modify_info['reuse'] = 1
            if self.cfg.dynamic_inst_idx:
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, self.cfg.dynamic_inst_value]
        else:
            if self.cfg.dynamic_inst_idx:
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, self.cfg.dynamic_inst_value]

        return [self.cfg.cfg]

    def gen_strides_mn(self, ele_bytes, m_times, n_times, n, m_, n_):
        return [[n_ * ele_bytes // L2.VECTOR_UNITS, m_, n_times, m_times],
                [1, n * ele_bytes // L2.VECTOR_UNITS, n_ * ele_bytes // L2.VECTOR_UNITS, m_ * n * ele_bytes // L2.VECTOR_UNITS]]

    def gen_strides_v(self, ele_bytes, m_times, n_times, p_len):
        return [[p_len * ele_bytes // L2.VECTOR_UNITS, n_times, m_times, 1], [1, 0, p_len * ele_bytes // L2.VECTOR_UNITS, 0]]


    def alloc_new(self, tensor_list):
        input_shape = self.tensor_in_list[0].shape
        op0_block = L1Block([i for i in range(5)])
        op1_block = L1Block([(i + 5) for i in range(5)])
        output_block = L1Block([(i + 10) for i in range(5)])

        m = input_shape[-2]
        n = input_shape[-1]
        '''op1_kind 0:(m, n) 1:(m, 1) 2 : (1,n)'''
        op1_kind = 0
        if 'broadcast' in self.attrs:
            if self.attrs['broadcast'] == 'm_packed':
                op1_kind = 1
            elif self.attrs['broadcast'] == 'n':
                op1_kind = 2

        if self.tensor_in_list[0].is_dynamic_shape() or np.ceil(m / 16) * 16 * n > 5 * 256:
            m_ = 16
            n_ = min(5 * 256 // m_, n)
            if isinstance(n, int):
                n_ = find_largest_divisor(n, n_)
            else:
                n_ = 16
            op0_block.layout = (m_, n_ // 16)
            m_times = (m + m_ - 1) // m_
            n_times = n // n_
            op0_block.length = m_times * n_times * m_

            _in0_width = self.tensor_in_list[0].ele_bytes
            _in1_width = self.tensor_in_list[1].ele_bytes
            _out_width = self.tensor_out_list[0].ele_bytes
            strides_op0 = self.gen_strides_mn(_in0_width, m_times, n_times, n, m_, n_)
            strides_out = self.gen_strides_mn(_out_width, m_times, n_times, n, m_, n_)
            if op1_kind == 0:
                op1_block.layout = op0_block.layout
                strides_op1 = self.gen_strides_mn(_in1_width, m_times, n_times, n, m_, n_)
                op1_block.length = op0_block.length
            elif op1_kind == 1:
                op1_block.layout = (1, 1)
                strides_op1 = self.gen_strides_v(_in1_width, m_times, n_times, m_)
                op1_block.length = m_times * n_times
            elif op1_kind == 2:
                op1_block.layout = (1, n_ // 16)
                strides_op1 = self.gen_strides_v(_in1_width, n_times, m_times, n_)
                op1_block.length = n_times * m_times

            tensor_list[0] = self.tensor_in_list[0].clone(strides=strides_op0)
            tensor_list[1] = self.tensor_in_list[1].clone(strides=strides_op1)
            tensor_list[2] = self.tensor_out_list[0].clone(strides=strides_out)

        else:
            op0_block.layout = (16, n // 16)
            op0_block.length = int(np.ceil(m / 16) * 16)
            if op1_kind == 0:
                op1_block.layout = op0_block.layout
            elif op1_kind == 1:
                op1_block.layout = (1, 1)
            elif op1_kind == 2:
                op1_block.layout = (1, n // 16)
            op1_block.length = op0_block.length
        output_block.layout = op0_block.layout
        output_block.length = op0_block.length

        self.reg_table[tensor_list[0]] = op0_block
        self.reg_table[tensor_list[1]] = op1_block
        self.reg_table[tensor_list[2]] = output_block

    def lower(self) -> list:
        tensor_list = self.get_all_tensor(1)
        self.alloc_new(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=1 if tensor_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])
        opInst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        if 'vvv_op' in self.attrs:
            if self.attrs['vvv_op'] == 'Add':
                opInst = AddInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
            else:
                opInst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        # mul_inst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
        
        if 'broadcast' in self.attrs:
            if self.attrs['broadcast'] == 'm_packed':
                opInst.m1_closed = True
            elif self.attrs['broadcast'] == 'n':
                opInst.n = True

        opInst.build()
        self.cfg.compute(opInst, True)
        self.cfg.store(tensor_list[2])

        if tensor_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        return [self.cfg.cfg]
