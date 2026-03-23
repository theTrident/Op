from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import MulInst, SubInst, AddInst
from AGOPS.utility import VectorAttrs, SHTensor, L2, TernaryOp, Vector_L1 as L1
from AGOPS.utility.data.common import find_largest_divisor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block
import numpy as np


class VVVKernel(VecKernel):

    def __init__(self, name: str):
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
            self.tensor_out_list[0] = tensors[-1]
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list

            # self.core_id = [i for i in range(4)]
        else:
            self.core_id = [i for i in range(4)]

    def ck_len_sync(self):
        return 1 if 'broadcast' not in self.attrs else 0

    def gen_strides_mn(self, ele_bytes, m_times, n_times, n, m_, n_):
        return [[n_ * ele_bytes // L2.VECTOR_UNITS, m_, n_times, m_times],
                [1, n * ele_bytes // L2.VECTOR_UNITS, n_ * ele_bytes // L2.VECTOR_UNITS, m_ * n * ele_bytes // L2.VECTOR_UNITS]]

    def gen_strides_v(self, ele_bytes, m_times, n_times, p_len):
        return [[p_len * ele_bytes // L2.VECTOR_UNITS, n_times, m_times, 1], [1, 0, p_len * ele_bytes // L2.VECTOR_UNITS, 0]]

    def gen_strides_v_len3_mpacked(self, ele_bytes, m_times, n_times, p_len, repeat_outer=False):
        packed_len = max(p_len * ele_bytes // L2.VECTOR_UNITS, 1)
        outer_stride = 0 if repeat_outer else packed_len
        # len0: one packed M1 tile payload in 32B units
        # len2: op0 M-tiling loop count (repeat same rhs tile when op1.k == 1)
        return [[packed_len, n_times, m_times, 1], [1, 0, outer_stride, 0]]

    def _is_valid_task_remap_strides(self, strides) -> bool:
        if strides is None:
            return False
        if not isinstance(strides, (list, tuple)) or len(strides) != 2:
            return False
        for row in strides:
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                return False
        return True

    def _clone_with_selected_strides(self, tensor: SHTensor, fallback_strides, allow_task_stride: bool = True):
        if allow_task_stride and self._is_valid_task_remap_strides(tensor.strides):
            return tensor.clone(strides=tensor.strides)
        return tensor.clone(strides=fallback_strides)

    def _len3_large_branch_fp32_cap(self, op0_block: L1Block, out_block: L1Block) -> int:
        # Vector L1 stores fp32 operands internally after load/cast; capacity is evaluated in fp32 elements.
        return min(op0_block.bank_num, out_block.bank_num) * (L1.L1_BANK_SZ // 4)

    def _plan_len3_large_branch_tile(self, input_shape, op0_block: L1Block, out_block: L1Block):
        """Plan (m_, n_) for len==3 large-shape branch under L1 bank limits.

        Returns:
            (m_, n_) if a plan can be formed, otherwise None and caller should use legacy fallback.
        """
        if len(input_shape) != 3:
            return None
        k, m_inner, n = input_shape[-3], input_shape[-2], input_shape[-1]
        if not all(isinstance(v, int) for v in [k, m_inner, n]):
            return None
        if n <= 0 or n % 16 != 0:
            return None

        cap_fp32 = self._len3_large_branch_fp32_cap(op0_block, out_block)
        max_n = min(n, cap_fp32)
        max_n = (max_n // 16) * 16
        if max_n < 16:
            return None
        n_ = find_largest_divisor(n, max_n)

        max_m_by_cap = cap_fp32 // n_
        max_m_aligned = (max_m_by_cap // 16) * 16
        if max_m_aligned < 16:
            return None

        m_total = k * m_inner
        if not isinstance(m_total, int) or m_total <= 0:
            return None
        if m_total >= 16:
            max_m_aligned = min(max_m_aligned, (m_total // 16) * 16)
        if max_m_aligned < 16:
            return None

        # Preserve task-provided whole-tensor remap prefers keeping the middle-dimension boundary
        # so one vector tile maps to one [1, m_inner, n] slice when capacity permits.
        has_task_stride = any(
            self._is_valid_task_remap_strides(t.strides)
            for t in [self.tensor_in_list[0], self.tensor_in_list[1], self.tensor_out_list[0]]
        )
        if has_task_stride and m_inner % 16 == 0:
            preferred_cap = min(max_m_aligned, m_inner)
            if preferred_cap >= 16:
                m_pref = find_largest_divisor(m_inner, preferred_cap)
                if m_pref >= 16:
                    return m_pref, n_

        # Keep legacy behavior when no task remap needs to be preserved.
        return 16, n_

    def _can_preserve_len3_task_strides(self, input_shape, m_tile, n_tile) -> bool:
        if len(input_shape) != 3:
            return False
        m_inner = input_shape[-2]
        n = input_shape[-1]
        if not (isinstance(m_inner, int) and isinstance(n, int)):
            return False
        if n_tile != n:
            return False
        if m_tile > m_inner:
            return False
        if m_inner % m_tile != 0:
            return False
        return True

    def alloc(self, tensor_list):
        input_shape = self.tensor_in_list[0].shape
        op0_block = L1Block([i for i in range(5)])
        op1_block = L1Block([i + 5 for i in range(5)])
        output_block = L1Block([i + 10 for i in range(5)])
        if len(input_shape) == 2:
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
                    op1_block.length = m_times * n_times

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
        elif len(input_shape) == 5:
            op1_kind = 0
            length = input_shape[0]
            if self.tensor_in_list[0].is_dynamic_shape() or np.ceil(length / 16) * 16 > 5 * 256:
                m_ = 16
                n_ = 5 * 256 // m_
                if isinstance(length, int):
                    n_ = find_largest_divisor(length // 16, n_)
                else:
                    n_ = 16
                op0_block.layout = (m_, n_ // 16)
                m_times = 1
                n_times = length // 16 // n_
                length_times = ((length // n_) + m_ - 1) // m_
                op0_block.length = length_times * m_

                _in0_width = self.tensor_in_list[0].ele_bytes
                _in1_width = self.tensor_in_list[1].ele_bytes
                _out_width = self.tensor_out_list[0].ele_bytes
                strides_op0 = self.gen_strides_mn(_in0_width, m_times, n_times, length // 16, m_, n_)
                strides_out = self.gen_strides_mn(_out_width, m_times, n_times, length // 16, m_, n_)
                if op1_kind == 0:
                    op1_block.layout = op0_block.layout
                    strides_op1 = self.gen_strides_mn(_in1_width, m_times, n_times, length // 16, m_, n_)
                    op1_block.length = op0_block.length

                tensor_list[0] = self.tensor_in_list[0].clone(strides=strides_op0)
                tensor_list[1] = self.tensor_in_list[1].clone(strides=strides_op1)
                tensor_list[2] = self.tensor_out_list[0].clone(strides=strides_out)

            else:
                if length < 256:
                    op0_block.layout = (4, length // (4*16))
                    op0_block.length = int(np.ceil(length / (4*16)) * 4*16)
                else:
                    op0_block.layout = (16, length // (16*16))
                    op0_block.length = int(np.ceil(length / (16*16)) * 16*16)
                if op1_kind == 0:
                    op1_block.layout = op0_block.layout
                op1_block.length = op0_block.length
            output_block.layout = op0_block.layout
            output_block.length = op0_block.length

            self.reg_table[tensor_list[0]] = op0_block
            self.reg_table[tensor_list[1]] = op1_block
            self.reg_table[tensor_list[2]] = output_block
        elif len(input_shape) == 1:
            bank_num = 5
            self.reg_table[tensor_list[0]] = op0_block
            self.reg_table[tensor_list[1]] = op1_block
            self.reg_table[tensor_list[2]] = output_block

            if self.tensor_in_list[0].is_dynamic_shape():
                for t in tensor_list:
                    if t.scalar is None:
                        self.reg_table[t].length = t.get_tensor_num()
                        self.reg_table[t].layout = TernaryOp(t.get_tensor_num(), bank_num * 256, "<")
            else:
                for t in tensor_list:
                    self.reg_table[t].length = t.num
                    self.reg_table[t].layout = min(bank_num * 256, t.num)
            
        elif len(input_shape) == 3:
            k = input_shape[-3]
            m = input_shape[-2] * k
            n = input_shape[-1]
            '''op1_kind 0:(m, n) 1:(m, 1) 2 : (1,n)'''
            op1_kind = 0
            if 'broadcast' in self.attrs:
                if self.attrs['broadcast'] == 'm_packed':
                    op1_kind = 1
                elif self.attrs['broadcast'] == 'n':
                    op1_kind = 2

            len3_cap_fp32 = self._len3_large_branch_fp32_cap(op0_block, output_block)
            if self.tensor_in_list[0].is_dynamic_shape() or np.ceil(m / 16) * 16 * n > len3_cap_fp32:
                planned_tile = self._plan_len3_large_branch_tile(input_shape, op0_block, output_block)
                if planned_tile is not None:
                    m_, n_ = planned_tile
                else:
                    m_ = 16
                    n_ = min(len3_cap_fp32 // m_, n)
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
                    packed_n = max(m_ * _in1_width // L2.VECTOR_UNITS, 1)
                    op1_block.layout = (1, packed_n)
                    repeat_outer = False
                    if len(self.tensor_in_list[1].shape) == 3:
                        op1_outer = self.tensor_in_list[1].shape[-3]
                        op1_m_inner = self.tensor_in_list[1].shape[-2]
                        if (
                            isinstance(op1_outer, int)
                            and isinstance(op1_m_inner, int)
                            and op1_outer == 1
                            and m_ == op1_m_inner
                        ):
                            # Safe len==3 reuse path: one [1, m_inner, 1] rhs tile is reused across outer-k slices.
                            repeat_outer = True
                    strides_op1 = self.gen_strides_v_len3_mpacked(_in1_width, m_times, n_times, m_, repeat_outer=repeat_outer)
                    op1_block.length = m_times * n_times
                elif op1_kind == 2:
                    op1_block.layout = (1, n_ // 16)
                    strides_op1 = self.gen_strides_v(_in1_width, n_times, m_times, n_)
                    op1_block.length = m_times * n_times

                preserve_len3_task_stride = self._can_preserve_len3_task_strides(input_shape, m_, n_)
                tensor_list[0] = self._clone_with_selected_strides(self.tensor_in_list[0], strides_op0, preserve_len3_task_stride)
                tensor_list[1] = self._clone_with_selected_strides(self.tensor_in_list[1], strides_op1, preserve_len3_task_stride)
                tensor_list[2] = self._clone_with_selected_strides(self.tensor_out_list[0], strides_out, preserve_len3_task_stride)

            else:
                op0_block.layout = (16, n // 16)
                op0_block.length = int(np.ceil(m / 16) * 16)
                if op1_kind == 0:
                    op1_block.layout = op0_block.layout
                elif op1_kind == 1:
                    op1_block.layout = (1, 1)
                elif op1_kind == 2:
                    op1_block.layout = (1, n // 16)
                # op1_block.length = op0_block.length
                op1_block.length = 1
            output_block.layout = op0_block.layout
            output_block.length = op0_block.length

            self.reg_table[tensor_list[0]] = op0_block
            self.reg_table[tensor_list[1]] = op1_block
            self.reg_table[tensor_list[2]] = output_block


    def lowering(self) -> list:
        tensor_list = self.get_all_tensor()
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        is_dynamic = 1 if tensor_list[0].is_dynamic_shape() else 0
        mn_mode = 1 if len(tensor_list[0].shape)>1 else 0
        self.cfg.set_run_mode(mn=mn_mode, mdf_en=is_dynamic)
        self.cfg.load(0, tensor_list[0])
        self.cfg.load(1, tensor_list[1])
        if 'vvv_op' in self.attrs:
            if self.attrs['vvv_op'] == 'Sub':
                opInst = SubInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
            elif self.attrs['vvv_op'] == 'Add':
                opInst = AddInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
            elif self.attrs['vvv_op'] == 'Mul':
                opInst = MulInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])

        if 'broadcast' in self.attrs:
            if self.attrs['broadcast'] == 'm_packed':
                opInst.m1_closed = True
            elif self.attrs['broadcast'] == 'n':
                opInst.n = True

        opInst.build()
        self.cfg.compute(opInst, True)
        self.cfg.store(tensor_list[2])

        if len(self.cfg.modify_map)>0:
            self.modify_info = self.cfg.modify_map

        if self.tensor_in_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[self.tensor_in_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        return [self.cfg.cfg]
