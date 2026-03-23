from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import (
    L1Block, VgtInst, ConditionSelectInst, ReduceSumInst, ParSel, OpMode, Parameter
)
from AGOPS.utility import SHTensor


class FilteredReduceSumKernel(VecKernel):
    """条件求和kernel: sum(p_i | p_i > threshold)。

    使用VE Length模式 + ping-pong加载:
      CFG指令流水线:
        INST 0: comp_mode=vgt, op0=probs, scalar=threshold → bool掩码
        INST 1: condition_mode=select, opsel=掩码, op0=probs, condition_y=0.0 → 过滤后概率
        INST 2: add_mode=reduce_sum → partial_sum
      store_at_last_tilling: 在最后一个tilling输出reduce结果。

    输入:
      tensor_in_list[0]: probs (vocab_size_per_token,) L2中
      tensor_in_list[1]: (可选) 阈值标量tensor L2中，from_l1=True时使用
      attrs['threshold']: 标量阈值 (fp32) — 仅from_l1为False时使用
      attrs['from_l1']: 若存在，运行时通过DMA→L1从L2读取阈值

    输出:
      tensor_out_list[0]: partial_sum (1,) L2中
    """

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 4
        self.from_l1 = False

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.from_l1 = 'from_l1' in self.attrs
        self.set_core_id()

    def ck_len_sync(self):
        return False

    def alloc(self):
        # Ping-pong L1分配
        # Bank 0-3: 输入概率缓冲
        b_in = L1Block([i for i in range(4)])
        # Bank 4-7: 比较结果（掩码）
        b_mask = L1Block([i + 4 for i in range(4)])
        # Bank 8-11: 条件选择输出（过滤后概率）
        b_filtered = L1Block([i + 8 for i in range(4)])
        # Bank 12-13: reduce-sum结果
        b_out = L1Block([12, 13])

        b_in.layout = min(4 * 256, self.tensor_in_list[0].num)
        b_in.length = self.tensor_in_list[0].num

        b_mask.layout = b_in.layout
        b_mask.length = b_in.length

        b_filtered.layout = b_in.layout
        b_filtered.length = b_in.length

        b_out.layout = 16
        b_out.length = 16

        self.reg_table[self.tensor_in_list[0]] = b_in
        self.reg_table[self.tensor_out_list[0]] = b_out
        self._b_mask = b_mask
        self._b_filtered = b_filtered

        # Bank 14-15: 标量阈值参数（from_l1模式）
        if self.from_l1:
            b_scalar = L1Block([14, 15])
            b_scalar.length = 16
            b_scalar.layout = 16
            self.reg_table[self.tensor_in_list[1]] = b_scalar

    def lowering(self) -> list:
        self.alloc()
        b_in = self.reg_table[self.tensor_in_list[0]]
        b_out = self.reg_table[self.tensor_out_list[0]]
        b_mask = self._b_mask
        b_filtered = self._b_filtered

        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(pp=self.pp_stride)
        self.cfg.load(0, self.tensor_in_list[0])

        # INST 0: comp vgt → bool掩码
        if self.from_l1:
            self.cfg.load(1, self.tensor_in_list[1])
            scalar_addr = self.reg_table[self.tensor_in_list[1]].addr
            comp_param = self.build_param(0.0, ParSel.comp_par, from_l1=True, l1_addr=scalar_addr, l1_sel=0)
        else:
            threshold_val = self.attrs.get('threshold', 0.0)
            comp_param = self.build_param(threshold_val, ParSel.comp_par)
        self.cfg.set_parameter(comp_param)
        vgt_inst = VgtInst(b_in, b_mask)
        vgt_inst.build()
        vgt_inst.op0_rely_load = 0
        self.cfg.compute(vgt_inst, False)

        # INST 1: 条件选择 → where(掩码, probs, 0.0)
        cond_y_param = self.build_param(0.0, ParSel.condition_y)
        self.cfg.set_parameter(cond_y_param)
        cond_inst = ConditionSelectInst(b_mask, b_in, b_filtered)
        cond_inst.build()
        self.cfg.compute(cond_inst, False)

        # INST 2: 设置length模式的reduce_length
        # 高16位: 输出行数(1个标量), 低16位: 32元素组数
        vocab_total = self.tensor_in_list[0].num
        reduce_len_param = Parameter()
        reduce_len_param.par_sel = ParSel.reduce_length
        reduce_len_param.value = (1 << 16) + (vocab_total + 31) // 32
        reduce_len_param.not_nop = 1
        self.cfg.set_parameter(reduce_len_param)

        # INST 3: reduce-sum → partial_sum（条件求和结果）
        reduce_inst = ReduceSumInst(b_filtered, b_out)
        reduce_inst.build()
        self.cfg.compute(reduce_inst, True)

        self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=True)

        return [self.cfg.cfg]
