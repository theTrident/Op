from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import (
    L1Block, VgtInst, ConditionSelectInst, ReduceSumInst, ParSel, OpMode, Parameter
)
from AGOPS.utility import SHTensor


class InverseTransformSampleKernel(VecKernel):
    """逆变换采样kernel：条件前缀和。

    计算 p_i > low 的条件前缀和，用于通过CDF阈值交叉定位采样token。

    硬件流水线 (Length模式, ping-pong):
      INST 0: comp_mode=vgt, op0=probs, scalar=low → bool掩码
      INST 1: condition_mode=select, opsel=掩码, op0=probs, condition_y=0.0 → 过滤后概率
      INST 2: add_mode=reduce_sum (累加) → 每tilling的运行前缀和

    每tilling产生一个局部和。RISC-V（在Task中）检查累积前缀和是否超过
    u * S_total 来确定目标token所在的tilling。

    输入:
      tensor_in_list[0]: probs (vocab_size_per_token,) L2中
      tensor_in_list[1]: (可选) low标量tensor L2中，from_l1=True时使用
      attrs['low']: 当前下界 (fp32) — 仅from_l1为False时使用
      attrs['from_l1']: 若存在，运行时通过DMA→L1从L2读取low

    输出:
      tensor_out_list[0]: 每tilling的前缀和 (reduce结果) L2中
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
        # Bank 0-3: 输入概率缓冲
        b_in = L1Block([i for i in range(4)])
        # Bank 4-7: 比较结果（掩码）
        b_mask = L1Block([i + 4 for i in range(4)])
        # Bank 8-11: 条件选择输出（过滤后概率）
        b_filtered = L1Block([i + 8 for i in range(4)])
        # Bank 12-13: reduce-sum结果（每tilling前缀和）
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

        # Bank 14-15: 标量low参数（from_l1模式）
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

        # INST 0: comp vgt → bool掩码 (p_i > low)
        if self.from_l1:
            self.cfg.load(1, self.tensor_in_list[1])
            scalar_addr = self.reg_table[self.tensor_in_list[1]].addr
            comp_param = self.build_param(0.0, ParSel.comp_par, from_l1=True, l1_addr=scalar_addr, l1_sel=0)
        else:
            low_val = self.attrs.get('low', 0.0)
            comp_param = self.build_param(low_val, ParSel.comp_par)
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
        vocab_total = self.tensor_in_list[0].num
        reduce_len_param = Parameter()
        reduce_len_param.par_sel = ParSel.reduce_length
        reduce_len_param.value = (1 << 16) + (vocab_total + 31) // 32
        reduce_len_param.not_nop = 1
        self.cfg.set_parameter(reduce_len_param)

        # INST 3: reduce-sum累加模式 → 运行前缀和
        # reduce_combine=1 启用跨tilling累加
        reduce_inst = ReduceSumInst(b_filtered, b_out)
        reduce_inst.build(reduce_combine=1)
        self.cfg.compute(reduce_inst, True)

        # 在最后tilling存储，获取本tile分片的总前缀和
        self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=True)

        return [self.cfg.cfg]
