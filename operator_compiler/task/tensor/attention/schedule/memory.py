import numpy as np
from abc import abstractmethod
from dataclasses import dataclass
import enum
from AGOPS.utility import L2, Weight, map_of_bytes_width, SHType, Vector_L1, gen_round_times


class Tiling(enum.Enum):
    TINY = enum.auto()
    MEDIUM = enum.auto()
    LARGE = enum.auto()
    HUGE = enum.auto()


@dataclass
class MLAArgs:
    # mla
    num_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int


class L2MemoryAllocator():

    def __init__(self, round_times, default_addr=0) -> None:
        addr_list = [
            'Q_addr',
            'noc_Q_addr',
            'K_addr',
            'noc_K_addr',
            'ifeature_mm_1',
            'weight_mm_1',
            'ofeature_mm_1',
            'broadcast_addr',
            'noc_mm1_addr',
            'mulsadd_o',
            'reducemax_i',
            'reducemax_o',
            'p1_i',
            'p1_o',
            'mul_a',
            'mul_b',
            'mul_o',
            'accumulate_odd_a',
            'accumulate_odd_b',
            'accumulate_odd_o',
            'accumulate_even_a',
            'accumulate_even_b',
            'accumulate_even_o',
            'dlt_q_i',
            'dlt_q_o',
            'wt_k_i',
            'wt_k_o',
            'mask_addr',
            'softmax_src',
            'softmax_dst',
            'V_addr',
            'noc_V_addr',
            'ifeature_mm_2',
            'weight_mm_2',
            'ofeature_mm_2',
            'store_i_addr',
            'store_odd_addr',
            'store_even_addr',
        ]
        for addr in addr_list:
            setattr(self, addr, default_addr)
        self.round_times = round_times

    def group_addr(self, group_id):
        return int(L2.L2_GROUP_SIZE * group_id)

    def tiny_alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr((self.round_times + 1))
        self.noc_Q_addr = self.group_addr(1)
        self.noc_K_addr = self.group_addr((self.round_times + 2))
        self.dlt_q_i = self.noc_Q_addr
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(4)
        self.mask_addr = self.group_addr(5)
        '''fused softmax kernel'''
        self.softmax_src = self.ofeature_mm_1
        self.softmax_dst = self.group_addr(6)
        self.V_addr = self.group_addr(7)
        self.ifeature_mm_2 = self.softmax_dst
        self.weight_mm_2 = self.V_addr
        self.ofeature_mm_2 = self.group_addr(0)
        self.store_i_addr = self.ofeature_mm_2

    @abstractmethod
    def run(self, mode):
        ...


class StandRoundMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def large_alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr

        self.ofeature_mm_1 = self.group_addr(2)
        self.noc_ofeature_mm_1 = self.group_addr(4)

        self.noc_i = [self.group_addr(2)] + [self.group_addr(4), self.group_addr(0)] * ((self.round_times - 1) // 2)
        self.noc_o = [self.group_addr(4)] + [self.group_addr(0), self.group_addr(4)] * ((self.round_times - 1) // 2)

        self.add_a = [self.group_addr(2)] + [self.group_addr(6), self.group_addr(2)] * ((self.round_times - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(0), self.group_addr(4)] * ((self.round_times - 1) // 2)
        self.add_c = [self.group_addr(6)] + [self.group_addr(2), self.group_addr(6)] * ((self.round_times - 1) // 2)

        self.mask_addr = self.group_addr(0)

        self.softmax_src = (self.group_addr(2)) if self.round_times % 2 == 0 else (self.group_addr(6))
        self.softmax_dst = (self.group_addr(6)) if self.round_times % 2 == 0 else (self.group_addr(2))
        self.V_addr = self.group_addr(4)
        self.ifeature_mm_2 = self.softmax_dst
        self.weight_mm_2 = self.V_addr
        self.ofeature_mm_2 = self.group_addr(0)
        self.store_i_addr = self.ofeature_mm_2

    def huge_alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(6)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr

        self.ofeature_mm_1 = self.group_addr(2)
        self.noc_ofeature_mm_1 = self.group_addr(4)

        self.noc_i = [self.group_addr(2), self.group_addr(4), self.group_addr(0)]
        self.noc_o = [self.group_addr(4), self.group_addr(0), self.group_addr(4)]

        self.add_a = [self.group_addr(2), self.group_addr(6), self.group_addr(2)]
        self.add_b = [self.group_addr(4), self.group_addr(0), self.group_addr(4)]
        self.add_c = [self.group_addr(6), self.group_addr(2), self.group_addr(6)]

        self.mask_addr = self.group_addr(0)

        self.mulsadd_a = (self.add_c[1]) if self.round_times % 2 == 0 else (self.add_c[0])
        self.mulsadd_c = (self.add_c[0]) if self.round_times % 2 == 0 else (self.add_c[1])

        self.reducemax_i = self.mulsadd_c
        self.reducemax_o = 0

        self.p1_i = self.mulsadd_c
        self.p1_o = self.mulsadd_a

        self.mul_a = self.p1_o
        self.mul_b = self.p1_i
        self.mul_o = self.group_addr(0)

        self.V_addr = self.group_addr(4)
        self.ifeature_mm_2 = self.mul_o
        self.weight_mm_2 = self.V_addr
        self.ofeature_mm_2 = self.group_addr(2)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode, need_mask):
        if mode == Tiling.TINY:
            self.tiny_alloc()
        elif mode == Tiling.LARGE:
            self.large_alloc()
        elif mode == Tiling.HUGE:
            self.huge_alloc()


class CrossRoundMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def alloc(self, need_mask):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr((self.round_times + 1))
        self.noc_Q_addr = self.group_addr(5)
        self.noc_K_addr = self.group_addr((self.round_times + 2))
        self.dlt_q_i = self.noc_Q_addr
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(2)
        '''fused softmax kernel'''
        self.depad_i = self.ofeature_mm_1
        self.depad_o = self.group_addr(5)
        self.pad_i = self.depad_o
        self.pad_o = self.group_addr(2)
        self.softmax_src = self.pad_o
        self.softmax_dst = self.group_addr(5)
        self.V_addr = self.group_addr(0)
        self.ifeature_mm_2 = self.softmax_dst
        self.weight_mm_2 = self.V_addr
        self.ofeature_mm_2 = self.group_addr(1)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode, need_mask):
        self.alloc(need_mask)


class MHAMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self, need_mask):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.mask_addr = self.group_addr(5)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(2)
        self.V_addr = self.group_addr(7)
        self.softmax_dst = self.group_addr(0)
        self.ifeature_mm_2 = self.softmax_dst
        self.ofeature_mm_2 = self.group_addr(4)
        self.store_i_addr = self.ofeature_mm_2

    def large_alloc(self, need_mask):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.mask_addr = self.group_addr(6)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(4)
        self.V_addr = self.group_addr(2)
        self.softmax_src = self.ofeature_mm_1
        self.softmax_dst = self.group_addr(0)
        self.ifeature_mm_2 = self.softmax_dst
        self.ofeature_mm_2 = self.group_addr(4)
        self.store_i_addr = self.ofeature_mm_2

    def huge_alloc(self, need_mask):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(5)
        self.mask_addr = self.group_addr(7)
        self.mulsadd_a = self.ofeature_mm_1
        self.mulsadd_c = self.group_addr(3)

        self.reducemax_i = self.mulsadd_c
        self.reducemax_o = 0

        self.p1_i = self.mulsadd_c
        self.p1_o = self.mulsadd_a

        self.mul_a = self.p1_o
        self.mul_b = self.p1_i
        self.mul_o = self.group_addr(0)

        self.V_addr = self.group_addr(2)
        self.softmax_src = self.ofeature_mm_1
        self.softmax_dst = self.group_addr(0)
        self.ifeature_mm_2 = self.softmax_dst
        self.ofeature_mm_2 = self.group_addr(6)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode, need_mask):
        if mode == Tiling.TINY:
            self.tiny_alloc(need_mask)
        elif mode == Tiling.LARGE:
            self.large_alloc(need_mask)
        elif mode == Tiling.HUGE:
            self.huge_alloc(need_mask)


class GQAPrefillMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self, use_all_collect):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        if self.round_times >= 1:
            self.noc_K_addr = self.group_addr(2)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(2)
        self.mask_addr = self.group_addr(4)
        self.softmax_src = self.ofeature_mm_1
        self.softmax_dst = self.group_addr(5)
        self.V_addr = self.group_addr(7)
        self.ifeature_mm_2 = self.softmax_dst
        self.ofeature_mm_2 = self.group_addr(0)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode, use_all_collect):
        if mode == Tiling.TINY:
            self.tiny_alloc(use_all_collect)


class GQARoundPrefillMemoryAllocator(GQAPrefillMemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self, use_all_collect):
        self.Q_addr = self.group_addr(0)
        assert self.round_times <= 7, "Not Implement Yet!"
        self.K_addr = self.group_addr(1)

        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times - 1) // 2)

        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(6)] * ((self.round_times - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(6), self.group_addr(5)] * ((self.round_times - 1) // 2)

        self.mask_addr = self.group_addr(7)
        self.softmax_src = self.add_c[self.round_times - 1]
        self.softmax_dst = self.group_addr(0)

        self.V_addr = self.group_addr(1)
        self.ifeature_mm_2 = self.softmax_dst
        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_2 = self.group_addr(4)
        self.store_i_addr = self.ofeature_mm_2

    def huge_alloc(self, use_all_collect):
        self.Q_addr = self.group_addr(0)
        assert self.round_times <= 7, "Not Implement Yet!"
        self.K_addr = self.group_addr(1)
        self.V_addr = self.K_addr

        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times - 1) // 2)

        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o

        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(6)] * ((self.round_times - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(6), self.group_addr(5)] * ((self.round_times - 1) // 2)

        self.mask = self.group_addr(7.5)
        self.mask_add_a = self.add_c[self.round_times - 1]
        self.mask_add_b = self.mask
        self.mask_add_o = self.group_addr(4)

        self.first_P_cur = self.group_addr(3)
        self.first_m_i = self.group_addr(0.5)

        self.first_rdm_i = self.mask_add_o
        self.first_rdm_o = self.first_m_i

        self.first_l_i = self.group_addr(0.625)
        self.first_l_tmp = self.group_addr(2.75)
        self.second_l_i = self.group_addr(1.75)
        self.scale_o = self.group_addr(4.75)
        self.tensor_i = self.group_addr(5.5)

        self.P_next = self.group_addr(3)
        self.even_O_old = self.group_addr(6.5)
        self.even_m_i_old = self.group_addr(0.5)
        self.even_l_tmp = self.group_addr(2.75)
        self.even_l_old = self.group_addr(0.625)
        self.mm2_o = self.group_addr(7.5)
        self.O_tmp = self.group_addr(3.5)
        self.even_m_new = self.group_addr(2.5)
        self.even_max_a = self.even_m_i_old
        self.even_max_b = self.even_m_new
        self.even_max_o = self.group_addr(1.5)
        self.even_m_i = self.group_addr(1.5)
        self.even_l_i = self.group_addr(1.75)
        self.even_O_i = self.group_addr(7)
        self.even_scale_o = self.group_addr(4.75)

        self.odd_O_old = self.group_addr(7)
        self.odd_m_i_old = self.group_addr(1.5)
        self.odd_l_tmp = self.group_addr(2.75)
        self.odd_l_old = self.group_addr(1.75)
        self.mm2_o = self.group_addr(7.5)
        self.O_tmp = self.group_addr(3.5)
        self.odd_m_new = self.group_addr(2.5)
        self.odd_max_a = self.odd_m_i_old
        self.odd_max_b = self.odd_m_new
        self.odd_max_o = self.group_addr(0.5)
        self.odd_m_i = self.odd_max_o
        self.odd_l_i = self.group_addr(0.625)
        self.odd_O_i = self.group_addr(6.5)

    def run(self, mode, use_all_collect):
        if mode == Tiling.HUGE:
            self.huge_alloc(use_all_collect)
        elif mode == Tiling.TINY:
            self.tiny_alloc(use_all_collect)


class GQAAllRoundPrefillMemoryAllocator(GQAPrefillMemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self, use_all_collect):
        self.Q_addr = self.group_addr(0)
        self.noc_Q_addr = self.group_addr(1)
        self.dlt_q_i = self.noc_Q_addr

        self.K_addr = self.group_addr(1)
        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times[1] - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times[1] - 1) // 2)

        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times[1]
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times[1]

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(6)] * ((self.round_times[1] - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times[1] - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(6), self.group_addr(5)] * ((self.round_times[1] - 1) // 2)

        self.mask_addr = self.group_addr(7)
        self.softmax_src = self.add_c[self.round_times[1] - 1]
        self.softmax_dst = self.group_addr(3)

        self.V_addr = self.group_addr(1)
        self.ifeature_mm_2 = self.softmax_dst
        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_2 = self.group_addr(0)
        self.store_i_addr = self.ofeature_mm_2
        self.noc_attn_o_i = self.ofeature_mm_2
        self.noc_attn_o_o = self.group_addr(1)

        # ========== Flash Attention Buffer Allocation ==========
        # Mask related buffers
        self.mask = self.mask_addr
        self.mask_add_a = self.add_c[self.round_times[1] - 1] if self.round_times[1] > 0 else self.group_addr(5)
        self.mask_add_b = self.mask_addr
        self.mask_add_o = self.group_addr(4)
        self.masked_S_cur = self.mask_add_o

        # First KV tile state buffers
        self.first_P_cur = self.softmax_dst  # group_addr(3)
        self.first_m_i = self.group_addr(0.5)
        self.first_l_i = self.group_addr(0.625)
        self.first_l_tmp = self.group_addr(2.75)
        self.first_l_old = self.first_l_i
        self.second_l_i = self.group_addr(1.75)
        self.first_O_i = self.group_addr(7)
        self.first_m_i_old = self.first_m_i
        self.first_m_i_new = self.group_addr(6.8)
        self.first_P_next = self.group_addr(4)

        # ReduceMax buffers
        self.first_rdm_i = self.mask_add_o
        self.first_rdm_o = self.first_m_i
        self.reducemax_i = self.first_rdm_i
        self.reducemax_o = self.first_rdm_o

        # Scaling and tensor buffers
        self.scale_o = self.group_addr(4.75)
        self.tensor_i = self.group_addr(5.5)
        self.P_next = self.group_addr(3)
        self.S_next = self.group_addr(1)

        # MM2 output buffers
        self.mm2_o = self.group_addr(7.5)
        self.O_tmp = self.group_addr(3.5)

        # Even iteration buffers (for double buffering)
        self.even_P_next = self.group_addr(2)
        self.even_P_cur = self.group_addr(4)
        self.even_O_old = self.group_addr(6.5)
        self.even_O_tmp = self.group_addr(3)
        self.even_O_i = self.group_addr(7)
        self.even_m_i_old = self.group_addr(0.5)
        self.even_m_new = self.group_addr(2.5)
        self.even_l_tmp = self.group_addr(2.75)
        self.even_l_old = self.group_addr(0.625)
        self.even_l_i = self.group_addr(1.75)
        self.even_scale_o = self.group_addr(4.75)
        self.even_max_a = self.even_m_i_old
        self.even_max_b = self.even_m_new
        self.even_max_o = self.group_addr(1.5)
        self.even_m_i = self.even_max_o
        self.even_add_tmp = self.group_addr(6)

        # Odd iteration buffers (for double buffering)
        self.odd_P_next = self.group_addr(4)
        self.odd_P_cur = self.group_addr(2)
        self.odd_O_old = self.group_addr(7)
        self.odd_O_tmp = self.group_addr(3)
        self.odd_O_i = self.group_addr(6.5)
        self.odd_m_i_old = self.group_addr(1.5)
        self.odd_m_new = self.group_addr(2.5)
        self.odd_l_tmp = self.group_addr(2.75)
        self.odd_l_old = self.group_addr(1.75)
        self.odd_l_i = self.group_addr(0.625)
        self.odd_max_a = self.odd_m_i_old
        self.odd_max_b = self.odd_m_new
        self.odd_max_o = self.group_addr(0.5)
        self.odd_m_i = self.odd_max_o
        self.odd_add_tmp = self.group_addr(6)

    def huge_alloc(self, use_all_collect):
        self.Q_addr = self.group_addr(0)
        self.noc_Q_addr = self.group_addr(1)
        self.dlt_q_i = self.noc_Q_addr

        self.K_addr = self.group_addr(1)
        self.V_addr = self.K_addr

        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times[1] - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times[1] - 1) // 2)

        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o

        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times[1]
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times[1]

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(6)] * ((self.round_times[1] - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times[1] - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(6), self.group_addr(5)] * ((self.round_times[1] - 1) // 2)

        self.softmax_src = self.add_c[self.round_times[1] - 1]
        self.softmax_dst = self.group_addr(3)

        self.mask = self.group_addr(7.5)
        self.mask_addr = self.mask
        self.mask_add_a = self.add_c[self.round_times[1] - 1]
        self.mask_add_b = self.mask
        self.mask_add_o = self.group_addr(4)

        self.first_P_cur = self.group_addr(3)
        self.first_m_i = self.group_addr(0.5)

        self.first_rdm_i = self.mask_add_o
        self.first_rdm_o = self.first_m_i

        self.first_l_i = self.group_addr(0.625)
        self.first_l_tmp = self.group_addr(2.75)
        self.second_l_i = self.group_addr(1.75)
        self.scale_o = self.group_addr(4.75)
        self.tensor_i = self.group_addr(5.5)

        self.P_next = self.group_addr(3)
        self.even_O_old = self.group_addr(6.5)
        self.even_m_i_old = self.group_addr(0.5)
        self.even_l_tmp = self.group_addr(2.75)
        self.even_l_old = self.group_addr(0.625)
        self.mm2_o = self.group_addr(7.5)
        self.O_tmp = self.group_addr(3.5)
        self.even_m_new = self.group_addr(2.5)
        self.even_max_a = self.even_m_i_old
        self.even_max_b = self.even_m_new
        self.even_max_o = self.group_addr(1.5)
        self.even_m_i = self.group_addr(1.5)
        self.even_l_i = self.group_addr(1.75)
        self.even_O_i = self.group_addr(7)
        self.even_scale_o = self.group_addr(4.75)

        self.odd_O_old = self.group_addr(7)
        self.odd_m_i_old = self.group_addr(1.5)
        self.odd_l_tmp = self.group_addr(2.75)
        self.odd_l_old = self.group_addr(1.75)
        self.mm2_o = self.group_addr(7.5)
        self.O_tmp = self.group_addr(3.5)
        self.odd_m_new = self.group_addr(2.5)
        self.odd_max_a = self.odd_m_i_old
        self.odd_max_b = self.odd_m_new
        self.odd_max_o = self.group_addr(0.5)
        self.odd_m_i = self.odd_max_o
        self.odd_l_i = self.group_addr(0.625)
        self.odd_O_i = self.group_addr(6.5)

    def run(self, mode, use_all_collect):
        if mode == Tiling.TINY:
            self.tiny_alloc(use_all_collect)
        elif mode == Tiling.HUGE:
            self.huge_alloc(use_all_collect)


class GQADecodeMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        if self.round_times >= 1:
            self.noc_K_addr = self.group_addr(2)
        self.ifeature_mm_1 = self.Q_addr
        self.weight_mm_1 = self.K_addr
        self.ofeature_mm_1 = self.group_addr(2)
        self.mask_addr = self.group_addr(7)
        self.softmax_src = self.ofeature_mm_1
        self.softmax_dst = self.group_addr(5)
        self.V_addr = self.group_addr(3)
        self.ifeature_mm_2 = self.softmax_dst
        self.ofeature_mm_2 = self.group_addr(6)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()


class GQARoundDecodeMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self):
        self.Q_addr = self.group_addr(6)
        self.dlt_q_i = self.Q_addr
        self.dlt_q_o = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.V_addr = self.group_addr(1)

        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times - 1) // 2)

        self.ifeature_mm_1 = self.dlt_q_o
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(0.5)] * ((self.round_times - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(0.5), self.group_addr(5)] * ((self.round_times - 1) // 2)

        self.mask_addr = self.group_addr(7)
        self.softmax_src = self.add_c[self.round_times - 1]
        self.softmax_dst = self.group_addr(0.5)

        self.V_addr = self.group_addr(1)
        self.ifeature_mm_2 = self.softmax_dst
        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_2 = self.group_addr(6)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()


class GQAAllRoundDecodeMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self):
        self.Q_addr = self.group_addr(1)
        self.noc_Q_addr = self.group_addr(2)
        self.dlt_q_i = self.noc_Q_addr
        self.trans_q_i = self.Q_addr
        self.trans_q_o = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.V_addr = self.group_addr(1)
        self.noc_k_i = [self.group_addr(1)] + [self.group_addr(2), self.group_addr(1)] * ((self.round_times[1] - 1) // 2)
        self.noc_k_o = [self.group_addr(2)] + [self.group_addr(1), self.group_addr(2)] * ((self.round_times[1] - 1) // 2)

        self.ifeature_mm_1 = self.trans_q_o
        self.weight_mm_1 = [self.group_addr(1), self.group_addr(2)] * self.round_times[1]
        self.ofeature_mm_1 = [self.group_addr(3), self.group_addr(4)] * self.round_times[1]

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(0.5)] * ((self.round_times[1] - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times[1] - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(0.5), self.group_addr(5)] * ((self.round_times[1] - 1) // 2)

        self.mask_addr = self.group_addr(7)

        self.softmax_src = self.add_c[self.round_times[1] - 1]
        self.softmax_dst = self.group_addr(4)

        self.noc_v_i = self.noc_k_i
        self.noc_v_o = self.noc_k_o
        self.ifeature_mm_2 = self.softmax_dst
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_2 = self.group_addr(6)
        self.store_i_addr = self.ofeature_mm_2
        self.noc_attn_o_i = self.ofeature_mm_2
        self.noc_attn_o_o = self.group_addr(7)

    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()


class RoundDecodeMemoryAllocator(L2MemoryAllocator):

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self):
        self.Q_addr = self.group_addr(6)
        self.dlt_q_i = self.Q_addr
        self.dlt_q_o = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.V_addr = self.group_addr(1)

        self.ifeature_mm_1 = self.dlt_q_o
        self.weight_mm_1 = self.K_addr

        self.ofeature_mm_1 = self.group_addr(3)
        self.noc_ofeature_mm_1 = self.group_addr(4)

        self.noc_i = [self.group_addr(3)] + [self.group_addr(4), self.group_addr(3)] * ((self.round_times - 1) // 2)
        self.noc_o = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times - 1) // 2)

        self.add_a = [self.group_addr(3)] + [self.group_addr(5), self.group_addr(1)] * ((self.round_times - 1) // 2)
        self.add_b = [self.group_addr(4)] + [self.group_addr(3), self.group_addr(4)] * ((self.round_times - 1) // 2)
        self.add_c = [self.group_addr(5)] + [self.group_addr(1), self.group_addr(5)] * ((self.round_times - 1) // 2)

        self.mask_addr = self.group_addr(7)
        self.softmax_src = (self.group_addr(1)) if self.round_times % 2 == 0 else (self.group_addr(5))
        self.softmax_dst = (self.group_addr(5)) if self.round_times % 2 == 0 else (self.group_addr(1))

        self.mulsadd_a = self.softmax_src
        self.mulsadd_c = self.softmax_dst

        self.reducemax_i = self.mulsadd_c
        self.reducemax_o = 0

        self.p1_i = self.mulsadd_c
        self.p1_o = self.group_addr(2)

        self.mul_a = self.p1_o
        self.mul_b = self.p1_i
        self.mul_o = self.mulsadd_c

        self.V_addr = self.group_addr(3)
        self.ifeature_mm_2 = self.softmax_dst
        self.weight_mm_2 = self.weight_mm_1
        self.ofeature_mm_2 = self.group_addr(6)
        self.store_i_addr = self.ofeature_mm_2

    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()


class MemoryInfo(object):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        self.batch = batch
        self.var_list = var_list
        self.heads = heads
        self.q_head_dim = int(heads[0] * head_dim)
        self.k_head_dim = int(heads[1] * head_dim)
        self.v_head_dim = int(heads[2] * head_dim)
        self.head_dim = head_dim
        self.ele_bytes = ele_bytes
        self.l2_attr = {}
        self.tiling_mode = Tiling.TINY

    def calculate_round_times(self, idx = 0):
        return (int(np.ceil(1 / self.heads[idx])) - 1)

    def gen_round_times(self):
        return self.round_times

    def gen_tiling_mode(self):
        return self.tiling_mode

    def choose_mode(self, need_mask):
        head = int(np.ceil(self.heads[0]))
        full_q_size = self.var_list[0] * self.head_dim * self.ele_bytes * head // L2.CORE_NUM
        '''that means four line(four cluster)'''
        basic_ir_size = L2.CORE_NUM * self.var_list[0] * self.ele_bytes
        if full_q_size <= L2.L2_GROUP_SIZE:
            return Tiling.TINY
        elif basic_ir_size <= 2 * L2.L2_GROUP_SIZE:
            return Tiling.MEDIUM
        elif basic_ir_size <= 4 * L2.L2_GROUP_SIZE and (need_mask == False):
            return Tiling.LARGE
        else:
            return Tiling.HUGE

    def gen_tiling_list(self, mode):
        '''no need tiling'''
        if mode == Tiling.TINY:
            return [self.var_list[0], self.var_list[1], self.var_list[1]]
        elif mode == Tiling.MEDIUM:
            q_unit = L2.CORE_NUM * L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE // 2 // self.ele_bytes // self.var_list[1]
            q_unit = int(np.floor(q_unit / 16)) * 16
            k_unit = self.var_list[0]
            v_unit = L2.L2_GROUP_SIZE * L2.CORE_NUM // self.ele_bytes // self.v_head_dim
            return [q_unit, k_unit, v_unit]
        elif mode == Tiling.LARGE:
            q_unit = 64
            kv_unit = self.var_list[0]
            return [q_unit, kv_unit, kv_unit]
        elif mode == Tiling.HUGE:
            q_unit = 32
            kv_unit = self.var_list[0]
            return [q_unit, kv_unit, kv_unit]
        else:
            assert False, "Too large"

    def run(self, mode=None):
        l2_allocator = L2MemoryAllocator()
        l2_allocator.run(mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__


class StandRoundMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times()

    def run(self, mode=None, need_mask=True):
        if mode == None and isinstance(self.var_list[0], int):
            cur_mode = self.choose_mode(need_mask)
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = StandRoundMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, need_mask)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class MHAMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)

    def run(self, mode=None, need_mask=True):
        if mode == None and isinstance(self.var_list[0], int):
            cur_mode = self.choose_mode(need_mask)
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = MHAMemoryAllocator(round_times=0)
        l2_allocator.run(cur_mode, True)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQAPrefillMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times(1)

    def gen_var_limit(self, mode, paged_prefill):
        if mode == Tiling.TINY:
            q_unit = int(np.floor(L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // self.ele_bytes) / 16) * 16
            if paged_prefill or self.round_times >= 1:
                k_unit = L2.L2_GROUP_SIZE * L2.CORE_NUM // int(self.heads[1] * self.head_dim) // self.ele_bytes
            else:
                k_unit = 8192
            v_unit = L2.L2_GROUP_SIZE * L2.CORE_NUM // int(self.heads[2] * self.head_dim) // self.ele_bytes
            ir_unit = int(np.floor(np.sqrt(2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // map_of_bytes_width[SHType.fp32]) / 16)) * 16
            return min(q_unit, k_unit, v_unit, ir_unit)

    def gen_tiling_list(self, mode):
        '''no need tiling'''
        if mode == Tiling.TINY:
            return [self.var_list[0], self.var_list[1], self.var_list[1]]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = GQAPrefillMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, use_all_collect)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQARoundPrefillMemoryInfo(GQAPrefillMemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times(1)

    def gen_tiling_list(self, mode):
        if mode == Tiling.HUGE:
            # Calculate normal unit size
            norm_q_unit = 128
            while (norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes > L2.L2_GROUP_SIZE):
                norm_q_unit //= 2
            assert norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes <= 0.5 * L2.L2_GROUP_SIZE, 'Out out Memory'
            # Calculate KV unit size
            norm_kv_unit = (int(0.5 * L2.L2_GROUP_SIZE) // map_of_bytes_width[SHType.fp32] // norm_q_unit * L2.CORE_NUM)
            return [norm_q_unit] + [norm_kv_unit] * 4
        else:
            #128 is a magic number
            var_limit = (int(0.5 * L2.L2_GROUP_SIZE) // map_of_bytes_width[SHType.fp32] // 128 * L2.CORE_NUM) * 2
            norm_q_unit = L2.L2_GROUP_SIZE * L2.CORE_NUM // map_of_bytes_width[SHType.fp32] // var_limit
            return [norm_q_unit] + [self.var_list[1]] * 4

    def run(self, mode = True, use_all_collect=True):
        if mode == True:
            cur_mode = Tiling.HUGE
        else:
            cur_mode = Tiling.TINY
        self.tiling_mode = cur_mode
        l2_allocator = GQARoundPrefillMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, use_all_collect)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQAAllRoundPrefillMemoryInfo(GQAPrefillMemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = [self.calculate_round_times(i) for i in range(3)]

    def gen_tiling_list(self, mode):
        '''no need tiling'''
        if mode == Tiling.TINY:
            return [64, self.var_list[1], self.var_list[1]]

        elif mode == Tiling.HUGE:
            # Calculate normal unit size
            norm_q_unit = 128
            while (norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes > L2.L2_GROUP_SIZE):
                norm_q_unit //= 2
            assert norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes <= 0.5 * L2.L2_GROUP_SIZE, 'Out out Memory'
            # Calculate KV unit size
            norm_kv_unit = (int(0.5 * L2.L2_GROUP_SIZE) // map_of_bytes_width[SHType.fp32] // norm_q_unit * L2.CORE_NUM)
            return [norm_q_unit, norm_kv_unit, norm_kv_unit, norm_q_unit, norm_kv_unit]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = Tiling.HUGE
        self.tiling_mode = cur_mode
        l2_allocator = GQAAllRoundPrefillMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, use_all_collect)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQADecodeMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times(1)

    def gen_tiling_list(self, mode):
        batch = 16
        if mode == Tiling.TINY:
            k_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            v_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            return [batch, k_unit, v_unit]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = GQADecodeMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQARoundDecodeMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times(1)

    def gen_tiling_list(self, mode):
        batch = 16
        if mode == Tiling.TINY:
            k_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            v_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            return [batch, k_unit, v_unit]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = GQARoundDecodeMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class GQAAllRoundDecodeMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = [self.calculate_round_times(i) for i in range(3)]

    def gen_tiling_list(self, mode):
        batch = 16
        if mode == Tiling.TINY:
            k_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            v_unit = 2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            return [batch, k_unit, v_unit]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = GQAAllRoundDecodeMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class RoundDecodeMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times(1)

    def gen_tiling_list(self, mode):
        batch = 16
        if mode == Tiling.TINY:
            k_unit0 = 4 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            k_unit1 = Weight.WEI_BUF_SIZE // self.head_dim // map_of_bytes_width[SHType.fp16]
            v_unit0 = 4 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim // map_of_bytes_width[SHType.fp16]
            v_unit1 = Weight.WEI_BUF_SIZE // int(self.head_dim * self.heads[2]) // map_of_bytes_width[SHType.fp16]
            return [batch, min(k_unit0, k_unit1), min(v_unit0, v_unit1)]

    def run(self, mode=None, use_all_collect=True):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = RoundDecodeMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class CrossRoundMemoryInfo(MemoryInfo):

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        self.round_times = self.calculate_round_times()

    def gen_tiling_list(self, mode):
        if mode == Tiling.TINY:
            return [self.var_list[0], self.var_list[1], self.var_list[1]]
        if mode == Tiling.MEDIUM:
            q_unit = L2.CORE_NUM * L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE // 2 // self.ele_bytes // self.var_list[1]
            q_unit = int(np.floor(q_unit / 16)) * 16
            q_unit = min(L2.L2_GROUP_SIZE * L2.CORE_NUM // self.head_dim * (self.round_times + 1) // self.ele_bytes, q_unit)
            k_unit = self.var_list[1]
            q_unit = min(q_unit, self.var_list[0])
            v_unit = self.var_list[2]
            return [q_unit, k_unit, v_unit]

    def run(self, mode=None, need_mask=True):
        if mode == None and isinstance(self.var_list[0], int):
            cur_mode = self.choose_mode(need_mask)
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = CrossRoundMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, need_mask)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class FAMemoryInfo(object):

    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        self.var_list = var_list
        self.head_dim = head_dim
        self.ele_bytes = ele_bytes
        self.heads = heads
        self.l2_attr = {}

    def gen_base_align(self, var, base_unit):
        return (var + base_unit - 1) // base_unit * base_unit

    def group_addr(self, group_id):
        return int(L2.L2_GROUP_SIZE * group_id)

    def get_tiling_unit(self):
        # Calculate normal unit size
        norm_q_unit = 256
        while (norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes > L2.L2_GROUP_SIZE):
            norm_q_unit //= 2
        if self.var_list[0] == 1024 and self.head_dim == 128 or (self.var_list[0] == 4608 and self.head_dim == 128):
            norm_q_unit //= 2
        # Calculate KV unit size
        norm_kv_unit = (L2.L2_GROUP_SIZE // map_of_bytes_width[SHType.fp32] // norm_q_unit * L2.CORE_NUM)
        while 16 * norm_kv_unit * map_of_bytes_width[SHType.fp32] > Vector_L1.L1_SIZE // 2:
            norm_kv_unit //= 2
        if self.var_list[0] * int(self.head_dim * self.heads[0]) * self.ele_bytes <= int(self.heads[0] * L2.L2_SIZE * L2.CORE_NUM):
            tcm_q_unit = self.var_list[0]
        else:
            tcm_q_unit = L2.L2_SIZE * L2.CORE_NUM // (self.ele_bytes * self.head_dim)
            tcm_q_unit = self.gen_base_align(tcm_q_unit, 16)
        tcm_kv_unit = tcm_q_unit
        return [norm_q_unit, norm_kv_unit, norm_kv_unit, tcm_q_unit, tcm_kv_unit]

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.first_S_cur = self.group_addr(1)
        self.first_P_cur = self.group_addr(2)
        self.first_m_i = self.group_addr(0.8)
        self.first_l_i = self.group_addr(4.625)
        self.scale_o = self.group_addr(2.5)
        self.tensor_i = self.group_addr(5)

        self.S_next = self.group_addr(1)
        self.first_m_i_new = self.group_addr(6.8)
        self.first_m_i_old = self.group_addr(0.8)
        self.first_l_tmp = self.group_addr(5.75)
        self.first_l_old = self.group_addr(4.625)
        self.second_l_i = self.group_addr(7.8)
        self.first_P_next = self.group_addr(4)
        self.first_O_i = self.group_addr(7)

        self.even_P_next = self.group_addr(2)
        self.even_P_cur = self.group_addr(4)
        self.even_O_old = self.group_addr(7)
        self.even_m_i_old = self.group_addr(6.8)
        self.even_l_tmp = self.group_addr(5.75)
        self.even_l_old = self.group_addr(7.8)
        self.even_O_tmp = self.group_addr(3)
        self.even_m_new = self.group_addr(0.8)
        self.even_l_i = self.group_addr(4.5)
        self.even_add_tmp = self.group_addr(6)
        self.even_O_i = self.group_addr(6)

        self.odd_P_next = self.group_addr(4)
        self.odd_P_cur = self.group_addr(2)
        self.odd_O_old = self.group_addr(6)
        self.odd_m_i_old = self.group_addr(0.8)
        self.odd_l_tmp = self.group_addr(5.75)
        self.odd_l_old = self.group_addr(4.5)
        self.odd_O_tmp = self.group_addr(3)
        self.odd_m_new = self.group_addr(6.8)
        self.odd_l_i = self.group_addr(7.8)
        self.odd_add_tmp = self.group_addr(6)
        self.odd_O_i = self.group_addr(7)

    def run(self):
        self.alloc()
        return self.get_tiling_unit()


class FAAll2AllMemoryInfo(FAMemoryInfo):

    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        super().__init__(var_list, head_dim, ele_bytes, heads)

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.first_S_cur = self.group_addr(1)
        self.first_P_cur = self.group_addr(2)
        self.first_m_i = self.group_addr(3.5)
        self.first_l_i = self.group_addr(4.625)
        self.scale_o = self.group_addr(2.5)
        self.tensor_i = self.group_addr(5)

        self.S_next = self.group_addr(1)
        self.first_m_i_new = self.group_addr(6.5)
        self.first_m_i_old = self.group_addr(3.5)
        self.first_l_tmp = self.group_addr(5.75)
        self.first_l_old = self.group_addr(4.625)
        self.second_l_i = self.group_addr(7.5)
        self.first_P_next = self.group_addr(4)
        self.first_O_i = self.group_addr(7)

        self.even_P_next = self.group_addr(2)
        self.even_P_cur = self.group_addr(4)
        self.even_O_old = self.group_addr(7)
        self.even_m_i_old = self.group_addr(6.5)
        self.even_l_tmp = self.group_addr(5.75)
        self.even_l_old = self.group_addr(7.5)
        self.even_O_tmp = self.group_addr(3)
        self.even_m_new = self.group_addr(3.5)
        self.even_l_i = self.group_addr(4.5)
        self.even_add_tmp = self.group_addr(6)
        self.even_O_i = self.group_addr(6)

        self.odd_P_next = self.group_addr(4)
        self.odd_P_cur = self.group_addr(2)
        self.odd_O_old = self.group_addr(6)
        self.odd_m_i_old = self.group_addr(3.5)
        self.odd_l_tmp = self.group_addr(5.75)
        self.odd_l_old = self.group_addr(4.5)
        self.odd_O_tmp = self.group_addr(3)
        self.odd_m_new = self.group_addr(6.5)
        self.odd_l_i = self.group_addr(7.5)
        self.odd_add_tmp = self.group_addr(6)
        self.odd_O_i = self.group_addr(7)


class FAMaskMemoryInfo(FAMemoryInfo):

    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        super().__init__(var_list, head_dim, ele_bytes, heads)

    def get_tiling_unit(self):
        # Calculate normal unit size
        norm_q_unit = 256
        while (norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes > L2.L2_GROUP_SIZE):
            norm_q_unit //= 2
        if self.var_list[0] == 1024 and self.head_dim == 128:
            norm_q_unit //= 2
        # Calculate KV unit size
        norm_kv_unit = (L2.L2_GROUP_SIZE // map_of_bytes_width[SHType.fp32] // norm_q_unit * L2.CORE_NUM)
        while 16 * norm_kv_unit * map_of_bytes_width[SHType.fp32] > Vector_L1.L1_SIZE // 2:
            norm_kv_unit //= 2
        round_times = gen_round_times(self.heads)
        if round_times == 0:
            tcm_q_unit = L2.L2_SIZE * L2.CORE_NUM // (self.ele_bytes * self.head_dim)
        else:
            tcm_q_unit = (L2.L2_GROUP_NUM // (round_times[0] + 1)) * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.ele_bytes
            tcm_q_unit = tcm_q_unit // int(self.heads[0] * self.head_dim)
        tcm_q_unit = self.gen_base_align(tcm_q_unit, 16)
        tcm_kv_unit = self.var_list[1]
        return [norm_q_unit, norm_kv_unit, norm_kv_unit, tcm_q_unit, tcm_kv_unit]

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.ofeature_mm_1 = self.group_addr(1)
        self.first_S_cur = self.group_addr(1)
        self.mask = self.group_addr(3.5)
        self.masked_S_cur = self.group_addr(2)

        self.mask_add_a = self.first_S_cur
        self.mask_add_b = self.mask
        self.mask_add_o = self.masked_S_cur

        self.first_P_cur = self.group_addr(3)
        self.first_m_i = self.group_addr(0.5)

        self.reducemax_i = self.mask_add_o
        self.reducemax_o = self.first_m_i

        self.first_l_i = self.group_addr(0.625)
        self.scale_o = self.group_addr(5.5)
        self.tensor_i = self.group_addr(5)

        self.S_next = self.group_addr(2)
        self.first_m_i_new = self.group_addr(6.5)
        self.first_m_i_old = self.group_addr(0.5)
        self.first_l_tmp = self.group_addr(5.75)
        self.first_l_old = self.group_addr(0.625)
        self.second_l_i = self.group_addr(7.5)
        self.first_P_next = self.group_addr(3)
        self.first_O_i = self.group_addr(6)

        self.even_P_next = self.group_addr(3)
        self.even_P_cur = self.group_addr(3)
        self.even_O_old = self.group_addr(6)
        self.even_m_i_old = self.group_addr(6.5)
        self.even_l_tmp = self.group_addr(5.75)
        self.even_l_old = self.group_addr(7.5)
        self.even_O_tmp = self.group_addr(4)
        self.even_m_new = self.group_addr(0.5)
        self.even_l_i = self.group_addr(4.5)
        self.even_O_i = self.group_addr(7)
        self.even_scale_o = self.group_addr(3.75)

        self.odd_P_next = self.group_addr(3)
        self.odd_P_cur = self.group_addr(3)
        self.odd_O_old = self.group_addr(7)
        self.odd_m_i_old = self.group_addr(0.5)
        self.odd_l_tmp = self.group_addr(5.75)
        self.odd_l_old = self.group_addr(4.5)
        self.odd_O_tmp = self.group_addr(4)
        self.odd_m_new = self.group_addr(6.5)
        self.odd_l_i = self.group_addr(7.5)
        self.odd_O_i = self.group_addr(6)
        self.odd_mask = self.group_addr(7.5)


class PrefillMLAMemoryAllocator(L2MemoryAllocator):

    def __init__(self, default_addr=0) -> None:
        addr_list = [
            'q_nope_addr', 'q_rope_addr', 'latent_kv_addr', 'pe_cache_addr', 'mask_addr', 'nope_score_addr', 'rope_score_addr', 'score_addr',
            'masked_score_addr', 'attn_weight_addr', 'out_addr'
        ]
        for addr in addr_list:
            setattr(self, addr, default_addr)

    '''each tensor only occupy one group of L2'''

    def tiny_alloc(self):
        self.q_nope_addr = self.group_addr(0)
        self.latent_kv_addr = self.group_addr(2)
        self.nope_score_addr = self.group_addr(4)
        self.q_rope_addr = self.group_addr(0)
        self.pe_cache_addr = self.group_addr(1)
        self.rope_score_addr = self.group_addr(6)
        self.add_score_addr = self.group_addr(0)
        self.scale_score_addr = self.group_addr(4)
        self.mask_addr = self.group_addr(6)
        self.masked_score_addr = self.group_addr(0)
        self.attn_weight_addr = self.group_addr(4)
        self.tranpose_v_addr = self.group_addr(6)
        self.out_addr = self.group_addr(2)

    def huge_alloc(self):
        self.nope_Q = self.group_addr(0)
        self.nope_K = self.group_addr(1)
        self.nope_mm1 = self.group_addr(2)
        self.rope_Q = self.group_addr(0.25)
        self.rope_K = self.group_addr(2.25)
        self.rope_mm1 = self.group_addr(4)
        self.sum_mm1 = self.group_addr(5)
        self.mask = self.group_addr(6.25)
        self.mask_S_cur = self.group_addr(2)
        self.transpose_v = self.group_addr(3)

        self.odd_m_i = self.group_addr(4.375)
        self.P_cur = self.group_addr(6)
        self.tensor_i = self.group_addr(7)
        self.odd_l_i = self.group_addr(4.25)
        self.even_l_i = self.group_addr(5.5)

        self.m_tmp = self.group_addr(0.375)
        self.l_tmp = self.group_addr(7.125)

        self.even_m_i = self.group_addr(2.375)
        self.even_scale_o = self.group_addr(0.625)
        self.scale_o = self.group_addr(0.75)

        self.O_tmp = self.group_addr(2.5)
        self.odd_O_i = self.group_addr(4.5)
        self.even_O_i = self.group_addr(6.5)



    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()

        elif mode == Tiling.HUGE:
            self.huge_alloc()


class DecodeMLAMemoryAllocator(L2MemoryAllocator):

    def __init__(self, default_addr=0) -> None:
        addr_list = [
            'q_nope_addr', 'q_rope_addr', 'latent_kv_addr', 'pe_cache_addr', 'mask_addr', 'nope_score_addr', 'rope_score_addr', 'score_addr',
            'masked_score_addr', 'attn_weight_addr', 'out_addr'
        ]
        for addr in addr_list:
            setattr(self, addr, default_addr)

    '''each tensor only occupy one group of L2'''

    def tiny_alloc(self):
        self.q_nope_addr = self.group_addr(1)
        self.q_rope_addr = self.group_addr(2)
        self.q_nope_real_addr = self.group_addr(0)
        self.q_rope_real_addr = self.group_addr(0.5)
        self.latent_kv_addr = self.group_addr(1)
        self.pe_cache_addr = self.group_addr(2)
        self.nope_score_addr = self.group_addr(3)
        self.rope_score_addr = self.group_addr(4)
        self.add_score_addr = self.group_addr(5)
        self.scale_score_addr = self.group_addr(2)
        self.mask_addr = self.group_addr(6)
        self.masked_score_addr = self.group_addr(3)
        self.attn_weight_addr = self.group_addr(4)
        self.tranpose_v_addr = self.group_addr(5)
        self.out_addr = self.group_addr(7)

    def run(self, mode):
        if mode == Tiling.TINY:
            self.tiny_alloc()


class PrefillMLAMemoryInfo():

    def __init__(self, var_list, mla_args: MLAArgs) -> None:
        self.var_list = var_list
        self.num_heads = mla_args.num_heads
        self.q_lora_rank = mla_args.q_lora_rank
        self.kv_lora_rank = mla_args.kv_lora_rank
        self.qk_nope_head_dim = mla_args.qk_nope_head_dim
        self.qk_rope_head_dim = mla_args.qk_rope_head_dim
        self.v_head_dim = mla_args.v_head_dim
        self.l2_attr = dict()

    def gen_var_limit(self):
        if self.tiling_mode == Tiling.TINY:
            q_unit = int(np.floor(2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.qk_nope_head_dim // 2) / 16) * 16
            kv_unit = int(np.floor(2 * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.kv_lora_rank // 2) / 16) * 16
            ir_unit = int(np.sqrt(2 * np.floor(L2.L2_GROUP_SIZE * L2.CORE_NUM // 4))) // 16 * 16
            return min(q_unit, kv_unit, ir_unit)


    def gen_tiling_list(self, mode):
        '''no need tiling'''
        if mode == Tiling.TINY:
            return [self.var_list[0], self.var_list[1]]
        elif mode == Tiling.HUGE:
            return [32, 128, 128, 128, 128]

    def run(self, mode=None):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = Tiling.HUGE
        self.tiling_mode = cur_mode
        l2_allocator = PrefillMLAMemoryAllocator()
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class DecodeMLAMemoryInfo():

    def __init__(self, var_list, mla_args) -> None:
        self.var_list = var_list
        self.num_heads = mla_args.num_heads
        self.q_lora_rank = mla_args.q_lora_rank
        self.kv_lora_rank = mla_args.kv_lora_rank
        self.qk_nope_head_dim = mla_args.qk_nope_head_dim
        self.qk_rope_head_dim = mla_args.qk_rope_head_dim
        self.v_head_dim = mla_args.v_head_dim
        self.l2_attr = dict()

    def gen_var_limit(self):
        if self.tiling_mode == Tiling.TINY:
            q_unit = int(np.floor(L2.L2_GROUP_SIZE * L2.CORE_NUM // self.qk_nope_head_dim // 2) / 16) * 16
            kv_unit = int(np.floor(L2.L2_GROUP_SIZE * L2.CORE_NUM // self.kv_lora_rank // 2) / 16) * 16
            ir_unit = int(np.sqrt(np.floor(L2.L2_GROUP_SIZE * L2.CORE_NUM // 4))) // 16 * 16
            return min(q_unit, kv_unit, ir_unit)

    def gen_tiling_list(self, mode):
        '''no need tiling'''
        batch = 16
        kv_unit0 = L2.L2_GROUP_SIZE * L2.CORE_NUM // self.kv_lora_rank // map_of_bytes_width[SHType.fp16]
        kv_unit1 = Weight.WEI_BUF_SIZE // self.kv_lora_rank // map_of_bytes_width[SHType.fp16]
        pe_unit0 = L2.L2_GROUP_SIZE * L2.CORE_NUM // self.qk_rope_head_dim // map_of_bytes_width[SHType.fp16]
        pe_unit1 = Weight.WEI_BUF_SIZE // self.qk_rope_head_dim // map_of_bytes_width[SHType.fp16]
        return [batch, min(kv_unit0, kv_unit1), min(pe_unit0, pe_unit1)]

    def run(self, mode=None):
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = mode
        self.tiling_mode = cur_mode
        l2_allocator = DecodeMLAMemoryAllocator()
        l2_allocator.run(cur_mode)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class FlashAttentionMaskInfo(FAMemoryInfo):

    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        super().__init__(var_list, head_dim, ele_bytes, heads)

    def get_tiling_unit(self):
        norm_q_unit = 16
        norm_kv_unit = 512
        return [norm_q_unit, norm_kv_unit, norm_kv_unit]

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.V_addr = self.group_addr(0.5)
        self.first_S_cur = self.group_addr(2)
        self.noc_S_cur_1 = self.group_addr(3)
        self.noc_S_cur_2 = self.group_addr(2)
        self.add_noc_S_cur_1 = self.group_addr(4)
        self.add_noc_S_cur_2 = self.noc_S_cur_1

        self.mask = self.group_addr(5)
        self.masked_S_cur = self.add_noc_S_cur_1
        self.first_m_i = self.group_addr(3.5)

        self.first_P_cur = self.group_addr(6)
        self.first_P_next = self.first_P_cur
        self.first_l_i = self.group_addr(3.625)
        self.tensor_i = self.group_addr(7)
        self.first_m_tmp = self.group_addr(2.5)
        self.first_l_tmp = self.group_addr(2.625)
        self.scale_o = self.group_addr(2.75)

        self.S_next = self.add_noc_S_cur_1
        self.first_m_i_new = self.group_addr(1.5)
        self.first_m_i_old = self.first_m_i

        self.first_l_old = self.first_l_i
        self.second_l_i = self.group_addr(1.625)
        self.first_O_i = self.group_addr(3.875)

        self.even_P_next = self.first_P_cur
        self.even_P_cur = self.first_P_cur
        self.even_O_old = self.first_O_i
        self.even_m_i_old = self.first_m_i_new
        self.even_l_tmp = self.first_l_tmp
        self.even_l_old = self.second_l_i
        self.even_O_tmp = self.group_addr(5.5)
        self.even_m_new = self.first_m_i
        self.even_l_i = self.group_addr(4.625)
        self.even_O_i = self.group_addr(1.75)
        self.even_scale_o = self.group_addr(7.5)

        self.odd_P_next = self.first_P_cur
        self.odd_P_cur = self.first_P_cur
        self.odd_O_old = self.even_O_i
        self.odd_m_i_old = self.first_m_i
        self.odd_l_tmp = self.first_l_tmp
        self.odd_l_old = self.even_l_i
        self.odd_O_tmp = self.even_O_tmp
        self.odd_m_new = self.first_m_i_new
        self.odd_l_i = self.second_l_i
        self.odd_O_i = self.first_O_i


class VarLenGQAAllRoundPrefillMemoryAllocator(GQAAllRoundPrefillMemoryAllocator):
    """
    L2 Memory Allocator for PD Fused GQA AllRound Prefill.
    
    This allocator handles memory allocation for prefill attention when:
    - Q, K, V all require NOC polling (round)
    - Uses KV cache gather mode with k_idx/v_idx
    - Supports dynamic seq_len
    
    Inherits from GQAAllRoundPrefillMemoryAllocator and adds PD-specific buffers.
    """

    def __init__(self, round_times, default_addr=0) -> None:
        super().__init__(round_times, default_addr)

    def tiny_alloc(self, use_all_collect):
        """
        Allocate L2 buffers for TINY mode (kv_len <= 256).
        
        Buffer layout:
        - Group 0: Q_addr, ofeature_mm_2 (store), noc_attn_o_i
        - Group 1: noc_Q_addr (dlt_q_i), K_addr, noc_k_i[0], noc_attn_o_o
        - Group 2: noc_k_o[0], noc_k_i[1]...
        - Group 3: ofeature_mm_1[0], add_a[0], softmax_dst, ifeature_mm_2
        - Group 4: ofeature_mm_1[1], add_b[0]...
        - Group 5: add_c[0]...
        - Group 6: add_c_alt...
        - Group 7: mask_addr
        
        Ping-pong buffers are used for overlapping NOC transfer and computation.
        """
        # Call parent's tiny_alloc which already defines all necessary buffers
        super().tiny_alloc(use_all_collect)
        # Add PD-specific aliases for clarity
        # MM2 input is from softmax output
        self.ifeature_mm_2 = self.softmax_dst


class VarLenGQARoundPrefillMemoryInfo(GQARoundPrefillMemoryInfo):
    """
    MemoryInfo for PD Fused GQA Round Prefill.
    
    This class manages memory information for prefill attention when:
    - Only K, V require NOC polling (Round scenario)
    - Q heads per tile >= 1 (no Q NOC polling needed)
    - Uses KV cache gather mode
    - Supports dynamic seq_len
    
    Inherits round_times calculation from GQARoundPrefillMemoryInfo.
    """

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        # round_times is already calculated in parent for K/V

    def run(self, mode=None, use_all_collect=True):
        """
        Run memory allocation for the specified mode.
        
        Args:
            mode: Tiling mode (None/False for TINY, else HUGE)
            use_all_collect: Whether to use all_collect mode
            
        Returns:
            var_list: Tiling sizes for the current mode
        """
        if mode == None or mode == False:
            cur_mode = Tiling.TINY
        else:
            cur_mode = Tiling.HUGE
        self.tiling_mode = cur_mode
        
        # Use GQARoundPrefillMemoryAllocator (same as parent)
        l2_allocator = GQARoundPrefillMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, use_all_collect)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        
        var_list = self.gen_tiling_list(cur_mode)
        return var_list


class VarLenGQAAllRoundPrefillMemoryInfo(GQAAllRoundPrefillMemoryInfo):
    """
    MemoryInfo for PD Fused GQA AllRound Prefill.
    
    This class manages memory information for prefill attention when:
    - Q, K, V all require NOC polling (AllRound scenario)
    - Uses KV cache gather mode
    - Supports dynamic seq_len
    
    Inherits round_times calculation from GQAAllRoundPrefillMemoryInfo.
    """

    def __init__(self, batch, var_list, heads, head_dim, ele_bytes) -> None:
        super().__init__(batch, var_list, heads, head_dim, ele_bytes)
        # round_times is already calculated in parent: [q_round, k_round, v_round]

    def run(self, mode=None, use_all_collect=True):
        """
        Run memory allocation for the specified mode.
        
        Args:
            mode: Tiling mode (None for TINY, else HUGE)
            use_all_collect: Whether to use all_collect mode
            
        Returns:
            var_list: Tiling sizes for the current mode
        """
        if mode == None:
            cur_mode = Tiling.TINY
        else:
            cur_mode = Tiling.HUGE
        self.tiling_mode = cur_mode
        
        # Use PD-specific allocator
        l2_allocator = VarLenGQAAllRoundPrefillMemoryAllocator(self.round_times)
        l2_allocator.run(cur_mode, use_all_collect)
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
        
        var_list = self.gen_tiling_list(cur_mode)
        return var_list

class FANoRoundMemoryInfo(FAMemoryInfo):
    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        super().__init__(var_list, head_dim, ele_bytes, heads)

    def gen_tiling_list(self):
        # Calculate normal unit size
        # norm_q_unit = 256
        # while (norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes > L2.L2_GROUP_SIZE):
        #     norm_q_unit //= 2
        # assert norm_q_unit // L2.CORE_NUM * self.head_dim * self.ele_bytes <= 1 * L2.L2_GROUP_SIZE, 'Out out Memory'
        # # Calculate KV unit size
        # norm_kv_unit = (int(1 * L2.L2_GROUP_SIZE) // map_of_bytes_width[SHType.fp32] // norm_q_unit * L2.CORE_NUM)

        return [128] + [256] * 4

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.ofeature_mm_1 = self.group_addr(2)
        self.mask = self.group_addr(3)
        self.mask_score = self.group_addr(4)
        self.first_m_i = self.group_addr(3.5)
        self.first_P_cur = self.group_addr(2)
        self.tensor_i = self.group_addr(5)
        self.first_l_i = self.group_addr(3.625)

        self.m_tmp = self.group_addr(0.5)
        self.even_m_i = self.first_m_i
        self.odd_m_i = self.group_addr(6.5)
        self.P_cur = self.first_P_cur
        self.l_tmp = self.group_addr(0.625)

        self.V_addr = self.K_addr

        self.mm2_o = self.group_addr(7)
        self.scale_o = self.group_addr(0.75)
        self.O_tmp = self.group_addr(5.5)
        self.even_l_i = self.first_l_i
        self.odd_l_i = self.group_addr(6.625)

        self.even_O_i = self.group_addr(7.5)
        self.odd_O_i = self.group_addr(6)



    def run(self):
        self.alloc()
        self.l2_attr['l2_alloc'] = self.__dict__
        var_list = self.gen_tiling_list()
        return var_list

class FAStepMemoryInfo(FAMemoryInfo):
    def __init__(self, var_list, head_dim, ele_bytes, heads) -> None:
        super().__init__(var_list, head_dim, ele_bytes, heads)

    def gen_tiling_list(self):
        return [128] + [128] * 4

    def alloc(self):
        self.Q_addr = self.group_addr(0)
        self.K_addr = self.group_addr(1)
        self.mm1 = self.group_addr(2)
        self.mask = self.group_addr(3)
        self.S_cur = self.group_addr(4)
        self.P_cur = self.group_addr(5)
        self.tensor_i = self.group_addr(6.5)


        self.m_tmp = self.group_addr(0.5)
        self.l_tmp = self.group_addr(0.75)
        self.scale_o = self.group_addr(0.625)

        self.m_i = [self.group_addr(3.5), self.group_addr(7.5)]
        self.l_i = [self.group_addr(3.75), self.group_addr(7.75)]

        self.first_m_i = self.group_addr(3.5)
        self.first_l_i = self.group_addr(3.75)


        self.V_addr = self.group_addr(1.5)
        self.mm2 = self.group_addr(2.5)
        self.O_tmp = self.group_addr(6)
        self.O_i = [self.group_addr(7), self.group_addr(4.5)]
        

    
        

    def run(self):
        self.alloc()
        self.l2_attr['l2_alloc'] = self.__dict__
        var_list = self.gen_tiling_list()
        return var_list