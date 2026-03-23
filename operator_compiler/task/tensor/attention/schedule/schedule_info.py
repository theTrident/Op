from abc import abstractmethod
from AGOPS.utility import L2


class L2BufferAllocator():

    def __init__(self, q_group_num, k_group_num, ir_group_num) -> None:
        self.ir_group_num = ir_group_num
        self.q_group_num = q_group_num
        self.k_group_num = k_group_num
        self.Q_addr = 0
        self.K_addr = 0
        self.ifeature_mm_1 = 0
        self.weight_mm_1 = 0
        self.ofeature_mm_1 = 0
        self.mask = 0
        self.add_O = 0
        self.softmax_src = 0
        self.softmax_dst = 0
        self.V_addr = 0
        self.dlt_i = 0
        self.dlt_o = 0
        self.ifeature_mm_2 = 0
        self.weight_mm_2 = 0
        self.ofeature_mm_2 = 0
        ...

    def group_addr(self, group_id):
        return L2.L2_GROUP_SIZE * group_id

    @abstractmethod
    def run():
        ...


class DynamicBufferAllocator(L2BufferAllocator):

    def __init__(self, q_group_num, kv_cache_group_num, ir_group_num) -> None:
        """
        Controlling the allocation of on-chip L2 cache space.
        """
        super().__init__(q_group_num, kv_cache_group_num, ir_group_num)

    def run(self):
        '''1. Q L2 addr'''
        self.Q = 0
        '''3. Matmul1 l2 addr'''
        self.ofeature_mm_1 = self.ir_group_num * 4 * L2.L2_GROUP_SIZE
        '''ALibi Tensor'''
        self.mask = 7 * L2.L2_GROUP_SIZE
        '''5. Add l2 addr'''
        self.add_O = self.ir_group_num * L2.L2_GROUP_SIZE * 2
        '''6 Softmax'''
        self.softmax_src = self.add_O
        self.softmax_dst = self.ir_group_num * L2.L2_GROUP_SIZE * 4
        '''7. Matmul2'''
        self.ofeature_mm_2 = self.q_group_num * L2.L2_GROUP_SIZE * 6

        self.K_ping_1 = L2.L2_GROUP_SIZE * 2
        self.K_pong_1 = L2.L2_GROUP_SIZE * 3
        '''sofmtax input and output'''
        self.V_ping_1 = 2 * L2.L2_GROUP_SIZE
        self.V_pong_1 = 3 * L2.L2_GROUP_SIZE


class DynamicScheduleInfo(object):

    def __init__(self, B, N, ele_bytes) -> None:
        self.B = B
        self.N = N
        self.ele_bytes = ele_bytes

        self.l2_attr = {}

        self.q_group_num = 0
        self.kv_cache_group_num = 0
        self.ir_group_num = 0
        self.l_unit_limit = 0
        self.l_list = [256, 256, 256]

    def run(self):
        self.q_group_num = 1
        self.kv_cache_group_num = 1
        self.ir_group_num = 1
        l2_allocator = DynamicBufferAllocator(self.q_group_num, self.kv_cache_group_num, self.ir_group_num)
        l2_allocator.run()
        self.l2_attr['l2_alloc'] = l2_allocator.__dict__
