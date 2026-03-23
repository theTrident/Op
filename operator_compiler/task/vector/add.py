import math
from typing import Tuple, List
from AGOPS.utility import SHJob, Var, L2, BufferType, AddrGenerator, EngineName, SHType, \
    ParallelDataMap, SHTensor
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, AddKernel, SyncKernel
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
import numpy as np

from AGOPS.operator_compiler.task.vector.vvv_task_old import VVVTaskOld
from AGOPS.operator_compiler.task.vector.vvv_task import VVVTask


class AddTask1(VVVTaskOld):

    def init_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE]
        self.block_1 = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]

    def is_broadcast(self) -> bool:
        if self.tensor_in_list[0].num == self.tensor_out_list[0].num:
            return False if self.tensor_in_list[1].num == self.tensor_out_list[0].num else True
        else:
            return True

    def complement_shape(self, op_0_shape, op_1_shape) -> Tuple[tuple, tuple]:
        if len(op_0_shape) == len(op_1_shape):
            return op_0_shape, op_1_shape

        completion = [1 for i in range(abs(len(op_0_shape) - len(op_1_shape)))]
        if len(op_0_shape) < len(op_1_shape):
            completion.extend(op_0_shape)
            return completion, op_1_shape
        else:
            completion.extend(op_1_shape)
            return op_0_shape, completion

    def broadcast_canonicalization(self, op_0_shape, op_1_shape) -> Tuple[tuple, tuple]:

        def vertical_merge(l_shape, r_shape) -> Tuple[tuple, tuple]:
            cursor_a = 0
            cursor_b = 0
            merge_l_shape = []
            merge_r_shape = []
            while cursor_a != len(l_shape):
                if l_shape[cursor_a] != r_shape[cursor_a]:
                    merge_l_shape.append(l_shape[cursor_a])
                    merge_r_shape.append(r_shape[cursor_a])
                    cursor_a += 1
                    cursor_b = cursor_a
                    continue

                while cursor_b != len(l_shape):
                    cursor_b += 1
                    if cursor_b == len(l_shape):
                        merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                        merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                        cursor_a = cursor_b
                        break

                    if l_shape[cursor_b] == r_shape[cursor_b]:
                        continue

                    if l_shape[cursor_b] != r_shape[cursor_b]:
                        merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                        merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                        cursor_a = cursor_b
                        break

            return merge_l_shape, merge_r_shape

        def horizontal_merge(l_shape, r_shape) -> Tuple[tuple, tuple]:

            def merger(l_shape, r_shape) -> Tuple[tuple, tuple]:
                cursor_a = 0
                cursor_b = 0
                merge_l_shape = []
                merge_r_shape = []

                while cursor_a != len(l_shape):
                    if l_shape[cursor_a] != 1:
                        merge_l_shape.append(l_shape[cursor_a])
                        merge_r_shape.append(r_shape[cursor_a])
                        cursor_a += 1
                        cursor_b = cursor_a
                        continue

                    while cursor_b != len(l_shape):
                        cursor_b += 1
                        if cursor_b == len(l_shape):
                            merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                            merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                            cursor_a = cursor_b
                            break

                        if l_shape[cursor_b] == 1:
                            continue

                        if l_shape[cursor_b] != 1:
                            merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                            merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                            cursor_a = cursor_b
                            break

                return merge_l_shape, merge_r_shape

            if len(l_shape) == 1:
                return l_shape, r_shape
            merge_l, merge_r = merger(l_shape, r_shape)
            res_l, res_r = merger(merge_r, merge_l)

            return res_r, res_l

        l_s, r_s = self.complement_shape(op_0_shape, op_1_shape)
        l_s, r_s = vertical_merge(l_s, r_s)
        l_s, r_s = horizontal_merge(l_s, r_s)
        return l_s, r_s

    def check_broadcast_state(self, op0_s, op1_s) -> List[int]:
        """ Check state in op0 and op1.
            0:: same
            1:: m, 1
            2:: 1, n
        """
        assert len(op0_s) == len(op1_s), "need complement first."
        state = []
        for i in range(len(op0_s)):
            if op0_s[i] == op1_s[i]:
                state.append(0)
                continue

            if op1_s[i] == 1:
                state.append(1)

            if op0_s[i] == 1:
                state.append(2)
        return state

    def trans_merge_same_state(self, state, cur_idx):
        core_state = state[-3:]
        pre_state = state[:-3]
        order = [i for i in range(len(state))]
        for i in range(len(core_state)):
            if pre_state[cur_idx] == core_state[i]:
                exchange_id = i + len(pre_state) - 1
                exchange_with = cur_idx

                temp = order[exchange_id]
                order[exchange_id] = exchange_with
                order[exchange_with] = temp
                break

        return order

    def shape_norm(self):
        if self.is_broadcast():
            # Implementation details are in
            # http://10.10.224.102/pages/viewpage.action?pageId=118537877
            l_s, r_s = self.broadcast_canonicalization(self.tensor_in_list[0].shape, self.tensor_in_list[1].shape)
            if len(l_s) > 3:
                self.trans_record = []
                iter_l_s = l_s
                iter_r_s = r_s
                while 1:
                    state = self.check_broadcast_state(iter_l_s, iter_r_s)
                    order = self.trans_merge_same_state(state, len(state) - 3 - 1)
                    after_trans_l = [iter_l_s[o] for o in order]
                    after_trans_r = [iter_r_s[o] for o in order]
                    self.trans_record.append((order, iter_l_s, iter_r_s))
                    iter_l_s, iter_r_s = self.broadcast_canonicalization(after_trans_l, after_trans_r)
                    if len(iter_l_s) <= 3:
                        break
            self.tensor_in_list[0].reshape(l_s)
            self.tensor_in_list[1].reshape(r_s)
        else:
            _shape = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(_shape[0], 4, self.prod(_shape[1:]) // 4))
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(_shape[0], 4, self.prod(_shape[1:]) // 4))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=(_shape[0], 4, self.prod(_shape[1:]) // 4))

    def broadcast(self):

        def get_compute_shape():
            l_res, r_res = [], []
            for r_iter in self.trans_record:
                l_res = [r_iter[1][o] for o in r_iter[0]]
                r_res = [r_iter[2][o] for o in r_iter[0]]
                l_res, r_res = self.broadcast_canonicalization(l_res, r_res)
            return l_res, r_res

        self.init_l2()
        sch = VecSchedule()
        i = Var('i', dtype=SHType.int32)
        state = self.check_broadcast_state(self.tensor_in_list[0].shape, self.tensor_in_list[1].shape)
        assert state == [0, 1, 0, 1, 0], 'unsupport broadcast state.'
        tile_num = self.tensor_in_list[0].shape[0]
        t_in_0, t_in_0_gen = sch.tilling(self.tensor_in_list[0], 0, 1)
        t_in_0 = sch.squeeze(t_in_0, 0)
        order = [1, 0, 2, 3]
        l_s_info = SplitInfo(LayoutKind.K16, [0], addr_gen=t_in_0_gen)
        k_load, t_load_0 = sch.load_pattern(t_in_0, self.block_0[0], l_s_info)
        k_trans, t_trans = sch.trans(t_load_0, self.block_1[0], order)
        shape_before_merge = t_trans.shape
        l_1_s_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        k_load_1, t_load_1 = sch.load_pattern(self.tensor_in_list[1], self.block_2[0], l_1_s_info, {'rdma_mode': 'broadcast'})

        t_in_1_shape = [self.tensor_in_list[1].shape[o + 1] for o in order]
        tgt_0, tgt_1 = self.broadcast_canonicalization(t_trans.shape, t_in_1_shape)
        t_trans = sch.reshape(t_trans, tgt_0, 1)
        t_load_1 = sch.reshape(t_load_1, (4, 1, *tgt_1))  # real shape 1 is 4, split use loop.
        t_load_1 = sch.c_map_remap(t_load_1, 0, 4, [range(4)])
        t_load_1 = t_load_1.clone(addr=i * np.prod(t_load_1.shape[2:]) * t_load_1.ele_bytes + self.block_2[0])

        l_t_trans = sch.split(t_trans, 0, 1)
        l_t_op_1 = sch.split(t_load_1, 2, 1)

        k_l_add, t_l_add = [], []
        for idx, op_0 in enumerate(l_t_trans):
            dst_addr = self.block_3[0] + idx * np.prod(op_0.shape[1:]) // 4 * op_0.ele_bytes
            src_addr = self.block_1[0] + idx * np.prod(l_t_trans[0].shape) // 4 * op_0.ele_bytes
            k_add, t_add = sch.compute(AddKernel, [op_0.clone(addr=src_addr), l_t_op_1[idx]], int(dst_addr), attrs={'broadcast': 'n'})
            k_l_add.append(k_add)
            t_l_add.append(t_add)

        t_res = sch.concat(t_l_add, 0, self.block_3[0])
        t_res = sch.reshape(t_res, shape_before_merge)
        k_trans_back, t_trans_back = sch.trans(t_res, self.block_1[0], order)

        t_out_0, t_out_0_gen = sch.tilling(self.tensor_out_list[0], 1, 1)
        s_out_info = SplitInfo(LayoutKind.K16, [0], addr_gen=t_out_0_gen)
        k_store, _ = sch.store_pattern(t_trans_back, self.tensor_out_list[0].addr, s_out_info)
        #sync
        k_load_1.set_sbarrier([14])
        k_load.set_wbarrier([14])
        k_load.set_sbarrier([1])
        k_trans.set_wbarrier([1])
        k_trans.set_sbarrier([2])
        for idx, k in enumerate(k_l_add):
            k.set_wbarrier([(2 + idx) % 14])
            k.set_sbarrier([(2 + idx + 1) % 14])
        k_trans_back.set_wbarrier(k_l_add[-1].sbarrier)
        k_trans_back.set_sbarrier([(k_l_add[-1].sbarrier[0] + 1) % 14])
        k_store.set_wbarrier(k_trans_back.sbarrier)
        k_store.set_sbarrier([14])

        self.job.set_addr_generator(t_in_0_gen)
        self.job.set_addr_generator(t_out_0_gen)
        self.job._fn(k_load_1)
        with self.job._for(i, 0, i < tile_num, 1):
            self.job._fn(k_load)
            self.job._fn(k_trans)
            for k in k_l_add:
                self.job._fn(k)
            self.job._fn(k_trans_back)
            self.job._fn(k_store)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set([15])
        return self.job

    def init_l2_1(self):
        self.block_0 = [0]
        self.block_1 = [L2.L2_GROUP_SIZE * 2]
        self.block_2 = [L2.L2_GROUP_SIZE * 4]
        self.block_3 = [L2.L2_GROUP_SIZE * 6]

    def check_shape_diff(self) -> bool:
        diff_num = 0
        for i in range(len(self.tensor_in_list[0].shape)):
            if self.tensor_in_list[0].shape[i] != self.tensor_in_list[1].shape[i]:
                diff_num = diff_num + 1
        if diff_num == 1:
            return True
        else:
            return False

    def broadcast_for_oneaxis_2d(self, sch: VecSchedule):
        B, C2 = self.tensor_in_list[0].shape
        ele_bytes = self.tensor_in_list[0].ele_bytes
        b = self.tensor_in_list[1].shape[-2]
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, 1, B, C2))
        self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(1, 1, b, C2))
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)
        max_sz = L2.L2_SIZE * 4 // (4 * ele_bytes * C2)
        if B > max_sz:
            t_in_l, t_in_l_addr_gen = sch.tilling(self.tensor_in_list[0], -2, max_sz)
            t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], -2, max_sz)
            l_s_info_l = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_l_addr_gen)
            o_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, tcm_region=self.tensor_out_list[0].tcm_region)

        if B % max_sz != 0:
            tcm_addr_offset = max_sz * (B // max_sz) * C2 * ele_bytes
            t_in_l_rem = self.tensor_in_list[0].clone(shape=(1, 1, B % max_sz, C2), addr=self.tensor_in_list[0].addr + tcm_addr_offset)
            t_out_rem = self.tensor_out_list[0].clone(shape=(1, 1, B % max_sz, C2),
                                                      addr=self.tensor_out_list[0].addr + tcm_addr_offset,
                                                      tcm_region=self.tensor_out_list[0].tcm_region)
            l_s_info_l_rem = SplitInfo(LayoutKind.K16, [2])
            o_info_rem = SplitInfo(LayoutKind.K16, [2])
        #load L
        k_load_l, t_load_l = sch.load_pattern(t_in_l, self.block_0[0], l_s_info_l)
        if B % max_sz != 0:
            k_load_rem, t_load_rem = sch.load_pattern(t_in_l_rem, self.block_0[0], l_s_info_l_rem)

        #load R
        l_s_info_r = SplitInfo(LayoutKind.ELEMENT_WISE)
        k_load_r, t_load_r = sch.load_pattern(self.tensor_in_list[1], self.block_1[0], l_s_info_r, {"rdma_mode": "broadcast"})

        shape_slice = (1, 1, 1, C2)
        t_load_r_slice = t_load_r.clone(shape=shape_slice)
        attrs_broadcast = {'broadcast': 'n'}
        k_add, t_add = sch.compute(AddKernel, [t_load_l, t_load_r_slice], self.block_3[0], attrs=attrs_broadcast)
        if B % max_sz != 0:
            k_add_rem, t_add_rem = sch.compute(AddKernel, [t_load_rem, t_load_r_slice], self.block_3[0], attrs=attrs_broadcast)

        #store
        k_store, _ = sch.store_pattern(t_add, self.tensor_out_list[0].addr, o_info)
        if B % max_sz != 0:
            k_store_rem, _ = sch.store_pattern(t_add_rem, self.tensor_out_list[0].addr + tcm_addr_offset, o_info_rem)

        #sync
        k_load_r.set_sbarrier([14])
        k_load_l.set_wbarrier([14])
        k_load_l.set_sbarrier([1])
        k_add.set_wbarrier([1])
        k_add.set_sbarrier([2])
        k_store.set_wbarrier([2])
        k_store.set_sbarrier([14])

        if B % max_sz:
            k_load_rem.set_wbarrier([14])
            k_load_rem.set_sbarrier([1])
            k_add_rem.set_wbarrier([1])
            k_add_rem.set_sbarrier([2])
            k_store_rem.set_wbarrier([2])
            k_store_rem.set_sbarrier([14])

        if B > max_sz:
            self.job.set_addr_generator(t_in_l_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
        self.job._fn(k_load_r)
        self.job._fn(k_load_l)
        self.job._fn(k_add)
        self.job._fn(k_store)

        if B % max_sz != 0:
            self.job._fn(k_load_rem)
            self.job._fn(k_add_rem)
            self.job._fn(k_store_rem)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set([15])

        return self.job

    def broadcast_for_oneaxis(self):
        self.init_l2_1()
        sch = VecSchedule()
        i = Var('i', dtype=SHType.int32)
        ele_bytes = self.tensor_in_list[0].ele_bytes
        shape = self.tensor_in_list[0].shape
        shape_1 = self.tensor_in_list[1].shape
        if len(shape) == 2 or (len(shape) == 3 and shape[0] == 1):
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(shape[1], shape[2]))
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(shape_1[1], shape_1[2]))
            return self.broadcast_for_oneaxis_2d(sch)
        else:
            C1, B, C2 = shape
        b = self.tensor_in_list[1].shape[-2]
        assert C1 * C2 * ele_bytes <= L2.L2_SIZE // 2 and C2 * ele_bytes <= L2.L2_SIZE // 4, "unsupport broadcast shape"
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, C1, B, C2))
        self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(1, C1, b, C2))
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)

        #load L
        t_in_l, t_in_l_addr_gen = sch.tilling(self.tensor_in_list[0], 1, 1)
        l_s_info_l = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_l_addr_gen)
        k_load_l, t_load_l = sch.load_pattern(t_in_l, self.block_0[0], l_s_info_l)

        #load R
        l_s_info_r = SplitInfo(LayoutKind.ELEMENT_WISE)
        k_load_r, t_load_r = sch.load_pattern(self.tensor_in_list[1], self.block_1[0], l_s_info_r, {'rdma_mode': 'broadcast'})

        #add
        addr_offset = t_load_r.addr + b * C2 * ele_bytes * i

        shape_slice = (1, 1, 1, C2)
        t_load_r_slice = t_load_r.clone(shape=shape_slice, addr=addr_offset)

        attrs_broadcast = {} if B == 4 and C2 != 16 else {'broadcast': 'n'}
        k_add, t_add = sch.compute(AddKernel, [t_load_l, t_load_r_slice], self.block_3[0], attrs=attrs_broadcast)

        #store
        t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 1, 1)
        s_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, tcm_region=self.tensor_out_list[0].tcm_region)
        k_store, _ = sch.store_pattern(t_add, self.tensor_out_list[0].addr, s_s_info)

        #sync
        k_load_r.set_sbarrier([14])
        k_load_l.set_wbarrier([14])
        k_load_l.set_sbarrier([1])
        k_add.set_wbarrier([1])
        k_add.set_sbarrier([2])
        k_store.set_wbarrier([2])
        k_store.set_sbarrier([14])

        self.job.set_addr_generator(t_in_l_addr_gen)
        self.job.set_addr_generator(t_out_addr_gen)

        self.job._fn(k_load_r)
        with self.job._for(i, 0, i < C1, 1):
            self.job._fn(k_load_l)
            self.job._fn(k_add)
            self.job._fn(k_store)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set([15])

        return self.job

    def lower(self):
        self.tile_split()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        sch = VecSchedule()
        self.shape_norm()  # merge shape.
        if self.is_broadcast():
            if self.check_shape_diff():
                return self.broadcast_for_oneaxis()
            else:
                return self.broadcast()
        else:
            ...
        m, tile_axis, n = self.tensor_in_list[0].shape
        tilling_sz = 320  # tilling this size for static.
        # tile_axis * n // tilling_sz // 4
        tilling_time = n // tilling_sz
        # schedule inner loop
        _l_shape = (m, tile_axis, tilling_sz)
        in0_width = self.tensor_in_list[0].ele_bytes
        in1_width = self.tensor_in_list[1].ele_bytes
        out_width = self.tensor_out_list[0].ele_bytes
        _core_map = ParallelDataMap(1, 4, tile_id_list=[i for i in range(4)])
        l_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [tilling_time], [tilling_sz * in0_width * 4])
        r_addr_gen = AddrGenerator(EngineName.rdma, 1, self.tensor_in_list[1].addr, 1, [tilling_time], [tilling_sz * in1_width * 4])
        p1_src_l = self.tensor_in_list[0].clone(shape=_l_shape, addr=0, addr_generator=l_addr_gen, core_map=_core_map)
        p1_src_r = self.tensor_in_list[1].clone(shape=_l_shape, addr=0, addr_generator=r_addr_gen, core_map=_core_map)

        k_load_p1_l, t_load_p1_l = sch.load(p1_src_l, 0, 4, 1)
        k_load_p1_r, t_load_p1_r = sch.load(p1_src_r, L2.L2_GROUP_SIZE * 2, 4, 1)
        k_add, t_add = sch.compute(AddKernel, [t_load_p1_l.clone(strides=None), t_load_p1_r.clone(strides=None)],
                                   L2.L2_GROUP_SIZE * 4,
                                   dst_dtype=self.tensor_out_list[0].dtype)

        o_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, [tilling_time], [tilling_sz * out_width * 4])
        t_tcm_o = self.tensor_out_list[0].clone(shape=_l_shape, addr=0, addr_generator=o_addr_gen)

        k_store, _ = sch.store(t_tcm_o, L2.L2_GROUP_SIZE * 4, 4, 1)
        # shedule outer loop
        _rem0_shape = (m, 1, (tile_axis * (n % tilling_sz) * in0_width + 127) // 128 * 128 // in0_width)
        _rem1_shape = (m, 1, (tile_axis * (n % tilling_sz) * in1_width + 127) // 128 * 128 // in1_width)
        _o_rem_shape = (m, 1, (tile_axis * (n % tilling_sz) * out_width + 127) // 128 * 128 // out_width)
        # (tile_axis * (n % tilling_sz) * width + 127) // 128 * 128 // width
        in0_addr_offset = tilling_time * tilling_sz * 4 * in0_width
        in1_addr_offset = tilling_time * tilling_sz * 4 * in1_width
        o_addr_offset = tilling_time * tilling_sz * 4 * out_width
        _rem_core_map = ParallelDataMap(1, 1, [0])
        p2_src_l = self.tensor_in_list[0].clone(shape=_rem0_shape, addr=self.tensor_in_list[0].addr + in0_addr_offset, core_map=_rem_core_map)
        p2_src_r = self.tensor_in_list[1].clone(shape=_rem1_shape, addr=self.tensor_in_list[1].addr + in1_addr_offset, core_map=_rem_core_map)

        k_load_p2_l, t_load_p2_l = sch.load(p2_src_l, 0)
        k_load_p2_r, t_load_p2_r = sch.load(p2_src_r, L2.L2_GROUP_SIZE * 2)
        k_add_p2, t_add_p2 = sch.compute(AddKernel,
                                         [t_load_p2_l.clone(strides=None), t_load_p2_r.clone(strides=None)],
                                         L2.L2_GROUP_SIZE * 4,
                                         dst_dtype=self.tensor_out_list[0].dtype)
        t_tcm_o_p2 = self.tensor_out_list[0].clone(shape=_o_rem_shape, addr=self.tensor_out_list[0].addr + o_addr_offset)
        k_store_p2, _ = sch.store(t_tcm_o_p2, L2.L2_GROUP_SIZE * 4)
        # sync
        sync_begin = SyncKernel('begin')
        sync_begin.construct([], [], {})
        sync_begin.set_sbarrier([15])

        for i, k in enumerate([k_load_p1_l, k_load_p1_r, k_add, k_store]):
            k.set_wbarrier([i + 1])
            k.set_sbarrier([i + 2])

        k_load_p1_l.set_wbarrier([15])
        k_store.set_sbarrier([15])

        sync_end = SyncKernel('end')
        sync_end.construct([], [], {})
        sync_end.set_wbarrier(k_store.sbarrier)
        sync_end.set_sbarrier([1])
        # sync for loop outer
        for i, k in enumerate([k_load_p2_l, k_load_p2_r, k_add_p2, k_store_p2]):
            k.set_wbarrier([i + 1])
            k.set_sbarrier([i + 2])

        k_load_p2_l.set_wbarrier([15])
        k_store_p2.set_sbarrier(self.sbarrier)
        # lower
        i = Var('i', dtype=SHType.int32)
        self.job.set_addr_generator(l_addr_gen)
        self.job.set_addr_generator(r_addr_gen)
        self.job.set_addr_generator(o_addr_gen)
        self.job._fn(sync_begin)

        with self.job._for(i, 0, i < tilling_time, 1):
            self.job._fn(k_load_p1_l)
            self.job._fn(k_load_p1_r)
            self.job._fn(k_add)
            self.job._fn(k_store)

        if self.tensor_in_list[0].is_dynamic_shape():
            with self.job._if(n % tilling_sz != 0):
                self.job._fn(k_load_p2_l)
                self.job._fn(k_load_p2_r)
                self.job._fn(k_add_p2)
                self.job._fn(k_store_p2)
        else:
            if n % tilling_sz != 0:
                self.job._fn(k_load_p2_l)
                self.job._fn(k_load_p2_r)
                self.job._fn(k_add_p2)
                self.job._fn(k_store_p2)

        return self.job

    def backward(self):
        # self.tile_split()
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_out_list[0]
        t3 = self.tensor_out_list[1]

        shape1 = t1.shape[1]
        shape2 = t1.shape[2]
        shape3 = t1.shape[3]

        t1_tile = t1.clone(name='t1_tile', shape=(shape1, shape2, shape3))
        t2_tile = t2.clone(name='t2_tile', shape=(shape1, shape2, shape3))
        t3_tile = t3.clone(name='t3_tile', shape=(shape1, shape2, shape3))

        t1_l2 = t1.clone(name='t1_l2', shape=(shape1, shape2), core_map=ParallelDataMap(0, 1, [0]), loc=BufferType.L2, addr=0, strides=None)

        job = SHJob()

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([t1_tile], [(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        k_store_data = KlWDMA('store_data_t2')
        k_store_data.construct([t1_l2.clone()], [t2_tile], {})
        k_store_data.set_wbarrier([1])
        k_store_data.set_sbarrier([2])
        job._fn(k_store_data)

        k_store_data = KlWDMA('store_data_t3')
        k_store_data.construct([t1_l2.clone()], [t3_tile], {})
        k_store_data.set_wbarrier([2])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job



class AddTask(VVVTask):
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)
        self.attrs["vvv_op"] = "Add"

    def lower(self):
        return super().lower()
