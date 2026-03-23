from AGOPS.operator_compiler.task.vector.normalization import Normalization
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind, GatherMode
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
import numpy as np
from AGOPS.utility import VectorAttrs, L2, AddrGenerator, EngineName, SHTensor, Var, SHType, ParallelDataMap
from AGOPS.operator_compiler.kernel import (ReduceSumKernel, MulsKernel, KVarClearDirtyData, SubKernel, RMSPowReduceKernel, RMSMulsAddsRsqrtKernel,
                                            AddsKernel, SubsKernel, RsqrtKernel, MulKernel, SubPowReduce, SyncKernel, AddKernel, SubMulKernel,
                                            NormMulAddKernel)


class GroupNormTask(Normalization):

    class GroupNormStruct():

        def __init__(self) -> None:
            self.load = []
            self.load_remainder = []
            self.load_weight_bias = []
            self.mean_reduce = []
            self.mean_remainder_reduce = []
            self.mean_reduce_all = []
            self.mean = []
            self.var_sum = []
            self.var_global_sum = []
            self.var_mean = []
            self.var = []
            self.norm = []
            self.mul_add = []
            self.store = []
            self.remainder_norm = []
            self.remainder_mul_add = []
            self.remainder_store = []
            self.sync_for_begine = []

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.error_head = '[vec][GroupNorm]::'
        self.main_struct: GroupNormTask.GroupNormStruct = None
        self.addr_gen_list = []

    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE]
        self.block_1 = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]

    def alloc_barrier(self):
        sync_for_loop_1 = SyncKernel(f'sync_for_loop')
        sync_for_loop_1.construct([], [], {})
        sync_for_loop_1.set_wbarrier(self.wbarrier)
        sync_for_loop_1.set_sbarrier([2])
        self.main_struct.sync_for_begine.append(sync_for_loop_1)

        G, B, H, GC, W, C16 = self.tensor_in_list[0].shape
        max_h = min(L2.L2_GROUP_SIZE * 4 // (GC // 2 * W * C16 * self.tensor_in_list[0].ele_bytes), H)
        self.main_struct.load_weight_bias[0].set_sbarrier([13])
        self.main_struct.load_weight_bias[1].set_sbarrier([14])

        self.main_struct.load[0].set_wbarrier([2])
        self.main_struct.load[0].set_sbarrier([1])

        self.main_struct.mean_reduce[0].set_wbarrier([1])
        self.main_struct.mean_reduce[0].set_sbarrier([2])
        if H % max_h != 0:  # tile H has remainder.
            self.main_struct.load_remainder[0].set_wbarrier([2])
            self.main_struct.load_remainder[0].set_sbarrier([3])
            self.main_struct.mean_reduce_all[0].set_wbarrier([3])
        else:
            self.main_struct.mean_reduce_all[0].set_wbarrier([2])

        self.main_struct.mean_reduce_all[0].set_sbarrier([4])
        self.main_struct.mean[0].set_wbarrier([4])
        self.main_struct.mean[0].set_sbarrier([5])

        if H // max_h == 1:  # no need tile.
            self.main_struct.var_sum[0].set_wbarrier([5])
            self.main_struct.var_sum[0].set_sbarrier([6])
        else:  # need tile.
            self.main_struct.load[1].set_wbarrier([5])
            self.main_struct.load[1].set_sbarrier([6])
            self.main_struct.var_sum[0].set_wbarrier([6])
            self.main_struct.var_sum[0].set_sbarrier([5])

        if H % max_h != 0:  # need tile and has
            self.main_struct.load_remainder[1].set_wbarrier([5])
            self.main_struct.load_remainder[1].set_sbarrier([6])
            self.main_struct.mean_remainder_reduce[1].set_wbarrier([6])
            self.main_struct.mean_remainder_reduce[1].set_sbarrier([5])

        if H // max_h == 1:  # no need tile.
            self.main_struct.var_global_sum[0].set_wbarrier([6])
        else:  # need tile.
            self.main_struct.var_global_sum[0].set_wbarrier([5])

        self.main_struct.var_global_sum[0].set_sbarrier([7])
        self.main_struct.var[0].set_wbarrier([7, 13, 14])  # 12, 13 for wait load weight bias.
        self.main_struct.var[0].set_sbarrier([8])

        if H // max_h != 1:  # need tile.
            self.main_struct.load[2].set_wbarrier([8])
            self.main_struct.load[2].set_sbarrier([9])
            for i, _ in enumerate(self.main_struct.store):
                self.main_struct.norm[i].set_wbarrier([(i + 9) % 14])
                self.main_struct.norm[i].set_sbarrier([(i + 10) % 14])

                self.main_struct.mul_add[i].set_wbarrier([(i + 10) % 14])
                self.main_struct.mul_add[i].set_sbarrier([(i + 11) % 14])

                self.main_struct.store[i].set_wbarrier([(i + 11) % 14])
                self.main_struct.store[i].set_sbarrier([(i + 9) % 14])
        else:
            for i, _ in enumerate(self.main_struct.store):
                self.main_struct.norm[i].set_wbarrier([(i * 3 + 8) % 12])
                self.main_struct.norm[i].set_sbarrier([(i * 3 + 9) % 12])

                self.main_struct.mul_add[i].set_wbarrier([(i * 3 + 9) % 12])
                self.main_struct.mul_add[i].set_sbarrier([(i * 3 + 10) % 12])

                self.main_struct.store[i].set_wbarrier([(i * 3 + 10) % 12])
                self.main_struct.store[i].set_sbarrier([(i * 3 + 11) % 12, 15])

                # if (i * 3 + 10) % 14 == 0:
                #     self.main_struct.store[i].set_sbarrier([(i * 3 + 11) % 14, 15])
                # else:
                #     self.main_struct.store[i].set_sbarrier([(i * 3 + 11) % 14])

        sync_for_loop_end = SyncKernel(f'sync_for_loop')
        sync_for_loop_end.construct([], [], {})
        sync_for_loop_end.set_wbarrier([self.main_struct.store[-1].sbarrier[0]])
        sync_for_loop_end.set_sbarrier([2, 14, 13])
        self.main_struct.sync_for_begine.append(sync_for_loop_end)

        sync_for_op_end = SyncKernel(f'sync_for_op_end')
        sync_for_op_end.construct([], [], {})
        sync_for_op_end.set_wbarrier([2, 14, 13])
        sync_for_op_end.set_sbarrier([15])
        self.main_struct.sync_for_begine.append(sync_for_op_end)

    def schedule(self, iter_j, iter_i):
        self.alloc_l2()
        self.main_struct = self.__core__(True, iter_j, iter_i)
        self.alloc_barrier()

    def __core__(self, inner_or_outer: bool, iter_j, iter_i):

        def load(addr_gen_id):
            max_h = min(L2.L2_GROUP_SIZE * 4 // (C2 * W * C16 * self.tensor_in_list[0].ele_bytes), H)
            _ele_bytes = self.tensor_in_list[0].ele_bytes

            addr_gen = AddrGenerator(
                EngineName.rdma,
                addr_gen_id,
                tensor_list[0].addr,
                1,
                [H // max_h, G1],  # len
                [max_h * GC * W * C16 * _ele_bytes, C2 * W * C16 * _ele_bytes])  # stride

            self.addr_gen_list.append(addr_gen)
            _src_strides = [[C2 * W * C16 * _ele_bytes // 128, max_h, B, 1],
                            [1, GC * W * C16 * _ele_bytes // 128, H * GC * W * C16 * _ele_bytes // 128, 0]]
            src = tensor_list[0].clone(shape=(B, max_h, C2, W, C16), addr_generator=addr_gen, addr=0, strides=_src_strides)

            k_load, t_input_l2 = sch.load(src, 0, tensor_list[0].shape[1], 0)
            return k_load, t_input_l2

        # G -> tile
        # B -> core
        # tile h.
        sch = VecSchedule()
        cur_struct = GroupNormTask.GroupNormStruct()
        addr_gen_id = 0
        G, B, H, GC, W, C16 = self.tensor_in_list[0].shape
        G1 = 2
        C2 = GC // G1

        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])

        c_num = self.attrs[VectorAttrs.num_channels]
        g_num = self.attrs[VectorAttrs.num_groups]
        eps = self.attrs[VectorAttrs.eps]

        tensor_list = self.tile_parallel()
        _ele_bytes = tensor_list[0].ele_bytes
        _scalar_tensor = tensor_list[-1].clone('mean', scalar=1 / (c_num // g_num * H * W))
        _eps_tensor = tensor_list[-1].clone('eps', scalar=eps)

        max_h = min(L2.L2_GROUP_SIZE * 4 // (C2 * W * C16 * self.tensor_in_list[0].ele_bytes), H)
        k_load, t_input_l2 = load(addr_gen_id)  # (G, B, H, GC, W, C16) -> (G, B, G2, H, C, W, C16)
        addr_gen_id += 1

        cur_struct.load.append(k_load)
        # reduce sum (G, B, G2, H, C, W, C16) -> (G, B, G2, 1)
        _mean_reduce_src = t_input_l2.clone(shape=(t_input_l2.shape[0], 1, int(np.prod(t_input_l2.shape[1:]))), strides=None, core_map=all_core_map)

        k_mean_reduce, t_mean_reduce = sch.reduce(ReduceSumKernel, _mean_reduce_src, self.block_3[1] + iter_j * 128)
        cur_struct.mean_reduce.append(k_mean_reduce)

        if H % max_h != 0:  # if H has remainder after tile.
            _src_strides = [[C2 * W * C16 * _ele_bytes // 128, H % max_h, 1, 1], [1, GC * W * C16 * _ele_bytes // 128, 0, 0]]
            _remainder_src_addr = tensor_list[0].addr + (H - H % max_h) * GC * W * C16 * _ele_bytes + \
                                  iter_i * C2 * W * C16 * _ele_bytes
            src = tensor_list[0].clone(shape=(B, H % max_h, C2, W, C16), addr=_remainder_src_addr, strides=_src_strides)

            k_load_remainder, t_load_remainder = sch.load(src, 0, 4, 0)
            cur_struct.load_remainder.extend([k_load_remainder])
            # reduce sum remainder h.
            _remainder_reduce_src = t_input_l2.clone(shape=(B, 1, np.prod(t_load_remainder.shape[1:])), strides=None, core_map=all_core_map)

            k_redcue_remainder, t_reduce_remainder = sch.reduce(ReduceSumKernel, _remainder_reduce_src, self.block_3[1] + H // max_h * 128)
            cur_struct.mean_remainder_reduce.append(k_redcue_remainder)

        # reduce sum all h tilling partial sum.
        t_mean_all_reduce = t_mean_reduce.clone(shape=(B, (H + min(max_h, H) - 1) // min(max_h, H), 128 // _ele_bytes), addr=self.block_3[1])

        k_mean_reduce_all, t_mean_reduce_all = sch.reduce(ReduceSumKernel, t_mean_all_reduce, self.block_3[0], attrs={'axis': -1})
        cur_struct.mean_reduce_all.append(k_mean_reduce_all)

        # reduce mean. save to block 3.5
        k_mean, t_mean = sch.compute(MulsKernel, [t_mean_reduce_all, _scalar_tensor], self.block_3[1])  # mean
        cur_struct.mean.append(k_mean)

        # load input when h need tile
        k_var_load, t_var_load = load(addr_gen_id)
        addr_gen_id += 1

        cur_struct.load.append(k_var_load)
        # sub pow reduce
        _var_sum_src = t_var_load.clone(strides=None, shape=(t_input_l2.shape[0], 1, int(np.prod(t_input_l2.shape[1:]))), core_map=all_core_map)

        k_var_sum, t_var_sum = sch.reduce(SubPowReduce, [_var_sum_src, t_mean], self.block_3[0] + iter_j * 128)
        cur_struct.var_sum.append(k_var_sum)

        # if H has remainder after tile.
        if H % max_h != 0:
            _src_strides = [[C2 * W * C16 * _ele_bytes // 128, H % max_h, 1, 1], [1, GC * W * C16 * _ele_bytes // 128, 0, 0]]
            _remainder_src_addr = tensor_list[0].addr + (H - H % max_h) * GC * W * C16 * _ele_bytes + \
                                  iter_i * C2 * W * C16 * _ele_bytes
            _src = tensor_list[0].clone(shape=(B, H % max_h, C2, W, C16), addr=_remainder_src_addr, strides=_src_strides)

            k_load_var_remainder, t_load_var_remainder = sch.load(_src, 0, 4, 0)
            cur_struct.load_remainder.append(k_load_var_remainder)

            _remainder_reduce_src = t_input_l2.clone(shape=(B, 1, np.prod(t_load_remainder.shape[1:])), strides=None, core_map=all_core_map)
            # reduce sum remainder.
            k_var_redcue_remainder, t_reduce_remainder = sch.reduce(ReduceSumKernel, _remainder_reduce_src, self.block_3[1] + H // max_h * 128)
            cur_struct.mean_remainder_reduce.append(k_var_redcue_remainder)

        t_var_all_reduce = t_var_sum.clone(shape=(B, (H + min(max_h, H) - 1) // min(max_h, H), 128 // _ele_bytes), addr=self.block_3[0])
        # reduce sum all var partial sum to block3.5 + 1 bank.
        k_var_reduce_all, t_var_reduce_all = sch.reduce(ReduceSumKernel, t_var_all_reduce, self.block_3[1] + 8 * 1024, attrs={'axis': -1})
        cur_struct.var_global_sum.append(k_var_reduce_all)
        # var add eps and rsqrt.
        k_var, t_var = sch.compute(RMSMulsAddsRsqrtKernel, [t_var_reduce_all, _scalar_tensor, _eps_tensor], self.block_3[0])
        cur_struct.var.append(k_var)
        # load weight and load bias.
        _weight = tensor_list[1].clone(shape=(1, (GC * C16 + 127) // 128 * 128))  # C2, C16 -> C2, 128
        _bias = tensor_list[2].clone(shape=(1, (GC * C16 + 127) // 128 * 128))
        k_load_weight, t_load_weight = sch.load(_weight, self.block_3[0] + 8 * 1024, attrs={"rdma_mode": "broadcast"})
        k_load_bias, t_load_bias = sch.load(_bias, self.block_3[0] + 2 * 8 * 1024, attrs={"rdma_mode": "broadcast"})
        cur_struct.load_weight_bias.extend([k_load_weight, k_load_bias])
        # load input when h need load.
        k_res_load, t_res_load = load(addr_gen_id)
        addr_gen_id += 1

        cur_struct.load.append(k_res_load)
        # mul rsqrt(var) mul weight add bias.
        max_h_group = min(L2.L2_GROUP_SIZE // (C2 * W * C16 * _ele_bytes), H)
        if max_h % max_h_group != 0:
            x = (max_h + max_h_group - 1) // max_h_group
            max_h_group = max_h // x
        for i in range((max_h + max_h_group - 1) // max_h_group):  # tile h at l2.
            for j in range(max_h_group):
                for k in range(C2):
                    single_input = t_input_l2.clone(shape=(B, 1, 1, 1, W, C16),
                                                    addr=i * max_h_group * C2 * W * C16 * _ele_bytes + j * C2 * W * C16 * _ele_bytes +
                                                    k * W * C16 * _ele_bytes,
                                                    strides=None)
                    _const_addr_offset = iter_i * C2 * C16 * _ele_bytes + k * C16 * _ele_bytes
                    t_weight_c2_tile = t_load_weight.clone(shape=(1, C16),
                                                           strides=None,
                                                           addr=t_load_weight.addr + iter_i * C2 * C16 * _ele_bytes + k * C16 * _ele_bytes)

                    # addr=t_load_weight.addr + _const_addr_offset)

                    t_bias_c2_tile = t_load_bias.clone(shape=(1, C16),
                                                       strides=None,
                                                       addr=t_load_bias.addr + iter_i * C2 * C16 * _ele_bytes + k * C16 * _ele_bytes)

                    # addr=t_load_bias.addr + _const_addr_offset)
                    k_norm, t_norm = sch.compute(SubMulKernel, [single_input, t_mean, t_var], self.block_2[0])
                    k_mul_add, t_mul_add = sch.compute(NormMulAddKernel, [t_norm, t_weight_c2_tile, t_bias_c2_tile], self.block_2[1])
                    _store_addr = tensor_list[-1].addr + k * W * C16 * _ele_bytes + \
                                  iter_i * C2 * W * C16 * _ele_bytes + \
                                  (iter_j * max_h + i * max_h_group + j) * GC * W * C16 * _ele_bytes

                    t_store_tcm = tensor_list[-1].clone(shape=(B, W, C16), addr=_store_addr)
                    _t_store_strides = [[W * C16 * _ele_bytes // 128, B, 1, 1], [1, H * GC * W * C16 * _ele_bytes // 128, 0, 0]]

                    k_store, t_store = sch.store(t_store_tcm, t_mul_add.addr, 4, 0, dst_strides=_t_store_strides)
                    cur_struct.norm.append(k_norm)
                    cur_struct.mul_add.append(k_mul_add)
                    cur_struct.store.append(k_store)

        # h has remainder.
        _src_strides = [[C2 * W * C16 * _ele_bytes // 128, H % max_h, 1, 1], [1, GC * W * C16 * _ele_bytes // 128, 0, 0]]

        _remainder_src_addr = tensor_list[0].addr + (H - H % max_h) * GC * W * C16 * _ele_bytes + \
                              iter_i * C2 * W * C16 * _ele_bytes

        src = tensor_list[0].clone(shape=(B, H % max_h, C2, W, C16), addr=_remainder_src_addr, strides=_src_strides)

        k_load_remainder, t_load_remainder = sch.load(src, 0, 4, 0)
        cur_struct.load_remainder.append(k_load_remainder)
        # remainder mul rsqrt(var) mul weight add bias.
        remainder_h = H % max_h
        remainder_max_h_group = min(remainder_h, max_h_group)
        if remainder_h != 0:
            for i in range((remainder_h + remainder_max_h_group - 1) // remainder_max_h_group):  # tile h at l2.
                for j in range(remainder_max_h_group):  # tile each h at l2.
                    for k in range(C2):
                        single_input = t_input_l2.clone(shape=(B, 1, 1, 1, W, C16),
                                                        addr=i * remainder_max_h_group * C2 * W * C16 * _ele_bytes + j * C2 * W * C16 * _ele_bytes +
                                                        k * W * C16 * _ele_bytes)

                        _const_addr_offset = iter_i * C2 * C16 * _ele_bytes + k * C16 * _ele_bytes
                        t_weight_c2_tile = t_load_weight.clone(shape=(1, C16), strides=None, addr=t_load_weight.addr + _const_addr_offset)

                        t_bias_c2_tile = t_load_bias.clone(shape=(1, C16), strides=None, addr=t_load_bias.addr + _const_addr_offset)

                        k_norm, t_norm = sch.compute(SubMulKernel, [single_input, t_mean, t_var], self.block_2[0])
                        k_mul_add, t_mul_add = sch.compute(NormMulAddKernel, [t_norm, t_weight_c2_tile, t_bias_c2_tile], self.block_2[1])
                        _store_addr = tensor_list[-1].addr + k * W * C16 * _ele_bytes + \
                                      iter_i * C2 * W * C16 * _ele_bytes + \
                                      (iter_j * max_h + i * remainder_max_h_group + j) * GC * W * C16 * _ele_bytes

                        t_store_tcm = tensor_list[-1].clone(shape=(B, W, C16), addr=_store_addr)

                        _t_store_strides = [[W * C16 * _ele_bytes // 128, B, 1, 1], [1, H * GC * W * C16 * _ele_bytes // 128, 0, 0]]

                        k_store, t_store = sch.store(t_store_tcm, t_mul_add.addr, 4, 0, dst_strides=_t_store_strides)
                        cur_struct.remainder_norm.append(k_norm)
                        cur_struct.remainder_mul_add.append(k_mul_add)
                        cur_struct.remainder_store.append(k_store)

        return cur_struct

    def __core_forG16__(self, inner_or_outer: bool, lid: int):

        def load():
            input_splited = sch.split(tensor_list[0], 1, [4])
            if inner_or_outer:  # inner
                tilling_num = min(1, len(input_splited) - 1)
                addr_gen = AddrGenerator(
                    EngineName.rdma,
                    0,
                    input_splited[0].addr,
                    1,
                    [tilling_num],  # len
                    [input_splited[0].size])  # stride

                input_splited[0] = input_splited[0].clone(addr_generator=addr_gen, addr=0)
                k_load, t_input_l2 = sch.load(input_splited[0], 0, tensor_list[0].shape[1], 1)
            else:
                ...

            return k_load, t_input_l2

        def store():
            ...

        sch = VecSchedule()
        cur_struct = GroupNormTask.GroupNormStruct()
        GC, B, H, C1, W, G16 = self.tensor_in_list[0].shape
        tensor_list = self.tile_parallel()
        k_load, t_input_l2 = load()
        cur_struct.load.extend([k_load])

        _reduce_src = t_input_l2.clone(shape=(H * C1 * W, G16))
        k_reduce, t_reduce = sch.reduce(ReduceSumKernel, _reduce_src, self.block_1[0], attrs={"axis": -2})

        _attrs = {'__dst_id__': 10}
        _shape = (1, self.up_align_128B(G16 * self.tensor_in_list[0].ele_bytes) // self.tensor_in_list[0].ele_bytes)
        _addr = self.block_2[0] + lid % 10 * ((G16 * self.tensor_in_list[0].ele_bytes + 127) // 128 * 128)
        _strides = [[_shape[-1] * self.tensor_in_list[0].ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 4]]
        _noc_src = t_reduce.clone(shape=_shape, strides=_strides)
        k_gather_p1, t_gather_p1 = sch.noc_write(_noc_src, _addr, NocKind.noc_gather)
        k_gather_p2, t_gather_p2 = sch.noc_write(_noc_src, _addr, NocKind.noc_gather, attrs=_attrs)
        cur_struct.gather_mean_redcue.extend([k_gather_p1, k_gather_p2])

        _strides = [[G16 * self.tensor_in_list[0].ele_bytes // 16, 10, 1, 1], [1, _shape[-1] * self.tensor_in_list[0].ele_bytes // 16]]

        t_depad_src = t_gather_p1.clone(shape=(10, G16), addr=self.block_2[0], strides=_strides)
        t_depad_res = t_depad_src.clone(addr=self.block_3[0], strides=None)
        k_depad_p1 = sch.dlt(t_depad_src, t_depad_res)
        k_depad_p2 = sch.dlt(t_depad_src, t_depad_res)
        cur_struct.depad.extend([k_depad_p1, k_depad_p2])

        k_reduce_tile_p1, t_redcue_tile = sch.reduce(ReduceSumKernel, t_depad_res, self.block_3, attrs={"axis": -2})
        k_reduce_tile_p2, t_redcue_tile = sch.reduce(ReduceSumKernel, t_depad_res, self.block_3, attrs={"axis": -2})
        cur_struct.reduce_tile.extend([k_reduce_tile_p1, k_reduce_tile_p2])

        k_noc_move, t_noc_move = [], []
        for j in range(2):
            for i in range(10):
                k_move, t_move = sch.noc_write(t_redcue_tile, self.block_3[0], NocKind.noc_move, attrs={"__dst_id__": i})
                k_noc_move.append(k_move)
                t_noc_move.append(t_move)

        cur_struct.noc_move_mean.extend(t_noc_move)

        _scalar_tensor = tensor_list[-1].clone('mean', scalar=1 / (H * W * C1 * 10))
        k_mul, t_mul = sch.compute(MulsKernel, [t_noc_move[0], _scalar_tensor], self.block_2[0])
        cur_struct.mean.extend([k_mul])

        k_sub, t_sub = sch.compute(SubKernel, [_reduce_src, t_mul], self.block_3[0])
        cur_struct.sub.extend([k_sub])

        sch.compute()
        k_pow_redcue, t_pow_reduce = sch.compute(RMSPowReduceKernel, [t_sub], self.block_2, attrs={"axis": -2})
        cur_struct.pow_reduce.extend([k_pow_redcue])

        k_gather_p1, t_gahter_p1 = sch.noc_write(t_reduce, self.block_2[0], NocKind.noc_gather)
        k_gather_p2, t_gahter_p2 = sch.noc_write(t_reduce, self.block_2[0], NocKind.noc_gather)
        # TODO Depad
        t_depad_res = None
        k_depad, t_depad = sch.dlt(t_gahter_p1, t_depad_res)
        k_depad, t_depad = sch.dlt(t_gahter_p1, t_depad_res)
        # TODO ReduceSum
        k_reduce_tile, t_redcue_tile = sch.reduce(ReduceSumKernel, t_depad, self.block_3)
        k_reduce_tile, t_redcue_tile = sch.reduce(ReduceSumKernel, t_depad, self.block_3)

        k_noc_move, t_noc_move = [], []
        for i in range(10):
            k_move, t_move = sch.noc_write(k_reduce_tile, self.block_1[0], NocKind.noc_move)
            k_noc_move.append(k_move)
            t_noc_move.append(t_move)

        k_mul, t_mul = sch.compute(MulsKernel, [t_noc_move[0], _scalar_tensor], self.block_2)
        _scalar_tensor = SHTensor()
        k_add, t_add = sch.compute(AddsKernel, [t_mul, _scalar_tensor], self.block_0)
        k_rsqrt, t_rsqrt = sch.compute(RsqrtKernel, [t_add], self.block_1)
        k_rsqrt, t_rsqrt = sch.compute(MulKernel, [t_add], self.block_1)
        # TODO Mul Weight.

    def old_lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        i = Var('i', dtype=SHType.int32)
        j = Var('j', dtype=SHType.int32)
        self.schedule(j, i)

        G, B, H, GC, W, C16 = self.tensor_in_list[0].shape
        max_h = min(L2.L2_GROUP_SIZE * 4 // (GC // 2 * W * C16 * self.tensor_in_list[0].ele_bytes), H)
        self.job._fn(self.main_struct.sync_for_begine[0])
        for addr_gen in self.addr_gen_list:
            self.job.set_addr_generator(addr_gen)

        # load weight load bias.
        self.job._fn(self.main_struct.load_weight_bias[0])
        self.job._fn(self.main_struct.load_weight_bias[1])
        with self.job._for(i, 0, i < 2, 1):  # tile G2
            with self.job._for(j, 0, j < H // max_h, 1):  # tile H
                self.job._fn(self.main_struct.load[0])
                self.job._fn(self.main_struct.mean_reduce[0])

            if H % max_h != 0:  # tile H has remainder.
                self.job._fn(self.main_struct.load_remainder[0])
                self.job._fn(self.main_struct.mean_remainder_reduce[0])

            self.job._fn(self.main_struct.mean_reduce_all[0])
            self.job._fn(self.main_struct.mean[0])

            with self.job._for(j, 0, j < H // max_h, 1):
                if H - max_h != 0:  # need tile h.
                    self.job._fn(self.main_struct.load[1])
                self.job._fn(self.main_struct.var_sum[0])

            if H % max_h != 0:  # tile H has remainder.
                self.job._fn(self.main_struct.load_remainder[1])
                self.job._fn(self.main_struct.mean_remainder_reduce[1])

            self.job._fn(self.main_struct.var_global_sum[0])
            self.job._fn(self.main_struct.var[0])

            with self.job._for(j, 0, j < H // max_h, 1):
                if H - max_h != 0:  # need tile h.
                    self.job._fn(self.main_struct.load[2])

                for i, _ in enumerate(self.main_struct.store):
                    self.job._fn(self.main_struct.norm[i])
                    self.job._fn(self.main_struct.mul_add[i])
                    self.job._fn(self.main_struct.store[i])
                    # if (i * 3 + 10) % 14 == 0:
                    self.job.scalar_wait(False, [15])

            self.job._fn(self.main_struct.sync_for_begine[1])
            # self.job.scalar_wait(False, [15])

        self.job._fn(self.main_struct.sync_for_begine[2])
        # if H % max_h != 0:
        #     with self.job._if(H % max_h != 0):
        #         self.job._fn(self.main_struct.load_remainder[2])
        #         for i, _ in enumerate(self.main_struct.remainder_store):
        #             self.job._fn(self.main_struct.remainder_norm[i])
        #             self.job._fn(self.main_struct.remainder_mul_add[i])
        #             self.job._fn(self.main_struct.remainder_store[i])

        return self.job


    def shape_norm(self):
        sch = VecSchedule()
        self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], (1, *self.tensor_in_list[0].shape[1:]))
        self.tensor_in_list[1] = sch.reshape(self.tensor_in_list[1], (1, *self.tensor_in_list[1].shape[1:]))
        self.tensor_in_list[2] = sch.reshape(self.tensor_in_list[2], (1, *self.tensor_in_list[2].shape[1:]))
        self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], (1, *self.tensor_out_list[0].shape[1:]))

    def mmdit_lower(self):

        def load_trans():
            """ load trans reduce partly h"""
            s_in_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=self.tensor_in_list[0].shape[2])
            k_l_in, t_l_in = sch.load_pattern(t_in, self.block_0[0], s_in_info)

            if padded_per_group < 16:
                t_l_in = sch.reshape(t_l_in, (max_h_per_core, w, G_per_tile, c16 // G_per_tile), 0)
                k_trans, t_trans = sch.trans(t_l_in, self.block_1[0], [2, 1, 0, 3])
            else:
                if c1 < G_per_tile:  # c1=1 but G_per_tile=2, use c1 instead
                    # Handle case where c1 < G_per_tile: keep H before W in layout
                    # Reshape to (H, c1, W, c16) then transpose to (c1, H, W, c16)
                    t_l_in = sch.reshape(t_l_in, (max_h_per_core, c1, w, c16), 0)
                    k_trans, t_trans = sch.trans(t_l_in, self.block_1[0], [1, 0, 2, 3])
                elif fuse_cg:  # channel data at batch axis.
                    c_with_g = t_l_in.shape[-3] // G_per_tile
                    t_l_in = sch.reshape(t_l_in, (max_h_per_core, G_per_tile, c_with_g * w, c16), 0)
                    k_trans, t_trans = sch.trans(t_l_in, self.block_1[0], [1, 0, 2, 3])
                else:
                    t_l_in = sch.reshape(t_l_in, (max_h_per_core, G_per_tile, w, c16), 0)
                    k_trans, t_trans = sch.trans(t_l_in, self.block_1[0], [1, 0, 2, 3])

            return [k_l_in, k_trans], t_trans

        # assert self.attrs[VectorAttrs.num_channels] <= 512, '[vec][GroupNorm]::nonsupport channel > 512, has reduce axis before w.'
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.alloc_l2()
        self.shape_norm()

        sch = VecSchedule()

        i = Var('i', dtype=SHType.int32)
        v_batch_idx = Var('batch_idx', dtype=SHType.int32)
        with_batch = 1 if VectorAttrs.with_batch in self.attrs else 0
        group_sz = self.attrs[VectorAttrs.num_groups]
        channel_per_G = self.attrs[VectorAttrs.num_channels] // group_sz
        c_valid = self.attrs[VectorAttrs.pergroup_valid_len] if VectorAttrs.pergroup_valid_len in self.attrs else 0
        c_valid = 0 if c_valid == channel_per_G else c_valid
        # Calculate padded_per_group (per-group pad后的每组通道数)
        pergroup_valid = c_valid if c_valid > 0 else channel_per_G
        padded_per_group = ((pergroup_valid + 7) // 8) * 8 if pergroup_valid < channel_per_G else channel_per_G
        G_per_tile = group_sz // 16  # alloc to 16 tile.
        tc, b, h, c1, w, c16 = self.tensor_in_list[0].shape
        fuse_cg = True if c1 > G_per_tile and channel_per_G > 16 else False
        # Use actual c1 when c1 < G_per_tile to avoid reshape mismatch
        actual_G_per_tile = min(G_per_tile, c1)
        # Determine the first dimension of load_trans output
        # - padded_per_group < 16: load_trans splits G_per_tile from c16
        # - padded_per_group >= 16: load_trans uses actual_G_per_tile
        if padded_per_group < 16:
            load_trans_G_dim = G_per_tile  # split from c16
        else:
            load_trans_G_dim = actual_G_per_tile  # use c1 or G_per_tile
        # use 2 group per core.
        max_h_per_core = min(1 * 4 * 32 * 1024 // (c1 * w * c16 * self.tensor_in_list[0].ele_bytes), h)
        import math
        _times = math.log(h, 2)
        assert _times.is_integer(), "[vec][GroupNorm]::tile axis can't divisible by 2."
        max_h_per_core = 2**int(math.log(max_h_per_core, 2))

        # tile H.
        t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_h_per_core)
        t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, max_h_per_core)
        batch_num = self.tensor_in_list[0].shape[self.attrs[VectorAttrs.with_batch]] if with_batch else 1
        if with_batch:
            batch_axis = self.attrs[VectorAttrs.with_batch]  # attrs is 1 base
            # batch_num  = self.tensor_in_list[0].shape[batch_axis]
            in_width = self.tensor_in_list[0].ele_bytes
            out_width = self.tensor_out_list[0].ele_bytes
            _s = list(self.tensor_in_list[0].shape)
            _s[batch_axis] = 1
            _split_batch_shape = _s
            _t_in_s = list(t_in.shape)
            _t_in_s[batch_axis] = 1
            _split_batch_in_shape = _t_in_s
            _addr_stride = v_batch_idx * np.prod(self.tensor_in_list[0].shape[batch_axis + 1:])
            t_in_addr = self.tensor_in_list[0].addr + _addr_stride * in_width
            t_out_addr = self.tensor_out_list[0].addr + _addr_stride * out_width
            t_in_addr_gen.base_addr = t_in_addr
            t_out_addr_gen.base_addr = t_out_addr

            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=_split_batch_shape, addr=t_in_addr)
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=_split_batch_shape, addr=t_out_addr)
            t_in = t_in.clone(shape=_split_batch_in_shape)
            t_out = t_out.clone(shape=_split_batch_in_shape)

        o_in_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=self.tensor_out_list[0].shape[2])
        kl_l_trans, t_trans = load_trans()
        t_trans = sch.reshape(t_trans, (load_trans_G_dim, padded_per_group * w * max_h_per_core), 1)
        k_reduce_c_w, t_reduce_c_w = sch.reduce(ReduceSumKernel, t_trans, self.block_2[0] + i * sch.ceil(load_trans_G_dim), dst_dtype=SHType.fp32)
        t_reduce_c_w = sch.reshape(t_reduce_c_w, (4, t_reduce_c_w.num), 0)
        t_reduce_chw = t_reduce_c_w.clone(shape=(4, h // max_h_per_core, sch.ceil(load_trans_G_dim * 4) // 4), addr=self.block_2[0])

        t_reduce_chw = sch.c_map_remap(t_reduce_chw, 0, 4, [0, 1, 2, 3])
        assert h // max_h_per_core <= 256
        if h // max_h_per_core > 128:  # max m
            tl_reduce_chw = sch.split(t_reduce_chw, 1, 128)
            kl_reduce_h = []
            tl_reduce_h = []
            for id in range(h // max_h_per_core // 128):
                _addr = self.block_0[0] + id * 128
                k_reduce_h, t_reduce_h = sch.reduce(ReduceSumKernel, tl_reduce_chw[id], _addr, attrs={'axis': -2})
                kl_reduce_h.append(k_reduce_h)
                tl_reduce_h.append(t_reduce_h)
            t_reduce_h = sch.concat(tl_reduce_h, 1)
            k_reduce_all_h, t_reduce_h = sch.reduce(ReduceSumKernel, t_reduce_h, self.block_2[1], attrs={'axis': -2})
            kl_reduce_h.append(k_reduce_all_h)
        else:
            k_reduce_h, t_reduce_h = sch.reduce(ReduceSumKernel, t_reduce_chw, self.block_2[1], attrs={'axis': -2})
        kl_cp, t_all_h = sch.gather(t_reduce_h, self.block_2[1], GatherMode.GatherAllCore)
        k_global_sum, t_global_sum = sch.reduce(ReduceSumKernel, t_all_h, self.block_2[0], attrs={'axis': -2})
        k_broadcast_gsum, t_broadcast_gsum = sch.copy(t_global_sum, self.block_2[0], 0, 1, True)
        real_c_per_g = c_valid if c_valid else channel_per_G
        factor = self.tensor_out_list[0].clone(scalar=1 / (real_c_per_g * w * h))
        k_mean, t_mean = sch.compute(MulsKernel, [t_broadcast_gsum, factor], self.block_3[0])

        kl_l_trans_2, t_trans_2 = load_trans()
        t_trans_2 = sch.reshape(t_trans_2, (load_trans_G_dim, padded_per_group * w * max_h_per_core), 1)

        t_trans_2_split_g = sch.split(t_trans_2, 0, 1)
        if load_trans_G_dim > 1:
            t_trans_2_split_g[1] = t_trans_2_split_g[1].clone(addr=t_trans_2.addr + t_trans_2_split_g[1].size // 4)
        kl_sub_mean = []
        tl_sub_mean = []
        for id, t in enumerate(t_trans_2_split_g):
            _attrs = {'from_l1': 1, 'l1_sel': id}
            k_sub, t_sub = sch.compute(SubsKernel, [t, t_mean], self.block_0[0] + id * t.size // 4 * 2, dst_dtype=SHType.fp32, attrs=_attrs)

            kl_sub_mean.append(k_sub)
            tl_sub_mean.append(t_sub)

        t_sub = sch.concat(tl_sub_mean, 0, tl_sub_mean[0].addr)
        # k_sub, t_sub = sch.compute(SubKernel, [t_trans_2, t_mean], self.block_0[0], attrs={'broadcast': 'm_packed'})
        k_pow, t_pow = sch.compute(MulKernel, [t_sub, t_sub], self.block_1[0])

        k_reduce_c_w_2, t_reduce_c_w_2 = sch.reduce(ReduceSumKernel, t_pow, self.block_2[0] + i * sch.ceil(load_trans_G_dim), dst_dtype=SHType.fp32)

        t_reduce_chw_2 = t_reduce_c_w_2.clone(shape=t_reduce_chw.shape, addr=self.block_2[0])
        t_reduce_chw_2 = sch.c_map_remap(t_reduce_chw_2, 0, 4, [0, 1, 2, 3])

        if h // max_h_per_core > 128:
            tl_reduce_chw_2 = sch.split(t_reduce_chw_2, 1, 128)
            kl_reduce_h_2 = []
            tl_reduce_h_2 = []
            for id in range(h // max_h_per_core // 128):
                _addr = self.block_0[0] + id * 128
                k_reduce_h_2, t_reduce_h_2 = sch.reduce(ReduceSumKernel, tl_reduce_chw_2[id], _addr, attrs={'axis': -2})
                kl_reduce_h_2.append(k_reduce_h_2)
                tl_reduce_h_2.append(t_reduce_h_2)
            t_reduce_h_2 = sch.concat(tl_reduce_h_2, 1)
            k_reduce_all_h_2, t_reduce_h_2 = sch.reduce(ReduceSumKernel, t_reduce_h_2, self.block_2[1], attrs={'axis': -2})
            kl_reduce_h_2.append(k_reduce_all_h_2)
        else:
            k_reduce_h_2, t_reduce_h_2 = sch.reduce(ReduceSumKernel, t_reduce_chw_2, self.block_2[1], attrs={'axis': -2})
        kl_cp_2, t_all_h_2 = sch.gather(t_reduce_h_2, self.block_2[1], GatherMode.GatherAllCore)
        k_global_sum_2, t_global_sum_2 = sch.reduce(ReduceSumKernel, t_all_h_2, self.block_2[0], attrs={'axis': -2})
        k_broadcast_gsum_2, t_broadcast_gsum_2 = sch.copy(t_global_sum_2, self.block_2[0], 0, 1, True)
        if c_valid:
            k_clear, t_broadcast_gsum_2 = sch.compute(KVarClearDirtyData, [t_broadcast_gsum_2, t_mean],
                                                      self.block_0[0],
                                                      attrs={'dirty_num': h * w * (padded_per_group - c_valid) / 1})

        scalar = self.tensor_out_list[0].clone(scalar=self.attrs[VectorAttrs.eps])
        # TODO can remove dirty compute.
        k_var_mean, t_var_mean = sch.compute(MulsKernel, [t_broadcast_gsum_2, factor], self.block_2[1])
        k_add_eps, t_add_eps = sch.compute(AddsKernel, [t_var_mean, scalar], self.block_2[0])
        k_rsqrt, t_rsqrt = sch.compute(RsqrtKernel, [t_add_eps], self.block_3[1])
        t_rsqrt = sch.c_map_remap(t_rsqrt, 0)

        w_b_info = SplitInfo(LayoutKind.K16)
        rdma_mode = {'rdma_mode': 'broadcast'}
        k_l_weight, t_l_weight = sch.load_pattern(self.tensor_in_list[1], self.block_3[0] + 2 * 8 * 1024, w_b_info, rdma_mode)
        k_l_bias, t_l_bias = sch.load_pattern(self.tensor_in_list[2], self.block_3[1] + 2 * 8 * 1024, w_b_info, rdma_mode)

        kl_l_trans_3, t_trans_3 = load_trans()
        t_trans_3 = sch.reshape(t_trans_3, (load_trans_G_dim, padded_per_group * w * max_h_per_core), 1)
        t_trans_3_split_g = sch.split(t_trans_3, 0, 1)
        if load_trans_G_dim > 1:
            t_trans_3_split_g[1] = t_trans_3_split_g[1].clone(addr=t_trans_3.addr + t_trans_3_split_g[1].size // 4)
        kl_sub_mean_2 = []
        tl_sub_mean_2 = []
        for id, t in enumerate(t_trans_3_split_g):
            _attrs = {'from_l1': 1, 'l1_sel': id}

            k_sub_2, t_sub_2 = sch.compute(SubsKernel, [t, t_mean], self.block_0[0] + id * t.size // 4 * 2, dst_dtype=SHType.fp32, attrs=_attrs)

            kl_sub_mean_2.append(k_sub_2)
            tl_sub_mean_2.append(t_sub_2)

        t_sub_2 = sch.concat(tl_sub_mean_2, 0, tl_sub_mean_2[0].addr)

        kl_mul_var = []
        tl_mul_var = []
        for id, t in enumerate(tl_sub_mean_2):
            _attrs = {'from_l1': 1, 'l1_sel': id}
            k_mul_var, t_mul_var = sch.compute(MulsKernel, [t, t_rsqrt], self.block_1[0] + id * t.size // 4, attrs=_attrs)

            kl_mul_var.append(k_mul_var)
            tl_mul_var.append(t_mul_var)
        t_mul = sch.concat(tl_mul_var, 0, tl_mul_var[0].addr)

        # k_sub_2, t_sub_2 = sch.compute(SubKernel, [t_trans_3, t_mean], self.block_0[0], attrs={'broadcast': 'm_packed'})
        # k_mul, t_mul = sch.compute(MulKernel, [t_sub_2, t_rsqrt], self.block_1[0], attrs={'broadcast': 'm_packed'})

        if padded_per_group < 16:
            t_mul = sch.reshape(t_mul, (load_trans_G_dim, w, max_h_per_core, padded_per_group))
            t_mul = sch.c_map_remap(t_mul, 2)
            k_trans_res, t_trans_res = sch.trans(t_mul, self.block_2[0], [2, 1, 0, 3])
            t_trans_res = sch.reshape(t_trans_res, (4, max_h_per_core // 4 * w, c16))
            k_mul_w, t_mul_w = sch.compute(MulKernel, [t_trans_res, t_l_weight], self.block_0[0], attrs={'broadcast': 'n'})
            k_add_b, t_add_b = sch.compute(AddKernel, [t_mul_w, t_l_bias],
                                           self.block_1[0],
                                           attrs={'broadcast': 'n'},
                                           dst_dtype=self.tensor_out_list[0].dtype)
        else:
            if fuse_cg:
                c_with_g = self.tensor_in_list[0].shape[-3] // G_per_tile
                t_mul = sch.reshape(t_mul, (G_per_tile * max_h_per_core, c_with_g, w, c16), 0)
                k_trans_c_w, t_trans_c_w = sch.trans(t_mul, self.block_0[0], [0, 2, 1, 3])
                t_trans_c_w = sch.reshape(t_trans_c_w, (G_per_tile, max_h_per_core * w, c_with_g * c16), 1)
                t_mul_per_g = sch.split(t_trans_c_w, 0, 1)
                _sp_g1_addr_offset = max_h_per_core // 4 * c_with_g * w * c16 * t_trans_c_w.ele_bytes
                _out_addr_offset = max_h_per_core // 4 * c_with_g * w * c16 * self.tensor_out_list[0].ele_bytes
                _w_addr_offset = c_with_g * c16 * t_l_weight.ele_bytes
                _b_addr_offset = c_with_g * c16 * t_l_bias.ele_bytes
                _attrs = {"broadcast": "n"}
                kl_mul_add = []
                t_res_mul_add = []
                for id, t in enumerate(t_mul_per_g):
                    _t = t.clone(addr=t_mul_per_g[0].addr + id * _sp_g1_addr_offset)
                    _w = t_l_weight.clone(shape=(1, c_with_g * c16), addr=t_l_weight.addr + id * _w_addr_offset)
                    _b = t_l_bias.clone(shape=(1, c_with_g * c16), addr=t_l_bias.addr + id * _b_addr_offset)

                    k_mul_w, t_mul_w = sch.compute(MulKernel, [_t, _w], self.block_2[0] + id * _sp_g1_addr_offset, attrs=_attrs)

                    kl_mul_add.append(k_mul_w)
                    k_add_b, t_add_b = sch.compute(AddKernel, [t_mul_w, _b],
                                                   self.block_1[0] + id * _out_addr_offset,
                                                   dst_dtype=self.tensor_out_list[0].dtype,
                                                   attrs=_attrs)
                    kl_mul_add.append(k_add_b)
                    t_res_mul_add.append(t_add_b)
                t_res = sch.reshape(t_res_mul_add[0], (G_per_tile, max_h_per_core, w, c_with_g, c16), 1)
                t_res = sch.reshape(t_res, (G_per_tile * max_h_per_core, w, c_with_g, c16), 0)
                k_trans_cw_back, t_trans_cw_back = sch.trans(t_res, self.block_2[0], [0, 2, 1, 3])
                t_res = sch.reshape(t_trans_cw_back, (G_per_tile, max_h_per_core, c_with_g * w, c16), 1)
                k_trans_res, t_res = sch.trans(t_res, self.block_1[0], [1, 0, 2, 3])
            else:
                t_mul = sch.reshape(t_mul, (actual_G_per_tile, max_h_per_core, w, c16))
                t_mul = sch.c_map_remap(t_mul, 1)
                t_mul_s_g = sch.split(t_mul, 0, 1)  # split G.
                _addr_offset = max_h_per_core // 4 * w * c16 * t_mul.ele_bytes
                _out_offset = max_h_per_core // 4 * w * c16 * self.tensor_out_list[0].ele_bytes
                if actual_G_per_tile > 1:
                    t_mul_s_g[1] = t_mul_s_g[1].clone(addr=t_mul_s_g[0].addr + _addr_offset)

                kl_mul_add = []
                # kl_add_bias = []
                t_res_mul_add = []
                for id, g_ in enumerate(t_mul_s_g):
                    _t = sch.reshape(g_, (max_h_per_core * w, c16), 0)
                    _w = t_l_weight.clone(shape=(1, c16), addr=t_l_weight.addr + id * c16 * t_l_weight.ele_bytes)
                    _b = t_l_bias.clone(shape=(1, c16), addr=t_l_bias.addr + id * c16 * t_l_bias.ele_bytes)
                    vv_attrs = {'broadcast': 'n'}

                    k_mul_w, t_mul_w = sch.compute(MulKernel, [_t, _w], self.block_2[0] + id * _addr_offset, attrs=vv_attrs)
                    kl_mul_add.append(k_mul_w)
                    k_add_b, t_add_b = sch.compute(AddKernel, [t_mul_w, _b],
                                                   self.block_0[0] + id * _out_offset,
                                                   dst_dtype=self.tensor_out_list[0].dtype,
                                                   attrs=vv_attrs)
                    kl_mul_add.append(k_add_b)
                    t_res_mul_add.append(t_add_b)

                t_res = t_res_mul_add[0].clone(shape=(actual_G_per_tile, max_h_per_core, w, c16))
                t_res = sch.c_map_remap(t_res, 1, 4, [0, 1, 2, 3])

                k_trans_res, t_trans_res = sch.trans(t_res, self.block_1[0], [1, 0, 2, 3])

        k_store, t_store = sch.store_pattern(t_out.clone(addr=self.block_1[0]), 0, o_in_info)

        # sync
        loop_1 = [*kl_l_trans, k_reduce_c_w]
        for j, k in enumerate(loop_1):
            k.set_wbarrier([(j) % 14])
            k.set_sbarrier([(j + 1) % 14])

        kl_l_trans[0].set_wbarrier([14])
        k_reduce_c_w.set_sbarrier([14])

        if h // max_h_per_core > 128:  # max m
            mean = [*kl_reduce_h, *kl_cp, k_global_sum, k_broadcast_gsum, k_mean]
        else:
            mean = [k_reduce_h, *kl_cp, k_global_sum, k_broadcast_gsum, k_mean]

        for j, k in enumerate(mean):
            k.set_wbarrier([j % 14])
            k.set_sbarrier([(j + 1) % 14])

        mean[0].set_wbarrier([14])
        k_mean.set_sbarrier([14])

        loop_2 = [*kl_l_trans_2, *kl_sub_mean, k_pow, k_reduce_c_w_2]
        for j, k in enumerate(loop_2):
            k.set_wbarrier([j % 14])
            k.set_sbarrier([(j + 1) % 14])

        kl_l_trans_2[0].set_wbarrier([14])
        k_reduce_c_w_2.set_sbarrier([14])
        if c_valid:
            if h // max_h_per_core > 128:  # max m
                var = [*kl_reduce_h_2, *kl_cp_2, k_global_sum_2, k_broadcast_gsum_2, k_clear, k_var_mean, k_add_eps, k_rsqrt, k_l_weight, k_l_bias]
            else:
                var = [k_reduce_h_2, *kl_cp_2, k_global_sum_2, k_broadcast_gsum_2, k_clear, k_var_mean, k_add_eps, k_rsqrt, k_l_weight, k_l_bias]
        else:
            if h // max_h_per_core > 128:  # max m
                var = [*kl_reduce_h_2, *kl_cp_2, k_global_sum_2, k_broadcast_gsum_2, k_var_mean, k_add_eps, k_rsqrt, k_l_weight, k_l_bias]
            else:
                var = [k_reduce_h_2, *kl_cp_2, k_global_sum_2, k_broadcast_gsum_2, k_var_mean, k_add_eps, k_rsqrt, k_l_weight, k_l_bias]

        for j, k in enumerate(var):
            k.set_wbarrier([j % 14])
            k.set_sbarrier([(j + 1) % 14])

        var[0].set_wbarrier([14])
        k_l_bias.set_sbarrier([14])
        if padded_per_group < 16:
            loop_3 = [*kl_l_trans_3, *kl_sub_mean_2, *kl_mul_var, k_trans_res, k_mul_w, k_add_b, k_store]
        else:
            if fuse_cg:
                loop_3 = [*kl_l_trans_3, *kl_sub_mean_2, *kl_mul_var, k_trans_c_w, *kl_mul_add, k_trans_cw_back, k_trans_res, k_store]
            else:
                loop_3 = [*kl_l_trans_3, *kl_sub_mean_2, *kl_mul_var, *kl_mul_add, k_trans_res, k_store]
        for j, k in enumerate(loop_3):
            k.set_wbarrier([j % 14])
            k.set_sbarrier([(j + 1) % 14])
        kl_l_trans_3[0].set_wbarrier([14])
        k_store.set_sbarrier([14])
        # lower
        self.job.scalar_set([14])
        with self.job._for(v_batch_idx, 0, v_batch_idx < batch_num, 1):
            self.job.scalar_wait(False, [14])
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.scalar_set([14])

            with self.job._for(i, 0, i < h // max_h_per_core, 1):
                for k in kl_l_trans:
                    self.job._fn(k)
                self.job._fn(k_reduce_c_w)

            if h // max_h_per_core > 128:  # max m
                for k in kl_reduce_h:
                    self.job._fn(k)
            else:
                self.job._fn(k_reduce_h)
            for k in kl_cp:
                self.job._fn(k)
            self.job._fn(k_global_sum)
            self.job._fn(k_broadcast_gsum)
            self.job._fn(k_mean)

            self.job.set_addr_generator(t_in_addr_gen)
            with self.job._for(i, 0, i < h // max_h_per_core, 1):
                for k in kl_l_trans_2:
                    self.job._fn(k)
                for k in kl_sub_mean:
                    self.job._fn(k)
                self.job._fn(k_pow)
                self.job._fn(k_reduce_c_w_2)

            if h // max_h_per_core > 128:
                for k in kl_reduce_h_2:
                    self.job._fn(k)
            else:
                self.job._fn(k_reduce_h_2)

            for k in kl_cp_2:
                self.job._fn(k)
            self.job._fn(k_global_sum_2)
            self.job._fn(k_broadcast_gsum_2)
            if c_valid:
                self.job._fn(k_clear)
            self.job._fn(k_var_mean)
            self.job._fn(k_add_eps)
            self.job._fn(k_rsqrt)
            self.job._fn(k_l_weight)
            self.job._fn(k_l_bias)

            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
            with self.job._for(i, 0, i < h // max_h_per_core, 1):
                for k in kl_l_trans_3:
                    self.job._fn(k)
                for k in kl_sub_mean_2:
                    self.job._fn(k)
                for k in kl_mul_var:
                    self.job._fn(k)
                if padded_per_group < 16:
                    self.job._fn(k_trans_res)
                    self.job._fn(k_mul_w)
                    self.job._fn(k_add_b)
                else:
                    if fuse_cg:
                        self.job._fn(k_trans_c_w)
                        for k in kl_mul_add:
                            self.job._fn(k)
                        self.job._fn(k_trans_cw_back)
                        self.job._fn(k_trans_res)
                    else:
                        for k in kl_mul_add:
                            self.job._fn(k)
                        self.job._fn(k_trans_res)
                self.job._fn(k_store)

        # self.job.scalar_wait(False, k_clear.sbarrier)
        # self.job.scalar_set([14])

        self.job.scalar_wait(False, [14])

        self.job.scalar_set(self.sbarrier)
        return self.job

    def lower(self):
        return self.mmdit_lower()
        # ...
