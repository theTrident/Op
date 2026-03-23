import math
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind, ConcatMode
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.operator_compiler.task.vector.normalization import Normalization
from AGOPS.utility import L2, AddrGenerator, EngineName, ParallelDataMap, VectorAttrs, SHType, Var
from AGOPS.operator_compiler.kernel import (ReduceSumKernel, MulsKernel, PowKernel, SubKernel, MulKernel, AddKernel, SubPowReduce,
                                            RMSMulsAddsRsqrtKernel, SubMulKernel, NormMulAddKernel, SyncKernel)


class LayerNormTask(Normalization):

    class LayerNormStruct():

        def __init__(self) -> None:
            self.load = []
            self.load_weight = []
            self.load_bias = []
            self.mul_weight = []
            self.add_bias = []
            self.reduce = []
            self.reduce_C2 = []
            self.gather = []
            self.var_gather = []
            self.noc_move_mean = []
            self.noc_move_var = []
            self.global_reduce_mean = []
            self.global_reduce_var = []
            self.mean = []
            self.var_mean = []
            self.sub_pow_redcue = []
            self.adds_rsqrt_mul = []
            self.store = []
            self.sync_gather_begin = []
            self.sync_var_gather_begin = []
            self.sync_gather_end = []
            self.sync_var_gather_end = []
            self.sync_debug = []
            self.sync_for_loop = []

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.error_head = '[Vec][LayerNorm]'
        self.main_struct: LayerNormTask.LayerNormStruct = None
        self.addr_gen_list = []

    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE]
        self.block_1 = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]

    def alloc_52tile_l2(self):
        ...

    def alloc_barrier(self, struct: LayerNormStruct):
        C1, C2, B, HW, C16 = self.tensor_in_list[0].shape

        sync_for_loop_1 = SyncKernel(f'sync_for_loop')
        sync_for_loop_1.construct([], [], {})
        sync_for_loop_1.set_wbarrier(self.wbarrier)
        sync_for_loop_1.set_sbarrier([1])
        struct.sync_for_loop.append(sync_for_loop_1)

        for i in range(15):
            sync_for_gather_begine = SyncKernel(f'sync_for_gather_begine_{i}')
            sync_for_gather_begine.construct([], [], {'addr_id': i})
            sync_for_gather_begine.set_head_addr_id(i)
            sync_for_gather_begine.set_inter_sbarrier([8])
            sync_for_gather_begine.set_wbarrier([(2 + i) % 14])
            sync_for_gather_begine.set_sbarrier([(2 + i + 1) % 14])
            struct.sync_gather_begin.append(sync_for_gather_begine)
        struct.sync_gather_begin[-1].set_sbarrier([*struct.sync_gather_begin[-1].sbarrier, 15])

        for i in range(15):
            sync_for_var_gather_begine = SyncKernel(f'sync_for_var_gather_begine_{i}')
            sync_for_var_gather_begine.construct([], [], {'addr_id': i})
            sync_for_var_gather_begine.set_head_addr_id(i)
            sync_for_var_gather_begine.set_inter_sbarrier([8])
            sync_for_var_gather_begine.set_wbarrier([(2 + i) % 14])
            sync_for_var_gather_begine.set_sbarrier([(2 + i + 1) % 14])
            struct.sync_var_gather_begin.append(sync_for_var_gather_begine)
        struct.sync_var_gather_begin[-1].set_sbarrier([*struct.sync_var_gather_begin[-1].sbarrier, 15])

        sync_for_gather_end = SyncKernel(f'sync_for_gather_end')
        sync_for_gather_end.construct([], [], {})
        sync_for_gather_end.set_wbarrier([4])
        sync_for_gather_end.set_sbarrier([14])
        sync_for_gather_end.set_inter_wbarrier([7])
        struct.sync_gather_end.extend([sync_for_gather_end])

        sync_for_var_gather_end = SyncKernel(f'sync_for_var_gather_end')
        sync_for_var_gather_end.construct([], [], {})
        sync_for_var_gather_end.set_wbarrier([4])
        sync_for_var_gather_end.set_sbarrier([14])
        sync_for_var_gather_end.set_inter_wbarrier([7])
        struct.sync_var_gather_end.extend([sync_for_var_gather_end])

        struct.load[0].set_wbarrier([1])
        struct.load[0].set_sbarrier([2])
        struct.reduce[0].set_wbarrier([2])
        struct.reduce[0].set_sbarrier([1])
        # struct.reduce[0].set_sbarrier([2, 15])
        struct.reduce_C2[0].set_wbarrier([1])
        struct.reduce_C2[0].set_sbarrier([2, 15])

        struct.gather[0].set_wbarrier([2])
        struct.gather[0].set_sbarrier([4])
        struct.gather[0].set_inter_wbarrier([8])
        struct.gather[0].set_inter_sbarrier([6])

        struct.global_reduce_mean[0].set_inter_wbarrier([6])
        struct.global_reduce_mean[0].set_wbarrier([struct.sync_gather_begin[-1].sbarrier[0]])
        struct.global_reduce_mean[0].set_sbarrier([(struct.sync_gather_begin[-1].sbarrier[0] + 1) % 14, 15])

        for i, k in enumerate(struct.noc_move_mean):
            k.set_wbarrier([(struct.global_reduce_mean[0].sbarrier[0] + i) % 14])
            k.set_sbarrier([(struct.global_reduce_mean[0].sbarrier[0] + i + 1) % 14])
            k.set_inter_sbarrier([7])

        struct.noc_move_mean[-1].sbarrier = [14, 15]

        struct.mean[0].set_wbarrier([14])
        struct.mean[0].set_sbarrier([1])
        if C2 != 1:
            struct.load[1].set_wbarrier([1])
            struct.load[1].set_sbarrier([3])
            struct.sub_pow_redcue[0].set_wbarrier([3])
            struct.sub_pow_redcue[0].set_sbarrier([1])
            struct.reduce_C2[1].set_wbarrier([1])
            struct.reduce_C2[1].set_sbarrier([2, 14, 15])
        else:
            struct.reduce_C2[1].set_wbarrier([1])
            struct.reduce_C2[1].set_sbarrier([3])

            struct.sub_pow_redcue[0].set_wbarrier([3])
            struct.sub_pow_redcue[0].set_sbarrier([2, 14, 15])

        struct.var_gather[0].set_wbarrier([2])
        struct.var_gather[0].set_sbarrier([4])
        struct.var_gather[0].set_inter_wbarrier([8])
        struct.var_gather[0].set_inter_sbarrier([6])

        struct.global_reduce_var[0].set_inter_wbarrier([6])
        struct.global_reduce_var[0].set_wbarrier([struct.sync_var_gather_begin[-1].sbarrier[0]])
        struct.global_reduce_var[0].set_sbarrier([(struct.sync_var_gather_begin[-1].sbarrier[0] + 1) % 14, 15])

        for i, k in enumerate(struct.noc_move_var):
            k.set_wbarrier([(struct.global_reduce_var[0].sbarrier[0] + i) % 14])
            k.set_sbarrier([(struct.global_reduce_var[0].sbarrier[0] + i + 1) % 14])
            k.set_inter_sbarrier([7])

        struct.noc_move_var[-1].sbarrier = [14, 15]

        struct.adds_rsqrt_mul[0].set_wbarrier([14])
        if C2 > 1:
            struct.adds_rsqrt_mul[0].set_sbarrier([1])
            struct.load_weight[0].set_wbarrier([1])
            struct.load_weight[0].set_sbarrier([2])
            struct.load_bias[0].set_wbarrier([2])
            struct.load_bias[0].set_sbarrier([1])
        else:
            struct.adds_rsqrt_mul[0].set_sbarrier([2])
            struct.load_weight[0].set_wbarrier([2])
            struct.load_weight[0].set_sbarrier([1])
            struct.load_bias[0].set_wbarrier([1])
            struct.load_bias[0].set_sbarrier([2])

        if C2 > 1:
            struct.load[2].set_wbarrier([1])
            struct.load[2].set_sbarrier([2])
            for i, _ in enumerate(struct.mul_weight):
                struct.mul_weight[i].set_wbarrier([(2 + i * 3) % 14])
                struct.mul_weight[i].set_sbarrier([(3 + i * 3) % 14])
                struct.add_bias[i].set_wbarrier([(3 + i * 3) % 14])
                struct.add_bias[i].set_sbarrier([(4 + i * 3) % 14])
                struct.store[i].set_wbarrier([(4 + i * 3) % 14])
                struct.store[i].set_sbarrier([(5 + i * 3) % 14])
        else:
            for i, _ in enumerate(struct.mul_weight):
                struct.mul_weight[i].set_wbarrier([(1 + i * 3) % 14])
                struct.mul_weight[i].set_sbarrier([(2 + i * 3) % 14])
                struct.add_bias[i].set_wbarrier([(2 + i * 3) % 14])
                struct.add_bias[i].set_sbarrier([(3 + i * 3) % 14])
                struct.store[i].set_wbarrier([(3 + i * 3) % 14])
                struct.store[i].set_sbarrier([(4 + i * 3) % 14])

        struct.store[-1].set_sbarrier([1, 14])

        # sync for debug.
        sync_for_debug = SyncKernel(f'sync_for_debug')
        sync_for_debug.construct([], [], {})
        sync_for_debug.set_wbarrier([struct.store[-1].sbarrier[0]])
        # sync_for_debug.set_wbarrier([*struct.add_bias[0].sbarrier])
        # sync_for_debug.set_wbarrier([*struct.load[2].sbarrier])
        sync_for_debug.set_sbarrier(self.sbarrier)
        struct.sync_debug.extend([sync_for_debug])

    def shape_norm(self):
        s = self.tensor_in_list[0].shape
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, s[1], 2, s[2] // 2, s[3]))
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)

    def schedule(self, lid, reduce_time):
        if self.tensor_in_list[0].shape[0] == 16:
            self.alloc_l2()
            self.main_struct = self.__core_16tile__(True, lid, reduce_time)
            self.alloc_barrier(self.main_struct)
        else:
            self.alloc_l2()
            self.shape_norm()

    def __core_16tile__(self, inner_or_outer: bool, lid, reduce_time):

        def load():
            if inner_or_outer:
                ele_bytes = self.tensor_in_list[0].ele_bytes
                addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [B // 4 * C2], [4 * HW * C16 * ele_bytes])
                self.addr_gen_list.append(addr_gen)
                # _src_strides = [[HW * C16 * ele_bytes // 128, 1, 4, 1],
                #                 [1, B * HW * C16 * ele_bytes // 128, HW * C16 * ele_bytes // 128, 0]]
                _dst_strides = [[HW * C16 * ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]

                input_tensor = tensor_list[0].clone(shape=(B, HW, C16), addr_generator=addr_gen, addr=0)
                k_load, t_input_l2 = sch.load(input_tensor, self.block_0[0], dst_strides=_dst_strides)

            return k_load, t_input_l2

        sch = VecSchedule()
        cur_struct = LayerNormTask.LayerNormStruct()

        C1, C2, B, HW, C16 = self.tensor_in_list[0].shape
        c_num = self.attrs[VectorAttrs.num_channels]
        eps = self.attrs[VectorAttrs.eps]
        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        tensor_list = self.tile_parallel()
        # for i in range(C2)
        k_load, t_input_l2 = load()  # (C1,C2,B,HW,C16) -> (C1,B,C2,HW,C16)
        cur_struct.load.extend([k_load])

        _t_reduce_src = t_input_l2.clone(shape=(B, HW * C16), core_map=all_core_map, strides=None)
        k_reduce, t_reduce = sch.reduce(ReduceSumKernel, _t_reduce_src, self.block_3[0] + reduce_time * 128)
        cur_struct.reduce.extend([k_reduce])
        # end i in range(C2)
        _t_c2_reduce_src = t_reduce.clone(shape=(B, C2, 128 // t_reduce.ele_bytes), core_map=all_core_map, addr=self.block_3[0])

        k_reduce_c2, t_reduce_c2 = sch.reduce(ReduceSumKernel, _t_c2_reduce_src, self.block_3[1], attrs={"axis": -2})
        cur_struct.reduce_C2.extend([k_reduce_c2])

        _noc_strides = [[1, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        _noc_src = t_reduce_c2.clone(shape=(4, 128 // t_reduce.ele_bytes), strides=_noc_strides)
        k_gather, t_gather = sch.noc_write(_noc_src, self.block_3[1] + ((lid % 16) * 128), NocKind.noc_gather)
        cur_struct.gather.extend([k_gather])

        _global_reduce = t_gather.clone(shape=(4, 16, t_gather.shape[-1]), core_map=all_core_map, addr=self.block_3[1])  # align 128B
        k_global_reduce, t_global_reduce = sch.reduce(ReduceSumKernel, _global_reduce, self.block_3[0], attrs={"axis": -2})
        cur_struct.global_reduce_mean.extend([k_global_reduce])

        _noc_broadcast_src = t_global_reduce.clone(strides=_noc_strides)
        k_noc_move = []
        for i in range(15):
            _attrs = {'__dst_id__': i}
            k_move, t_move = sch.noc_write(_noc_broadcast_src, self.block_3[0], NocKind.noc_move, attrs=_attrs)
            k_noc_move.append(k_move)

        cur_struct.noc_move_mean.extend([*k_noc_move])

        # muls
        _scalar_tensor = tensor_list[-1].clone('mean', scalar=1 / (c_num * HW))
        # _scalar_tensor = tensor_list[-1].clone('mean', scalar=0)
        k_mul, t_mul = sch.compute(MulsKernel, [t_global_reduce, _scalar_tensor], self.block_3[1])  # keep this mean res.
        cur_struct.mean.extend([k_mul])

        # for i in range(C2):
        if C2 != 0:
            k_var_load, t_var_load_l2 = load()
            cur_struct.load.extend([k_var_load])
            _sub_pow_reduce_src = t_var_load_l2.clone(shape=(B, HW * C16), core_map=all_core_map, strides=None)
        else:
            _sub_pow_reduce_src = t_input_l2.clone(shape=(B, HW * C16), core_map=all_core_map, strides=None)

        # sub pow reduce
        k_sub_pow_reduce, t_sub_pow_reduce = sch.reduce(SubPowReduce, [_sub_pow_reduce_src, t_mul], self.block_3[0] + reduce_time * 128)
        cur_struct.sub_pow_redcue.extend([k_sub_pow_reduce])
        # end i in range(C2)
        _t_c2_reduce_var_src = t_reduce.clone(shape=(B, C2, 128 // t_reduce.ele_bytes), core_map=all_core_map, addr=self.block_3[0])

        k_reduce_var_c2, t_reduce_var_c2 = sch.reduce(ReduceSumKernel, _t_c2_reduce_var_src, self.block_3[1] + 8 * 1024, attrs={"axis": -2})
        cur_struct.reduce_C2.extend([k_reduce_var_c2])

        _var_noc_src = t_reduce_var_c2.clone(shape=(4, 128 // t_reduce.ele_bytes), strides=_noc_strides)
        k_gather_var, t_gather_var = sch.noc_write(_var_noc_src, self.block_3[1] + 8 * 1024 + ((lid % 16) * 128), NocKind.noc_gather)
        cur_struct.var_gather.extend([k_gather_var])

        _global_reduce_var = t_gather_var.clone(shape=(4, 16, t_gather_var.shape[-1]), core_map=all_core_map, addr=self.block_3[1] + 8 * 1024)

        k_global_reduce_var, t_global_reduce_var = sch.reduce(ReduceSumKernel, _global_reduce_var, self.block_3[0], attrs={"axis": -2})

        cur_struct.global_reduce_var.extend([k_global_reduce_var])

        _noc_var_broadcast_src = t_global_reduce_var.clone(strides=_noc_strides)
        k_noc_move_var = []
        for i in range(15):
            _attrs = {'__dst_id__': i}
            k_move, t_move = sch.noc_write(_noc_var_broadcast_src, self.block_3[0], NocKind.noc_move, attrs=_attrs)
            k_noc_move_var.append(k_move)
        cur_struct.noc_move_var.extend([*k_noc_move_var])

        _eps_tensor = tensor_list[-1].clone('eps', scalar=eps)
        k_var, t_var = sch.compute(RMSMulsAddsRsqrtKernel, [t_global_reduce_var, _scalar_tensor, _eps_tensor], self.block_3[1] + 8 * 1024)
        cur_struct.adds_rsqrt_mul.extend([k_var])

        # load weight, bias
        _core_broadcast_strides = [[4, max(tensor_list[1].size // 128, 1), 1, 1], [0, 1, 0, 0]]
        _dst_strides = [[max(tensor_list[1].size // 128, 1), 4, 0, 0], [1, L2.L2_SIZE // 128, 0, 0]]
        _weight = tensor_list[1].clone(shape=(tensor_list[1].shape[1], 128), strides=_core_broadcast_strides)  # C2, C16 -> C2, 128

        _weight = tensor_list[1].clone(shape=(tensor_list[1].shape[1], 128))  # C2, C16 -> C2, 128
        _bias = tensor_list[2].clone(shape=(tensor_list[1].shape[1], 128))
        # breakpoint()
        # k_load_weight, t_load_weight = sch.load(_weight, self.block_3[0], dst_strides=_dst_strides)
        k_load_weight, t_load_weight = sch.load(_weight, self.block_3[0], attrs={"rdma_mode": "broadcast"})
        k_load_bias, t_load_bias = sch.load(_bias, self.block_3[0] + 8 * 1024, attrs={"rdma_mode": "broadcast"})
        cur_struct.load_weight.extend([k_load_weight])
        cur_struct.load_bias.extend([k_load_bias])

        if C2 != 0:
            k_res_load, t_res_load_l2 = load()
            cur_struct.load.extend([k_res_load])
        else:
            _sub_pow_reduce_src = t_input_l2.clone(shape=(B, HW * C16), core_map=all_core_map, strides=None)

        t_weight_c2_tile = t_load_weight.clone(shape=(1, tensor_list[1].shape[-1]),
                                               addr=t_load_weight.addr + reduce_time * C16 * tensor_list[1].ele_bytes,
                                               strides=None)

        t_bias_c2_tile = t_load_bias.clone(shape=(1, tensor_list[2].shape[-1]),
                                           addr=t_load_bias.addr + reduce_time * C16 * tensor_list[1].ele_bytes,
                                           strides=None)

        _ele_bytes = self.tensor_out_list[0].ele_bytes
        _c16_num_per_tile = L2.L2_GROUP_SIZE // (C16 * _ele_bytes)
        _total_hw = HW
        # FIXME : only consider B axis is 4 when store.
        for i in range((HW + (_c16_num_per_tile - 1)) // _c16_num_per_tile):
            _single_input = t_input_l2.clone(shape=(4, min(_total_hw, _c16_num_per_tile), C16),
                                             addr=t_input_l2.addr + i * _c16_num_per_tile * C16 * t_input_l2.ele_bytes,
                                             strides=None,
                                             core_map=all_core_map)
            _mean = t_mul.clone(shape=(4, 1, 1))
            _var = t_var.clone(shape=(1, C16))
            k_mul_weight, t_mul_weight = sch.compute(SubMulKernel, [_single_input, _mean, _var], self.block_2[0])

            k_add_bias, t_add_bias = sch.compute(NormMulAddKernel, [t_mul_weight, t_weight_c2_tile, t_bias_c2_tile], self.block_2[1])

            _t_store_strides = [[_c16_num_per_tile * C16 * _ele_bytes // 128, B, 1, 1], [1, HW * C16 * _ele_bytes // 128, 0, 0]]

            _store_offset = reduce_time * B * HW * C16 * _ele_bytes + i * _c16_num_per_tile * C16 * _ele_bytes
            t_store_tcm = tensor_list[-1].clone(shape=t_add_bias.shape, addr=tensor_list[-1].addr + _store_offset)
            k_store, t_store = sch.store(t_store_tcm, t_add_bias.addr, 4, 0, dst_strides=_t_store_strides)
            cur_struct.mul_weight.append(k_mul_weight)
            cur_struct.add_bias.append(k_add_bias)
            cur_struct.store.append(k_store)

            _total_hw -= _c16_num_per_tile

        return cur_struct

    def __core_for_52tile__(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.alloc_l2()
        sch = VecSchedule()
        lid = Var('lid', SHType.int32)
        with_weight_bias = True if len(self.tensor_in_list) != 1 else False
        only_weight = True if len(self.tensor_in_list) == 2 else False
        tile_num = self.tensor_in_list[0].shape[0]
        if len(self.tensor_in_list[0].shape) == 5:
            _s = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], [_s[0], _s[1], _s[2] * _s[3], _s[4]])
            self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], self.tensor_in_list[0].shape)
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, *self.tensor_in_list[0].shape[1:]))
        if with_weight_bias:
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(1, self.prod(self.tensor_in_list[1].shape[1:])))
            if not only_weight:
                self.tensor_in_list[2] = self.tensor_in_list[2].clone(shape=(1, self.prod(self.tensor_in_list[2].shape[1:])))

        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)
        T, C1, B, C2 = self.tensor_in_list[0].shape
        real_channel_num = tile_num * C1 * C2
        channel_num = self.attrs[VectorAttrs.num_channels]
        channel_difference = real_channel_num - channel_num
        max_batch = 32 * 1024 * 4 // (C1 * C2 * 4)
        if max_batch < B:
            if max_batch % 2 != 0 and max_batch > 256:
                max_batch = 256

            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_batch)
            t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, max_batch)
            t_in = sch.c_map_remap(t_in, 2, 4, [0, 1, 2, 3])
            l_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B)
            s_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B)
        else:
            t_in = self.tensor_in_list[0]
            t_out = self.tensor_out_list[0]
            l_s_info = SplitInfo(LayoutKind.K16, [2])
            s_s_info = SplitInfo(LayoutKind.K16, [2])
        s_s_info.tcm_region = self.tensor_out_list[0].tcm_region
        k_l_in, t_l_in = sch.load_pattern(t_in, self.block_0[0], l_s_info)
        k_trans, t_trans = sch.trans(t_l_in, self.block_0[1], [0, 2, 1, 3])
        t_in_all = sch.reshape(t_trans, (T, t_trans.shape[1], self.prod(t_trans.shape[2:])))
        k_reduce, t_reduce = sch.reduce(ReduceSumKernel, t_in_all, self.block_1[0], SHType.fp32)
        # t_reduce shape[-1] is known is 4, so it can transpose by reshape.
        t_reduce = sch.reshape(t_reduce, (T, t_reduce.shape[-2]))
        if B // 4 * 2 % 128 != 0:
            _, t_reduce = sch.pad(t_reduce, -1, (t_reduce.shape[-1] // 4 * 2 + 127) // 128 * 128 // 2 * 4)
        sum_addr = self.block_1[1] + lid * (t_reduce.shape[-1] // 4 * t_reduce.ele_bytes)
        k_cp_sum, t_cp_sum = sch.copy(t_reduce, sum_addr)
        t_reduce = sch.split_to_c(t_reduce)
        k_a2a, t_a2a = sch.noc_write(t_reduce, sum_addr, NocKind.noc_broadcast, strides=t_reduce.strides)
        t_a2a = sch.concat([t_a2a], 0, self.block_1[1], ConcatMode.concat_tile)
        t_a2a = sch.clear_strides(t_a2a)
        k_sum_t, t_sum_t = sch.reduce(ReduceSumKernel, t_a2a, self.block_1[0], attrs={'axis': -2})  # reduce T

        if B // 4 * 2 % 128 != 0:
            _, t_sum_t = sch.depad(t_sum_t, -1, B)

        t_sum_t = sch.reshape(t_sum_t, (4, t_sum_t.shape[-1] // 4), 0)

        _scalar = self.tensor_out_list[0].clone(scalar=1 / self.attrs[VectorAttrs.num_channels])
        k_mean, t_mean = sch.compute(MulsKernel, [t_sum_t, _scalar], self.block_0[0])
        t_mean = sch.reshape(t_mean, (1, self.prod(t_mean.shape), 1), 1)
        k_sub, t_sub = sch.compute(SubKernel, [t_in_all, t_mean], self.block_3[1], SHType.fp32, attrs={'broadcast': 'm_packed'})
        k_pow, t_pow = sch.compute(PowKernel, [t_sub], self.block_2[0])

        k_var_sum, t_var_sum = sch.reduce(ReduceSumKernel, t_pow, self.block_3[0], SHType.fp32)
        t_var_sum = sch.reshape(t_var_sum, (T, t_var_sum.shape[-2]))
        if B // 4 * 2 % 128 != 0:
            _, t_var_sum = sch.pad(t_var_sum, -1, (t_reduce.shape[-1] // 4 * 2 + 127) // 128 * 128 // 2 * 4)

        if B // 4 * 2 % 128 != 0:
            var_begin_addr = self.block_1[0]
        else:
            var_begin_addr = self.block_0[1]

        var_sum_addr = var_begin_addr + lid * (t_var_sum.shape[-1] // 4 * t_var_sum.ele_bytes)
        k_cp_var_sum, t_cp_var_sum = sch.copy(t_var_sum, var_sum_addr)
        t_var_sum = sch.split_to_c(t_var_sum)

        k_var_a2a, t_var_a2a = sch.noc_write(t_var_sum, var_sum_addr, NocKind.noc_broadcast, strides=t_var_sum.strides)

        t_var_a2a = sch.concat([t_var_a2a], 0, var_begin_addr, ConcatMode.concat_tile)
        t_var_a2a = sch.reshape(t_var_a2a, (4, tile_num, t_var_a2a.shape[-1] // 4), 0)
        t_var_a2a = sch.clear_strides(t_var_a2a)

        k_var_sum_t, t_var_sum_t = sch.reduce(ReduceSumKernel, t_var_a2a, self.block_3[0], attrs={'axis': -2})
        if channel_difference != 0:
            k_mean_pow, t_mean_pow = sch.compute(PowKernel, [t_mean], self.block_0[1])
            n = _scalar.clone(scalar=channel_difference)
            k_mul_n, t_mul_n = sch.compute(MulsKernel, [t_mean_pow, n], self.block_0[0])
            k_sub_n, t_var_sum_t = sch.compute(SubKernel, [t_var_sum_t, t_mul_n], self.block_0[1])

        if B // 4 * 2 % 128 != 0:
            _, t_var_sum_t = sch.depad(t_var_sum_t, -1, B)
        eps = _scalar.clone(scalar=self.attrs['eps'])
        k_var_eps_rsqrt, t_var_eps_rsqrt = sch.compute(RMSMulsAddsRsqrtKernel, [t_var_sum_t, _scalar, eps], self.block_1[0])

        t_var_eps_rsqrt = sch.reshape(t_var_eps_rsqrt, (1, 4 * t_var_eps_rsqrt.shape[-1], 1), 1)
        k_res, t_res = sch.compute(MulKernel, [t_sub, t_var_eps_rsqrt],
                                   self.block_2[0],
                                   self.tensor_in_list[0].dtype,
                                   attrs={'broadcast': 'm_packed'})
        if with_weight_bias:
            s_w_b_info = SplitInfo(LayoutKind.ELEMENT_WISE)
            load_attrs = {'rdma_mode': 'broadcast'}
            broadcast_attrs = {'broadcast': 'n'}
            k_load_weight, t_weight = sch.load_pattern(self.tensor_in_list[1], self.block_0[0], s_w_b_info, load_attrs)
            if not only_weight:
                k_load_bias, t_bias = sch.load_pattern(self.tensor_in_list[2], self.block_0[1], s_w_b_info, load_attrs)
                k_mul_weight, t_mul_weight = sch.compute(MulKernel, [t_res, t_weight], self.block_3[0], attrs=broadcast_attrs)
                k_add_bias, t_res = sch.compute(AddKernel, [t_mul_weight, t_bias], self.block_1[0], attrs=broadcast_attrs)
            else:
                k_mul_weight, t_res = sch.compute(MulKernel, [t_res, t_weight], self.block_1[0], attrs=broadcast_attrs)

            t_res = sch.reshape(t_res, (1, t_res.shape[1], C1, C2))
        else:
            t_res = sch.reshape(t_res, (1, t_res.shape[1], C1, C2))

        k_trans_b, t_trans_b = sch.trans(t_res, self.block_3[0], [0, 2, 1, 3])
        k_store, _ = sch.store_pattern(t_trans_b, self.tensor_out_list[0].addr, s_s_info)

        # sync
        exec_pip = [k_l_in, k_trans, k_reduce, k_a2a, k_cp_sum, k_sum_t]
        for i, k in enumerate(exec_pip):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])

        k_l_in.set_wbarrier([14])
        k_a2a.set_inter_sbarrier([6])
        k_mean.set_wbarrier(exec_pip[-1].sbarrier)
        k_mean.set_sbarrier([(exec_pip[-1].sbarrier[0] + 1) % 14])
        k_sub.set_wbarrier(k_mean.sbarrier)
        k_sub.set_sbarrier([(k_mean.sbarrier[0] + 1) % 14])
        k_pow.set_wbarrier(k_sub.sbarrier)
        k_pow.set_sbarrier([(k_sub.sbarrier[0] + 1) % 14])
        k_var_sum.set_wbarrier(k_pow.sbarrier)
        k_var_sum.set_sbarrier([(k_pow.sbarrier[0] + 1) % 14])
        k_var_a2a.set_wbarrier(k_var_sum.sbarrier)
        k_var_a2a.set_sbarrier([(k_var_sum.sbarrier[0] + 1) % 14])
        k_var_a2a.set_inter_sbarrier([9])
        k_cp_var_sum.set_wbarrier(k_var_a2a.sbarrier)
        k_cp_var_sum.set_sbarrier([(k_var_a2a.sbarrier[0] + 1) % 14])
        k_var_sum_t.set_wbarrier(k_cp_var_sum.sbarrier)
        k_var_sum_t.set_sbarrier([(k_cp_var_sum.sbarrier[0] + 1) % 14])
        if channel_difference != 0:
            k_mean_pow.set_wbarrier(k_var_sum_t.sbarrier)
            k_mean_pow.set_sbarrier([(k_var_sum_t.sbarrier[0] + 1) % 14])
            k_mul_n.set_wbarrier(k_mean_pow.sbarrier)
            k_mul_n.set_sbarrier([(k_mean_pow.sbarrier[0] + 1) % 14])
            k_sub_n.set_wbarrier(k_mul_n.sbarrier)
            k_sub_n.set_sbarrier([(k_mul_n.sbarrier[0] + 1) % 14])
            k_var_eps_rsqrt.set_wbarrier(k_sub_n.sbarrier)
            k_var_eps_rsqrt.set_sbarrier([(k_sub_n.sbarrier[0] + 1) % 14])
        else:
            k_var_eps_rsqrt.set_wbarrier(k_var_sum_t.sbarrier)
            k_var_eps_rsqrt.set_sbarrier([(k_var_sum_t.sbarrier[0] + 1) % 14])
        k_res.set_wbarrier(k_var_eps_rsqrt.sbarrier)
        k_res.set_sbarrier([(k_var_eps_rsqrt.sbarrier[0] + 1) % 14])

        if with_weight_bias:
            k_load_weight.set_wbarrier(k_res.sbarrier)
            k_load_weight.set_sbarrier([(k_res.sbarrier[0] + 1) % 14])
            if not only_weight:
                k_load_bias.set_wbarrier(k_load_weight.sbarrier)
                k_load_bias.set_sbarrier([(k_load_weight.sbarrier[0] + 1) % 14])
                k_mul_weight.set_wbarrier(k_load_bias.sbarrier)
                k_mul_weight.set_sbarrier([(k_load_bias.sbarrier[0] + 1) % 14])
                k_add_bias.set_wbarrier(k_mul_weight.sbarrier)
                k_add_bias.set_sbarrier([(k_mul_weight.sbarrier[0] + 1) % 14])
                k_trans_b.set_wbarrier(k_add_bias.sbarrier)
                k_trans_b.set_sbarrier([(k_add_bias.sbarrier[0] + 1) % 14])
            else:
                k_mul_weight.set_wbarrier(k_load_weight.sbarrier)
                k_mul_weight.set_sbarrier([(k_load_weight.sbarrier[0] + 1) % 14])
                k_trans_b.set_wbarrier(k_mul_weight.sbarrier)
                k_trans_b.set_sbarrier([(k_mul_weight.sbarrier[0] + 1) % 14])
        else:
            k_trans_b.set_wbarrier(k_res.sbarrier)
            k_trans_b.set_sbarrier([(k_res.sbarrier[0] + 1) % 14])
        k_store.set_wbarrier(k_trans_b.sbarrier)
        k_store.set_sbarrier(k_l_in.wbarrier)

        # lower
        i = Var('i', dtype=SHType.int32)
        self.job.set_inter_barrier_semaphore(6, tile_num - 1)
        self.job.set_inter_barrier_semaphore(7, tile_num - 1)
        self.job.set_inter_barrier_semaphore(9, tile_num - 1)
        self.job.set_inter_barrier_semaphore(10, tile_num - 1)
        if max_batch < B:
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < B // min(max_batch, B), 1):
            #   with self.job._for(i, 0, i < 2, 1):
            self.job._fn(k_l_in)
            self.job._fn(k_trans)
            self.job._fn(k_reduce)
            self.job.scalar_wait(False, k_reduce.sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([7])
            self.job.scalar_wait(True, [7])
            self.job.scalar_set(k_reduce.sbarrier)
            self.job._fn(k_a2a)
            self.job.scalar_wait(True, [6])
            self.job._fn(k_cp_sum)
            self.job._fn(k_sum_t)
            self.job._fn(k_mean)
            self.job._fn(k_sub)
            self.job._fn(k_pow)
            self.job._fn(k_var_sum)
            self.job.scalar_wait(False, k_var_sum.sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([10])
            self.job.scalar_wait(True, [10])
            self.job.scalar_set(k_var_sum.sbarrier)
            self.job._fn(k_var_a2a)
            self.job.scalar_wait(True, [9])
            self.job._fn(k_cp_var_sum)
            self.job._fn(k_var_sum_t)
            if channel_difference != 0:
                self.job._fn(k_mean_pow)
                self.job._fn(k_mul_n)
                self.job._fn(k_sub_n)
            self.job._fn(k_var_eps_rsqrt)
            self.job._fn(k_res)
            if with_weight_bias:
                self.job._fn(k_load_weight)
                if not only_weight:
                    self.job._fn(k_load_bias)
                    self.job._fn(k_mul_weight)
                    self.job._fn(k_add_bias)
                else:
                    self.job._fn(k_mul_weight)

            self.job._fn(k_trans_b)
            self.job._fn(k_store)

        self.job.scalar_wait(False, [14])
        self.job.set_inter_barrier_semaphore(6, 1)
        self.job.set_inter_barrier_semaphore(7, 1)
        self.job.set_inter_barrier_semaphore(9, 1)
        self.job.set_inter_barrier_semaphore(10, 1)
        self.job.scalar_set(self.sbarrier)

        return self.job

    def __lower_16tile__(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        lid = Var('lid', SHType.int32)

        reduce_i = Var('i', dtype=SHType.int32)

        self.schedule(lid, reduce_i)
        with self.job._if(lid == 0):
            self.job.set_inter_barrier_semaphore(6, 15)

        C1, C2, B, HW, C16 = self.tensor_in_list[0].shape

        self.job._fn(self.main_struct.sync_for_loop[0])
        self.job.set_addr_generator(self.addr_gen_list[0])
        with self.job._for(reduce_i, 0, reduce_i < C2, 1):
            self.job._fn(self.main_struct.load[0])
            self.job._fn(self.main_struct.reduce[0])

        self.job._fn(self.main_struct.reduce_C2[0])

        with self.job._if(lid != 0):  # tile 1 ... tile 15
            self.job.scalar_wait(0, [15])
            self.job._fn(self.main_struct.gather[0])
            self.job._fn(self.main_struct.sync_gather_end[0])
        with self.job._else():  # tile 0
            for i in range(len(self.main_struct.sync_gather_begin)):
                self.job._set_addr_id_map(i, i + 1)
            self.job.scalar_wait(0, [15])

            for k in self.main_struct.sync_gather_begin:
                self.job._fn(k)

            self.job.scalar_wait(0, [15])
            self.job._fn(self.main_struct.global_reduce_mean[0])
            self.job.scalar_wait(0, [15])
            for k in self.main_struct.noc_move_mean:
                self.job._fn(k)

            self.job.scalar_wait(0, [15])
            self.job._restore_map(16)

        self.job._fn(self.main_struct.mean[0])

        if C2 > 1:
            self.job.set_addr_generator(self.addr_gen_list[1])
        with self.job._for(reduce_i, 0, reduce_i < C2, 1):
            if C2 > 1:
                self.job._fn(self.main_struct.load[1])
            self.job._fn(self.main_struct.sub_pow_redcue[0])

        self.job._fn(self.main_struct.reduce_C2[1])
        self.job.sync_inter_barrier([14])

        with self.job._if(lid != 0):
            self.job.scalar_wait(0, [15])
            self.job._fn(self.main_struct.var_gather[0])
            self.job._fn(self.main_struct.sync_var_gather_end[0])
        with self.job._else():
            for i in range(len(self.main_struct.sync_var_gather_begin)):
                self.job._set_addr_id_map(i, i + 1)
            self.job.scalar_wait(0, [15])

            for k in self.main_struct.sync_var_gather_begin:
                self.job._fn(k)

            self.job.scalar_wait(0, [15])
            self.job._fn(self.main_struct.global_reduce_var[0])
            self.job.scalar_wait(0, [15])
            for k in self.main_struct.noc_move_var:
                self.job._fn(k)

            self.job.scalar_wait(0, [15])
            self.job._restore_map(16)

        self.job._fn(self.main_struct.adds_rsqrt_mul[0])
        self.job._fn(self.main_struct.load_weight[0])
        self.job._fn(self.main_struct.load_bias[0])

        if C2 > 1:
            self.job.set_addr_generator(self.addr_gen_list[2])

        with self.job._for(reduce_i, 0, reduce_i < C2, 1):
            if C2 > 1:
                self.job._fn(self.main_struct.load[2])
            for i, _ in enumerate(self.main_struct.mul_weight):
                self.job._fn(self.main_struct.mul_weight[i])
                self.job._fn(self.main_struct.add_bias[i])
                self.job._fn(self.main_struct.store[i])
            self.job.scalar_wait(False, [14])

        # self.job.scalar_wait(False, [4])
        self.job._fn(self.main_struct.sync_debug[0])

        with self.job._if(lid == 0):
            self.job.set_inter_barrier_semaphore(6, 1)

        return self.job

    def __single_tile__(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.alloc_l2()
        sch = VecSchedule()
        lid = Var('lid', SHType.int32)
        cond = True if len(self.tensor_in_list) == 3 else False
        # parallel tile axis.
        self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], (1, *self.tensor_in_list[0].shape[1:]))
        if cond:
            self.tensor_in_list[1] = sch.reshape(self.tensor_in_list[1], (1, *self.tensor_in_list[1].shape[1:]))
            self.tensor_in_list[2] = sch.reshape(self.tensor_in_list[2], (1, *self.tensor_in_list[2].shape[1:]))
        self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], (1, *self.tensor_out_list[0].shape[1:]))

        T, C1, B, C2 = self.tensor_in_list[0].shape
        w_input = self.tensor_in_list[0].ele_bytes
        max_B = 32 * 1024 * 4 // (C1 * C2 * 4)
        max_B = min(B, max_B)
        if max_B != B:
            max_B = math.gcd(max_B, B)
            assert max_B * C2 * C1 * 4 > 32 * 1024, "Tilling batch is too small, need process remainder."

        t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_B)
        t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, max_B)
        t_in = sch.c_map_remap(t_in, 2, 4, [0, 1, 2, 3])
        l_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B)
        s_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B)
        s_s_info.tcm_region = self.tensor_out_list[0].tcm_region
        # attrs
        m1_attrs = {'broadcast': 'm_packed'}
        n_attrs = {'broadcast': 'n'}
        sum_attrs = {'axis': -2}
        # load
        k_l_in, t_l_in = sch.load_pattern(t_in, self.block_0[0], l_s_info)
        # reduce sum
        _s = t_l_in.shape
        _reduce_src = sch.reshape(t_l_in, (_s[1] * _s[2], _s[3]), 0)
        k_reduce_c2, t_reduce_c2 = sch.reduce(ReduceSumKernel, _reduce_src, self.block_2[0], SHType.fp32)
        t_reduce_c2 = sch.reshape(t_reduce_c2, (_s[1], _s[2]), 1)
        k_reduce_c1, t_reduce_c1 = sch.reduce(ReduceSumKernel, t_reduce_c2, self.block_2[1], SHType.fp32, attrs=sum_attrs)
        # mean
        _scalar = self.tensor_in_list[0].clone(scalar=1 / self.attrs[VectorAttrs.num_channels])
        k_mean, t_mean = sch.compute(MulsKernel, [t_reduce_c1, _scalar], self.block_3[0])
        # molecule
        kl_molecule, tl_molecule = [], []
        in_parts = sch.split(t_l_in, 1, 1)  # sch.split unsuport split axis auto. need remape addr as fllow.
        for idx, in_part in enumerate(in_parts):
            in_part = in_part.clone(addr=t_l_in.addr + idx * max_B // 4 * 2 * C2)
            in_part = sch.c_map_remap(in_part, 2)
            out_addr = self.block_1[0] + idx * 4 * max_B // 4 * C2
            k_molecule, t_molecule = sch.compute(SubKernel, [in_part, t_mean], out_addr, SHType.fp32, attrs=m1_attrs)
            kl_molecule.append(k_molecule)
            tl_molecule.append(t_molecule)
        t_molecule = sch.concat(tl_molecule, 1, self.block_1[0])
        # pow
        k_pow, t_pow = sch.compute(PowKernel, [t_molecule], self.block_0[0])
        # reduce pow
        _pow_reduce_src = sch.reshape(t_pow, (_s[1] * _s[2], _s[3]), 0)
        k_pow_reduce_c2, t_pow_reduce_c2 = sch.reduce(ReduceSumKernel, _pow_reduce_src, self.block_2[0])
        t_pow_reduce_c2 = sch.reshape(t_pow_reduce_c2, (_s[1], _s[2]), 1)
        k_pow_reduce_c1, t_pow_reduce_c1 = sch.reduce(ReduceSumKernel, t_pow_reduce_c2, self.block_2[1], attrs=sum_attrs)
        # rsqrt(var + eps)
        _eps = self.tensor_out_list[0].clone(scalar=self.attrs[VectorAttrs.eps])
        k_denominator, t_denominator = sch.compute(RMSMulsAddsRsqrtKernel, [t_pow_reduce_c1, _scalar, _eps], self.block_2[0])
        s_w_b_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        load_attrs = {'rdma_mode': 'broadcast'}
        if cond:
            k_load_w, t_w = sch.load_pattern(self.tensor_in_list[1], self.block_2[1], s_w_b_info, load_attrs)
            k_load_b, t_b = sch.load_pattern(self.tensor_in_list[2], self.block_2[1] + self.tensor_in_list[1].size, s_w_b_info, load_attrs)
        # (molecule / denominator) * weight + bias
        kl_res, tl_res = [], []
        molecule_part = sch.split(t_molecule, 1, 1)
        if cond:
            weight_part = sch.split(t_w, 1, 1)
            bias_part = sch.split(t_b, 1, 1)
        for idx, molecule in enumerate(molecule_part):
            iter_stride = 4 * max_B // 4 * C2
            out_addr = self.block_0[0] + idx * iter_stride
            molecule = molecule.clone(addr=t_molecule.addr + idx * iter_stride)
            k_norm, t_norm = sch.compute(MulKernel, [molecule, t_denominator], out_addr, attrs=m1_attrs)
            out_addr = self.block_3[0] + idx * iter_stride
            if cond:
                k_mul_weight, t_mul_weight = sch.compute(MulKernel, [t_norm, weight_part[idx]], out_addr, attrs=n_attrs)

            iter_stride = 2 * max_B // 4 * C2
            out_addr = self.block_0[0] + idx * iter_stride
            if cond:
                k_add_bias, t_add_bias = sch.compute(AddKernel, [t_mul_weight, bias_part[idx]],
                                                     out_addr,
                                                     attrs=n_attrs,
                                                     dst_dtype=self.tensor_out_list[0].dtype)
                kl_res.extend([k_norm, k_mul_weight, k_add_bias])
                tl_res.append(t_add_bias)
            else:
                kl_res.extend([k_norm])
                tl_res.append(t_norm)

        t_res = sch.concat(tl_res, 1, self.block_0[0])

        k_store, t_ = sch.store_pattern(t_res, self.tensor_out_list[0].addr, s_s_info)
        # sync
        if cond:
            exec_queue = [
                k_l_in, k_reduce_c2, k_reduce_c1, k_mean, *kl_molecule, k_pow, k_pow_reduce_c2, k_pow_reduce_c1, k_denominator, k_load_w, k_load_b,
                *kl_res, k_store
            ]
        else:
            exec_queue = [
                k_l_in, k_reduce_c2, k_reduce_c1, k_mean, *kl_molecule, k_pow, k_pow_reduce_c2, k_pow_reduce_c1, k_denominator, *kl_res, k_store
            ]
        debug_queue = [k_l_in, k_reduce_c2, k_reduce_c1, k_mean, *kl_molecule, k_pow, k_pow_reduce_c2, k_pow_reduce_c1]

        # exec_queue = debug_queue
        for id, k in enumerate(exec_queue):
            k.set_wbarrier([id % 14])
            k.set_sbarrier([(id + 1) % 14])

        k_l_in.set_wbarrier([14])
        k_store.set_sbarrier([14])
        # for debug
        # debug_queue[-1].set_sbarrier([14])

        # lower
        self.job.scalar_wait(False, self.wbarrier)
        self.job.set_addr_generator(t_in_addr_gen)
        self.job.set_addr_generator(t_out_addr_gen)
        i = Var('i', dtype=SHType.int32)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < B // min(max_B, B), 1):
            for k in exec_queue:
                self.job._fn(k)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)

        return self.job

    def __gen_kernel_exec__(self, t_in, max_batch, tile_num, channel_diff, with_weight_bias, only_weight, out_addr, lid: Var, info_ld: SplitInfo,
                            info_sv: SplitInfo, sch: VecSchedule):
        #k_load_in
        k_load_in, t_load_in = sch.load_pattern(t_in, self.block_0[0], info_ld)
        #k_trans
        k_trans, t_trans = sch.trans(t_load_in, self.block_0[1], [0, 2, 1, 3])
        T, C1, B, C2 = self.tensor_in_list[0].shape

        t_in_all = sch.reshape(t_trans, (T, t_trans.shape[1], self.prod(t_trans.shape[2:])))

        #k_reduce
        k_reduce, t_reduce = sch.reduce(ReduceSumKernel, t_in_all, self.block_1[0], SHType.fp32)
        t_reduce = sch.reshape(t_reduce, (T, t_reduce.shape[-2]))

        shape_rem = B % max_batch
        ele_bytes = t_reduce.ele_bytes
        b = t_in.shape[-2]
        if b // 4 * 2 % 128 != 0:
            _, t_reduce = sch.pad(t_reduce, -1, (t_reduce.shape[-1] // 4 * ele_bytes + 127) // 128 * 128 // ele_bytes * 4)

        sum_addr = self.block_1[1] + lid * (t_reduce.shape[-1] // 4 * ele_bytes)
        #k_cp_sum
        k_cp_sum, t_cp_sum = sch.copy(t_reduce, sum_addr)
        t_reduce = sch.split_to_c(t_reduce)
        #k_a2a
        k_a2a, t_a2a = sch.noc_write(t_reduce, sum_addr, NocKind.noc_broadcast, strides=t_reduce.strides)
        t_a2a = sch.concat([t_a2a], 0, self.block_1[1], ConcatMode.concat_tile)
        t_a2a = sch.clear_strides(t_a2a)

        #k_sum_t
        k_sum_t, t_sum_t = sch.reduce(ReduceSumKernel, t_a2a, self.block_1[0], attrs={'axis': -2})

        _scalar = self.tensor_out_list[0].clone(scalar=1 / self.attrs[VectorAttrs.num_channels])

        if b // 4 * 2 % 128 != 0:
            _, t_sum_t = sch.depad(t_sum_t, -1, b)

        t_sum_t = sch.reshape(t_sum_t, (4, t_sum_t.shape[-1] // 4), 0)
        #k_mean
        k_mean, t_mean = sch.compute(MulsKernel, [t_sum_t, _scalar], self.block_0[0])
        t_mean = sch.reshape(t_mean, (1, self.prod(t_mean.shape), 1), 1)
        #k_sub
        k_sub, t_sub = sch.compute(SubKernel, [t_in_all, t_mean], self.block_3[1], SHType.fp32, attrs={'broadcast': 'm_packed'})
        #k_pow
        k_pow, t_pow = sch.compute(PowKernel, [t_sub], self.block_2[0])
        #k_var_sum
        k_var_sum, t_var_sum = sch.reduce(ReduceSumKernel, t_pow, self.block_3[0], SHType.fp32)
        t_var_sum = sch.reshape(t_var_sum, (T, t_var_sum.shape[-2]))

        if b // 4 * 2 % 128 != 0:
            _, t_var_sum = sch.pad(t_var_sum, -1, (t_reduce.shape[-1] // 4 * 4 + 127) // 128 * 128 // 4 * 4)

        if b // 4 * 2 % 128 != 0:
            var_begin_addr = self.block_1[0]
        else:
            var_begin_addr = self.block_0[1]

        var_sum_addr = var_begin_addr + lid * (t_var_sum.shape[-1] // 4 * t_var_sum.ele_bytes)
        #k_cp_var_sum
        k_cp_var_sum, t_cp_var_sum = sch.copy(t_var_sum, var_sum_addr)
        t_var_sum = sch.split_to_c(t_var_sum)

        #k_var_a2a
        k_var_a2a, t_var_a2a = sch.noc_write(t_var_sum, var_sum_addr, NocKind.noc_broadcast, strides=t_var_sum.strides)
        t_var_a2a = sch.concat([t_var_a2a], 0, var_begin_addr, ConcatMode.concat_tile)
        t_var_a2a = sch.reshape(t_var_a2a, (4, tile_num, t_var_a2a.shape[-1] // 4), 0)
        t_var_a2a = sch.clear_strides(t_var_a2a)

        #k_var_sum_t
        k_var_sum_t, t_var_sum_t = sch.reduce(ReduceSumKernel, t_var_a2a, self.block_3[0], attrs={'axis': -2})
        k_mean_pow = None
        k_mul_n = None
        k_sub_n = None
        if channel_diff != 0:
            #k_mean_pow
            k_mean_pow, t_mean_pow = sch.compute(PowKernel, [t_mean], self.block_0[1])
            n = _scalar.clone(scalar=channel_diff)
            #k_mul_n
            k_mul_n, t_mul_n = sch.compute(MulsKernel, [t_mean_pow, n], self.block_0[0])
            #k_sub_n
            k_sub_n, t_var_sum_t = sch.compute(SubKernel, [t_var_sum_t, t_mul_n], self.block_0[1])
        if b // 4 * 2 % 128 != 0:
            _, t_var_sum_t = sch.depad(t_var_sum_t, -1, b // 4)

        eps = _scalar.clone(scalar=self.attrs['eps'])
        #k_var_eps_rsqrt
        k_var_eps_rsqrt, t_var_eps_rsqrt = sch.compute(RMSMulsAddsRsqrtKernel, [t_var_sum_t, _scalar, eps], self.block_1[0])
        t_var_eps_rsqrt = sch.reshape(t_var_eps_rsqrt, (1, 4 * t_var_eps_rsqrt.shape[-1], 1), 1)
        #k_res
        k_res, t_res = sch.compute(MulKernel, [t_sub, t_var_eps_rsqrt],
                                   self.block_2[0],
                                   self.tensor_in_list[0].dtype,
                                   attrs={'broadcast': 'm_packed'})
        # breakpoint()
        k_load_bias = None
        k_add_bias = None
        k_load_weight = None
        k_mul_weight = None
        if with_weight_bias:
            s_w_b_info = SplitInfo(LayoutKind.ELEMENT_WISE)
            load_attrs = {'rdma_mode': 'broadcast'}
            broadcast_attrs = {'broadcast': 'n',"alloc_new":True}
            broadcast_attrs_add = {'broadcast': 'n',"alloc_new":True,"vvv_op":"Add"}
            #k_load_weight
            k_load_weight, t_weight = sch.load_pattern(self.tensor_in_list[1], self.block_0[0], s_w_b_info, load_attrs)
            if not only_weight:
                #k_load_bias
                k_load_bias, t_bias = sch.load_pattern(self.tensor_in_list[2], self.block_0[1], s_w_b_info, load_attrs)
                #k_mul_weight
                k_mul_weight, t_mul_weight = sch.compute(MulKernel, [t_res, t_weight], self.block_3[0], attrs=broadcast_attrs)
                #k_add_bias
                k_add_bias, t_res = sch.compute(AddKernel, [t_mul_weight, t_bias], self.block_1[0], attrs=broadcast_attrs_add)
            else:
                #k_mul_weight
                k_mul_weight, t_res = sch.compute(MulKernel, [t_res, t_weight], self.block_1[0], attrs=broadcast_attrs)
            t_res = sch.reshape(t_res, (1, t_res.shape[1], C1, C2))
        else:
            t_res = sch.reshape(t_res, (1, t_res.shape[1], C1, C2))

        #k_trans_b
        k_trans_b, t_trans_b = sch.trans(t_res, self.block_3[0], [0, 2, 1, 3])
        #k_store
        k_store, _ = sch.store_pattern(t_trans_b, out_addr, info_sv)

        #sync
        exec_pip = [k_load_in, k_trans, k_reduce, k_a2a, k_cp_sum, k_sum_t]
        for i, k in enumerate(exec_pip):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])

        k_load_in.set_wbarrier([14])
        k_a2a.set_inter_sbarrier([6])
        k_mean.set_wbarrier(exec_pip[-1].sbarrier)
        k_mean.set_sbarrier([(exec_pip[-1].sbarrier[0] + 1) % 14])
        k_sub.set_wbarrier(k_mean.sbarrier)
        k_sub.set_sbarrier([(k_mean.sbarrier[0] + 1) % 14])
        k_pow.set_wbarrier(k_sub.sbarrier)
        k_pow.set_sbarrier([(k_sub.sbarrier[0] + 1) % 14])
        k_var_sum.set_wbarrier(k_pow.sbarrier)
        k_var_sum.set_sbarrier([(k_pow.sbarrier[0] + 1) % 14])
        k_var_a2a.set_wbarrier(k_var_sum.sbarrier)
        k_var_a2a.set_sbarrier([(k_var_sum.sbarrier[0] + 1) % 14])
        k_var_a2a.set_inter_sbarrier([9])
        k_cp_var_sum.set_wbarrier(k_var_a2a.sbarrier)
        k_cp_var_sum.set_sbarrier([(k_var_a2a.sbarrier[0] + 1) % 14])
        k_var_sum_t.set_wbarrier(k_cp_var_sum.sbarrier)
        k_var_sum_t.set_sbarrier([(k_cp_var_sum.sbarrier[0] + 1) % 14])

        if channel_diff != 0:
            k_mean_pow.set_wbarrier(k_var_sum_t.sbarrier)
            k_mean_pow.set_sbarrier([(k_var_sum_t.sbarrier[0] + 1) % 14])
            k_mul_n.set_wbarrier(k_mean_pow.sbarrier)
            k_mul_n.set_sbarrier([(k_mean_pow.sbarrier[0] + 1) % 14])
            k_sub_n.set_wbarrier(k_mul_n.sbarrier)
            k_sub_n.set_sbarrier([(k_mul_n.sbarrier[0] + 1) % 14])
            k_var_eps_rsqrt.set_wbarrier(k_sub_n.sbarrier)
            k_var_eps_rsqrt.set_sbarrier([(k_sub_n.sbarrier[0] + 1) % 14])
        else:
            k_var_eps_rsqrt.set_wbarrier(k_var_sum_t.sbarrier)
            k_var_eps_rsqrt.set_sbarrier([(k_var_sum_t.sbarrier[0] + 1) % 14])
        k_res.set_wbarrier(k_var_eps_rsqrt.sbarrier)
        k_res.set_sbarrier([(k_var_eps_rsqrt.sbarrier[0] + 1) % 14])

        if with_weight_bias:
            k_load_weight.set_wbarrier(k_res.sbarrier)
            k_load_weight.set_sbarrier([(k_res.sbarrier[0] + 1) % 14])
            if not only_weight:
                k_load_bias.set_wbarrier(k_load_weight.sbarrier)
                k_load_bias.set_sbarrier([(k_load_weight.sbarrier[0] + 1) % 14])
                k_mul_weight.set_wbarrier(k_load_bias.sbarrier)
                k_mul_weight.set_sbarrier([(k_load_bias.sbarrier[0] + 1) % 14])
                k_add_bias.set_wbarrier(k_mul_weight.sbarrier)
                k_add_bias.set_sbarrier([(k_mul_weight.sbarrier[0] + 1) % 14])
                k_trans_b.set_wbarrier(k_add_bias.sbarrier)
                k_trans_b.set_sbarrier([(k_add_bias.sbarrier[0] + 1) % 14])
            else:
                k_mul_weight.set_wbarrier(k_load_weight.sbarrier)
                k_mul_weight.set_sbarrier([(k_load_weight.sbarrier[0] + 1) % 14])
                k_trans_b.set_wbarrier(k_mul_weight.sbarrier)
                k_trans_b.set_sbarrier([(k_mul_weight.sbarrier[0] + 1) % 14])
        else:
            k_trans_b.set_wbarrier(k_res.sbarrier)
            k_trans_b.set_sbarrier([(k_res.sbarrier[0] + 1) % 14])
        k_store.set_wbarrier(k_trans_b.sbarrier)
        k_store.set_sbarrier(k_load_in.wbarrier)

        return [
            k_load_in, k_trans, k_reduce, k_cp_sum, k_a2a, k_sum_t, k_mean, k_sub, k_pow, k_var_sum, k_cp_var_sum, k_var_a2a, k_var_sum_t, k_mean_pow,
            k_mul_n, k_sub_n, k_var_eps_rsqrt, k_res, k_load_weight, k_load_bias, k_mul_weight, k_add_bias, k_trans_b, k_store
        ]

    def __core_for_52tile_new__(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.alloc_l2()
        sch = VecSchedule()
        lid = Var('lid', SHType.int32)
        with_weight_bias = True if len(self.tensor_in_list) != 1 else False
        only_weight = True if len(self.tensor_in_list) == 2 else False
        tile_num = self.tensor_in_list[0].shape[0]
        if len(self.tensor_in_list[0].shape) == 5:
            _s = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], [_s[0], _s[1], _s[2] * _s[3], _s[4]])
            self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], self.tensor_in_list[0].shape)
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, *self.tensor_in_list[0].shape[1:]))
        if with_weight_bias:
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(1, self.prod(self.tensor_in_list[1].shape[1:])))
            if not only_weight:
                self.tensor_in_list[2] = self.tensor_in_list[2].clone(shape=(1, self.prod(self.tensor_in_list[2].shape[1:])))

        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)
        T, C1, B, C2 = self.tensor_in_list[0].shape
        real_channel_num = tile_num * C1 * C2
        channel_num = self.attrs[VectorAttrs.num_channels]
        channel_difference = real_channel_num - channel_num
        max_batch = 32 * 1024 * 4 // (C1 * C2 * 4)
        if max_batch < B:
            if max_batch % 2 != 0 and max_batch > 256:
                max_batch = 256
            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_batch)
            t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, max_batch)
            t_in = sch.c_map_remap(t_in, 2, 4, [0, 1, 2, 3])
            l_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B)
            s_s_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B)

            #rem
            l_rem_info = SplitInfo(LayoutKind.K16, [2], before_tilling=B, out_tile_axis=2)
            s_rem_info = SplitInfo(LayoutKind.K16, [2], before_tilling=B, out_tile_axis=2)
        else:
            t_in = self.tensor_in_list[0]
            t_out = self.tensor_out_list[0]
            l_s_info = SplitInfo(LayoutKind.K16, [2])
            s_s_info = SplitInfo(LayoutKind.K16, [2])
            # #rem
            l_rem_info = SplitInfo(LayoutKind.K16, [2])
            s_rem_info = SplitInfo(LayoutKind.K16, [2])
        s_s_info.tcm_region = self.tensor_out_list[0].tcm_region
        s_rem_info.tcm_region = self.tensor_out_list[0].tcm_region

        shape_rem = B % max_batch
        tcm_addr_offset = B // max_batch * max_batch * 16 * t_in.ele_bytes
        t_in_rem = t_in.clone(shape=(1, C1, shape_rem, C2), addr=t_in.addr + tcm_addr_offset)

        exec_id_loop = self.__gen_kernel_exec__(t_in, max_batch, tile_num, channel_difference, with_weight_bias, only_weight,
                                                self.tensor_out_list[0].addr, lid, l_s_info, s_s_info, sch)

        if shape_rem != 0:
            out_res_addr = self.tensor_out_list[0].addr + tcm_addr_offset // t_in.ele_bytes * t_out.ele_bytes
            exec_id_rem = self.__gen_kernel_exec__(t_in_rem, max_batch, tile_num, channel_difference, with_weight_bias, only_weight, out_res_addr,
                                                   lid, l_rem_info, s_rem_info, sch)

        #lower
        i = Var('i', dtype=SHType.int32)
        self.job.set_inter_barrier_semaphore(6, tile_num - 1)
        self.job.set_inter_barrier_semaphore(7, tile_num - 1)
        self.job.set_inter_barrier_semaphore(9, tile_num - 1)
        self.job.set_inter_barrier_semaphore(10, tile_num - 1)
        if max_batch < B:
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < B // max_batch, 1):
            self.job._fn(exec_id_loop[0])
            self.job._fn(exec_id_loop[1])
            self.job._fn(exec_id_loop[2])
            self.job.scalar_wait(False, exec_id_loop[2].sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([7])
            self.job.scalar_wait(True, [7])
            self.job.scalar_set(exec_id_loop[2].sbarrier)
            self.job._fn(exec_id_loop[4])
            self.job.scalar_wait(True, [6])
            self.job._fn(exec_id_loop[3])
            self.job._fn(exec_id_loop[5])
            self.job._fn(exec_id_loop[6])
            self.job._fn(exec_id_loop[7])
            self.job.scalar_wait(False, exec_id_loop[7].sbarrier)
            self.job.scalar_set(exec_id_loop[7].sbarrier)
            self.job._fn(exec_id_loop[8])
            self.job._fn(exec_id_loop[9])
            self.job.scalar_wait(False, exec_id_loop[9].sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([10])
            self.job.scalar_wait(True, [10])
            self.job.scalar_set(exec_id_loop[9].sbarrier)
            self.job._fn(exec_id_loop[11])
            self.job.scalar_wait(True, [9])
            self.job._fn(exec_id_loop[10])
            self.job._fn(exec_id_loop[12])
            if channel_difference != 0:
                self.job._fn(exec_id_loop[13])
                self.job._fn(exec_id_loop[14])
                self.job._fn(exec_id_loop[15])
            self.job._fn(exec_id_loop[16])
            self.job.scalar_wait(False, exec_id_loop[16].sbarrier)
            self.job.scalar_set(exec_id_loop[16].sbarrier)
            self.job._fn(exec_id_loop[17])
            self.job.scalar_wait(False, exec_id_loop[17].sbarrier)
            self.job.scalar_set(exec_id_loop[17].sbarrier)
            if with_weight_bias:
                self.job._fn(exec_id_loop[18])
                if not only_weight:
                    self.job._fn(exec_id_loop[19])
                    self.job._fn(exec_id_loop[20])
                    self.job.scalar_wait(False, exec_id_loop[20].sbarrier)
                    self.job.scalar_set(exec_id_loop[20].sbarrier)
                    self.job._fn(exec_id_loop[21])
                else:
                    self.job._fn(exec_id_loop[20])

            self.job._fn(exec_id_loop[22])
            self.job._fn(exec_id_loop[23])

        #rem
        if shape_rem != 0:
            self.job._fn(exec_id_rem[0])  # k_l_in
            self.job._fn(exec_id_rem[1])  # k_trans
            self.job._fn(exec_id_rem[2])  # k_reduce
            self.job.scalar_wait(False, exec_id_rem[2].sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([7])
            self.job.scalar_wait(True, [7])
            self.job.scalar_set(exec_id_rem[2].sbarrier)
            self.job._fn(exec_id_rem[4])  # k_a2a
            self.job.scalar_wait(True, [6])
            self.job._fn(exec_id_rem[3])  # k_cp_sum
            self.job._fn(exec_id_rem[5])  # k_sum_t
            self.job._fn(exec_id_rem[6])  # k_mean
            self.job._fn(exec_id_rem[7])  # k_sub
            self.job.scalar_wait(False, exec_id_rem[7].sbarrier)
            self.job.scalar_set(exec_id_rem[7].sbarrier)
            self.job._fn(exec_id_rem[8])  # k_pow
            self.job._fn(exec_id_rem[9])  # k_var_sum
            self.job.scalar_wait(False, exec_id_rem[9].sbarrier)
            self.job.set_scalar_addr_id(6)
            self.job.scalar_set_inter_barrier([10])
            self.job.scalar_wait(True, [10])
            self.job.scalar_set(exec_id_rem[9].sbarrier)
            self.job._fn(exec_id_rem[11])  # k_var_a2a
            self.job.scalar_wait(True, [9])
            self.job._fn(exec_id_rem[10])  # k_var_sum
            self.job._fn(exec_id_rem[12])  # k_var_sum_t
            if channel_difference != 0:
                self.job._fn(exec_id_rem[13])  # k_mean_pow
                self.job._fn(exec_id_rem[14])  # k_mul_n
                self.job._fn(exec_id_rem[15])  # k_sub_n
            self.job._fn(exec_id_rem[16])  # k_var_eps_rsqrt
            self.job.scalar_wait(False, exec_id_rem[16].sbarrier)
            self.job.scalar_set(exec_id_rem[16].sbarrier)
            self.job._fn(exec_id_rem[17])  # k_res
            self.job.scalar_wait(False, exec_id_rem[17].sbarrier)
            self.job.scalar_set(exec_id_rem[17].sbarrier)
            if with_weight_bias:
                self.job._fn(exec_id_rem[18])  # k_load_weight
                self.job.scalar_wait(False, exec_id_rem[18].sbarrier)
                self.job.scalar_set(exec_id_rem[18].sbarrier)
                if not only_weight:
                    self.job._fn(exec_id_rem[19])  # k_load_bias
                    self.job._fn(exec_id_rem[20])  # k_mul_weight
                    self.job.scalar_wait(False, exec_id_rem[20].sbarrier)
                    self.job.scalar_set(exec_id_rem[20].sbarrier)
                    self.job._fn(exec_id_rem[21])  # k_add_bias
                else:
                    self.job._fn(exec_id_rem[20])  # k_mul_weight
                    self.job.scalar_wait(False, exec_id_rem[20].sbarrier)
                    self.job.scalar_set(exec_id_rem[20].sbarrier)

            self.job._fn(exec_id_rem[22])  # k_trans_b
            self.job._fn(exec_id_rem[23])  # k_store

        self.job.scalar_wait(False, [14])
        self.job.set_inter_barrier_semaphore(6, 1)
        self.job.set_inter_barrier_semaphore(7, 1)
        self.job.set_inter_barrier_semaphore(9, 1)
        self.job.set_inter_barrier_semaphore(10, 1)
        self.job.scalar_set(self.sbarrier)

        return self.job

    def __lower_52tile__(self):
        if self.tensor_in_list[0].shape[0] == 48 and VectorAttrs.axis in self.attrs:
            if VectorAttrs.split_stride in self.attrs and \
               self.attrs[VectorAttrs.split_stride] != 1:
                raise RuntimeError
            else:  # norm in one tile.
                return self.__single_tile__()
        else:
            # return self.__core_for_52tile__()
            return self.__core_for_52tile_new__()

    def lower(self):
        return self.__lower_52tile__()
