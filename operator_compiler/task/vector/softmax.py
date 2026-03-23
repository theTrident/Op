from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind, ConcatMode
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, K16Shape, SplitInfo

from AGOPS.utility import L2, ParallelDataMap, Var, SHType
from AGOPS.operator_compiler.kernel import (SoftmaxKernel, ReduceMaxKernel, RecMulKernel, SubExpKernel, ReduceSumKernel)


class SoftmaxTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.mode = self.attrs['mode'] if 'mode' in self.attrs else ''
        self.tile_num = 0

    def alloc_l2(self):
        self.input_space = [i * L2.L2_GROUP_SIZE for i in range(3)]
        self.output_space = [(i + 3) * L2.L2_GROUP_SIZE for i in range(3)]
        self.temp_space = [(i + 3 * 2) * L2.L2_GROUP_SIZE for i in range(2)]

    # self.temp_1 = [L2.L2_GROUP_SIZE]
    # self.temp_2 = [L2.L2_GROUP_SIZE * 3]

    def shape_norm(self):
        assert len(self.tensor_in_list[0].shape) == 4, '[vec][softmax]::only support k16 layout.'
        self.tile_num = self.tensor_in_list[0].shape[0]
        tile_map = self.tensor_in_list[0].tile_map
        split_tile_axis = self.tensor_in_list[0].shape[tile_map.axis] // tile_map.tile_num
        target_shape = K16Shape(split_tile_axis, *self.tensor_in_list[0].shape[tile_map.axis + 1:])
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def lower_lora(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()
        # tillling
        t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, 16)
        t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, 16)

        lid = Var('lid', SHType.int32)
        s_in_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=self.tensor_in_list[0].shape[2])
        s_out_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=self.tensor_in_list[0].shape[2])
        s_out_info.tcm_region = self.tensor_out_list[0].tcm_region

        k_load, t_l2 = sch.load_pattern(t_in, 0, s_in_info)
        k_trans, t_trans = sch.trans(t_l2, self.output_space[0], [0, 2, 1, 3])
        n_in = sch.reshape(t_trans, (1, t_trans.shape.sequence_len, t_trans.shape.k * t_trans.shape.k_16))
        stable_addr = self.temp_space[1]
        k_max, t_max = sch.reduce(ReduceMaxKernel, [n_in], stable_addr, dst_dtype=SHType.fp32)
        _, t_max = sch.pad(t_max, -2, (t_max.shape[-2] // 4 + 31) // 32 * 32 * 4)  # DMA need align at 128B.
        t_max = sch.split_to_c(t_max)
        max_addr = self.temp_space[0] + lid * t_max.shape[-2] // 4 * t_max.ele_bytes
        k_broadcast_max, _ = sch.noc_write(t_max, max_addr, NocKind.noc_broadcast, strides=t_max.strides)
        t_max = sch.clear_strides(t_max)
        k_cp_max, _ = sch.copy(t_max, max_addr)
        partal_max = sch.concat([t_max], 0, self.temp_space[0], ConcatMode.concat_tile)
        partal_max = sch.reshape(partal_max, (partal_max.shape[:-1]))
        k_globalmax, t_global_max = sch.reduce(ReduceMaxKernel, [partal_max], self.temp_space[1], attrs={'axis': -2})
        _, t_global_max = sch.depad(t_global_max, -1, 16)  # tilling sz is 16(4 core).
        k_sub_exp, t_sub = sch.compute(SubExpKernel, [t_trans, t_global_max], self.input_space[0])
        t_sum = sch.reshape(t_sub, (*t_sub.shape[:2], self.prod(t_sub.shape[2:])))
        k_sum, t_sum = sch.reduce(ReduceSumKernel, [t_sum], stable_addr, dst_dtype=SHType.fp32)
        _, t_sum = sch.pad(t_sum, -2, (t_sum.shape[-2] // 4 + 31) // 32 * 32 * 4)  # DMA need align at 128B.
        t_sum = sch.split_to_c(t_sum)
        k_broadcast_sum, _ = sch.noc_write(t_sum, max_addr, NocKind.noc_broadcast, strides=t_sum.strides)
        t_sum = sch.clear_strides(t_sum)
        k_cp_sum, _ = sch.copy(t_sum, max_addr)
        partal_sum = sch.concat([t_sum], 0, self.temp_space[0], ConcatMode.concat_tile)
        partal_sum = sch.reshape(partal_sum, (partal_sum.shape[:-1]))
        k_globalsum, t_global_sum = sch.reduce(ReduceSumKernel, [partal_sum], self.temp_space[1], attrs={'axis': -2})
        _, t_global_sum = sch.depad(t_global_max, -1, 16)  # tilling sz is 16(4 core).
        k_res, t_res = sch.compute(RecMulKernel, [t_sub, t_global_sum], self.output_space[0], dst_dtype=self.tensor_out_list[0].dtype)
        k_trans_back, t_trans_back = sch.trans(t_res, self.input_space[0], [0, 2, 1, 3])
        k_store, _ = sch.store_pattern(t_trans_back, self.tensor_out_list[0].addr, s_out_info)

        # sync
        for i, k in enumerate([k_load, k_trans, k_max]):
            k.set_wbarrier([i])
            k.set_sbarrier([i + 1])

        k_load.set_wbarrier([14])

        k_broadcast_max.set_wbarrier([k_max.sbarrier[0]])
        k_broadcast_max.set_sbarrier([(k_max.sbarrier[0] + 1) % 14])
        k_broadcast_max.set_inter_sbarrier([6])

        k_cp_max.set_wbarrier([k_broadcast_max.sbarrier[0]])
        k_cp_max.set_sbarrier([(k_broadcast_max.sbarrier[0] + 1) % 14])

        k_globalmax.set_wbarrier([k_cp_max.sbarrier[0]])
        k_globalmax.set_sbarrier([(k_cp_max.sbarrier[0] + 1) % 14])

        k_sub_exp.set_wbarrier([k_globalmax.sbarrier[0]])
        k_sub_exp.set_sbarrier([(k_globalmax.sbarrier[0] + 1) % 14])

        k_sum.set_wbarrier([k_sub_exp.sbarrier[0]])
        k_sum.set_sbarrier([(k_sub_exp.sbarrier[0] + 1) % 14])

        k_broadcast_sum.set_wbarrier([k_sum.sbarrier[0]])
        k_broadcast_sum.set_sbarrier([(k_sum.sbarrier[0] + 1) % 14])
        k_broadcast_sum.set_inter_sbarrier([7])

        k_cp_sum.set_wbarrier([k_broadcast_sum.sbarrier[0]])
        k_cp_sum.set_sbarrier([(k_broadcast_sum.sbarrier[0] + 1) % 14])

        k_globalsum.set_wbarrier([k_cp_sum.sbarrier[0]])
        k_globalsum.set_sbarrier([(k_cp_sum.sbarrier[0] + 1) % 14])

        k_res.set_wbarrier([k_globalsum.sbarrier[0]])
        k_res.set_sbarrier([(k_globalsum.sbarrier[0] + 1) % 14])

        k_trans_back.set_wbarrier([k_res.sbarrier[0]])
        k_trans_back.set_sbarrier([(k_res.sbarrier[0] + 1) % 14])

        k_store.set_wbarrier([k_trans_back.sbarrier[0]])
        k_store.set_sbarrier([14])
        # lower
        self.job.set_inter_barrier_semaphore(6, self.tile_num - 1)  # used for global reducemax.
        self.job.set_inter_barrier_semaphore(7, self.tile_num - 1)  # used for global reducesum.

        i = Var('i', dtype=SHType.int32)
        self.job.set_addr_generator(t_in_addr_gen)
        self.job.set_addr_generator(t_out_addr_gen)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < self.tensor_in_list[0].shape.sequence_len // 16, 1):
            for k in [k_load, k_trans, k_max]:
                self.job._fn(k)

            self.job._fn(k_broadcast_max)
            self.job.scalar_wait(True, [6])
            self.job._fn(k_cp_max)
            self.job._fn(k_globalmax)
            self.job._fn(k_sub_exp)
            self.job._fn(k_sum)
            self.job._fn(k_broadcast_sum)
            self.job.scalar_wait(True, [7])
            self.job._fn(k_cp_sum)
            self.job._fn(k_globalsum)
            self.job._fn(k_res)
            self.job._fn(k_trans_back)
            self.job._fn(k_store)

        self.job.scalar_wait(False, [14])
        self.job.set_inter_barrier_semaphore(6, 1)
        self.job.set_inter_barrier_semaphore(7, 1)
        self.job.scalar_set(self.sbarrier)

        return self.job

    def lower(self):
        if self.mode == 'global':
            return self.lower_lora()
        self.alloc_l2()
        sch = VecSchedule()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        tensor_list = self.tile_parallel()
        _, b, h, w = tensor_list[0].shape
        width = tensor_list[0].ele_bytes  # data width
        o_width = self.tensor_out_list[0].ele_bytes
        dst_len = [h * w // 4 * width // L2.DMA_UNITS, L2.CORE_NUM, b, 1]
        dst_str = [1, L2.L2_SIZE // L2.DMA_UNITS, h * w // 4 * width // L2.DMA_UNITS, 0]
        dst_strides = [dst_len, dst_str]

        tcm_dst_len = [h * w // 4 * o_width // L2.DMA_UNITS, L2.CORE_NUM, b, 1]
        tcm_dst_str = [1, L2.L2_SIZE // L2.DMA_UNITS, h * w // 4 * o_width // L2.DMA_UNITS, 0]
        tcm_dst_strides = [tcm_dst_len, tcm_dst_str]
        k_load_in1, t_in1_l2 = sch.load(tensor_list[0], 0, 4, 2, dst_strides=dst_strides)
        if len(self.tensor_in_list) != 1:
            if tensor_list[1].shape[2] == tensor_list[0].shape[2]:
                k_load_in2, t_in2_l2 = sch.load(tensor_list[1], self.input_space[2], 4, 2)
                w_core_map = ParallelDataMap(2, 4, [i for i in range(4)])
            else:
                _w_src_shape = list(tensor_list[1].shape)
                _w_src_shape[-1] = (_w_src_shape[-1] * tensor_list[1].ele_bytes + 127) // 128 * 128 \
                                     // tensor_list[1].ele_bytes
                _w_src = tensor_list[1].clone(shape=_w_src_shape)
                k_load_in2, t_in2_l2 = sch.load(_w_src, self.input_space[2], attrs={'rdma_mode': 'broadcast'})

                w_core_map = ParallelDataMap(0, 4, [i for i in range(4)])

            _scalar = self.tensor_out_list[0].clone(scalar=self.attrs['scalar'])
            _w_src_shape = list(tensor_list[1].shape)
            _w_src_shape[0] = 4
            k_softmax, t_softmax = sch.compute(
                SoftmaxKernel, [t_in1_l2.clone(strides=None), _scalar,
                                t_in2_l2.clone(strides=None, shape=_w_src_shape, core_map=w_core_map)], self.output_space[2])
        else:
            if 'scalar' in self.attrs:
                _scalar = self.tensor_out_list[0].clone(scalar=self.attrs['scalar'])
                k_softmax, t_softmax = sch.compute(SoftmaxKernel, [t_in1_l2.clone(shape=(h, b * w), strides=None, core_map=all_core_map), _scalar],
                                               self.output_space[2],
                                               dst_dtype=self.tensor_out_list[0].dtype)
            else:
                k_softmax, t_softmax = sch.compute(SoftmaxKernel, [t_in1_l2.clone(shape=(h, b * w), strides=None, core_map=all_core_map)],
                                                self.output_space[2],
                                                dst_dtype=self.tensor_out_list[0].dtype)
            l2_src_strides = [[16 * width // 32, b, h // 4, 1], [1, h // 4 * 16 * width // 32, 16 * width // 32, 0]]
            l2_dst_strides = [[16 * o_width // 32, b, h // 4, 1], [1, h // 4 * 16 * o_width // 32, 16 * o_width // 32, 0]]
            k_softmax.tensor_in_list[0].strides = l2_src_strides
            k_softmax.tensor_out_list[0].strides = l2_dst_strides
        # addr_gen = AddrGenerator(EngineName.rdma, 0, tensor_list[0].addr, 1, [b], [h * w * width])
        # addr_gen_out = AddrGenerator(EngineName.wdma, 0, tensor_list[-1].addr, 1, [b], [h * w * width])

        # in_tile_B = tensor_list[0].clone(shape=(h, w), addr_generator=addr_gen, addr=0)
        # k_load_in1, in1 = sch.load(in_tile_B, self.input_space[0], 4, 0)

        # in1_per_core = in1.clone(shape=(h//4, w), strides=None) # expression single core.
        # after_tile_m = sch.split(in1_per_core, 0, 1) # tile m to 1.

        # softmax_pip = []
        # for i, t in enumerate(after_tile_m):
        #     k, _ = sch.compute(SoftmaxKernel, [t.clone(shape=(4, w))], self.output_space[0] + i * w * width)
        #     softmax_pip.append(k)

    # , addr_generator=addr_gen_out
    # k_store, _ = sch.store(tensor_list[-1].clone(shape=in_tile_B.shape),
    # self.output_space[0], 4, 0)
        k_store, _ = sch.store(tensor_list[-1], self.output_space[2], 4, 0)
        k_store.tensor_in_list[0].strides = tcm_dst_strides
        # sync
        if len(self.tensor_in_list) != 1:
            pip = [k_load_in1, k_load_in2, k_softmax, k_store]
        else:
            pip = [k_load_in1, k_softmax, k_store]

        for i, k in enumerate(pip):
            k.set_sbarrier([(i + 1) % 14])
            k.set_wbarrier([(i % 14)])

        pip[0].set_wbarrier(self.wbarrier)
        pip[-1].set_sbarrier(self.sbarrier)
        # sync_for_loop = SyncKernel('sync_for_loop')
        # sync_for_loop.construct([], [], {})
        # sync_for_loop.set_wbarrier(self.wbarrier)
        # sync_for_loop.set_sbarrier([14])

        # k_load_in1.set_wbarrier([14])
        # k_load_in1.set_sbarrier([1])
        # for i, k in enumerate(softmax_pip):
        #     k.set_wbarrier([(1 + i) % 14])
        #     k.set_sbarrier([(2 + i) % 14])

        # k_store.set_wbarrier(softmax_pip[-1].sbarrier)
        # k_store.set_sbarrier([14])

        # sync_for_loop_end = SyncKernel('sync_for_loop_end')
        # sync_for_loop_end.construct([], [], {})
        # sync_for_loop_end.set_wbarrier([14])

        # sync_for_loop_end.set_wbarrier(softmax_pip[-1].sbarrier)
        # sync_for_loop_end.set_sbarrier(self.sbarrier)
        # lower
        for k in pip:
            self.job._fn(k)
        # i = Var('i', dtype=SHType.int32)
        # self.job.set_addr_generator(addr_gen)
        # self.job.set_addr_generator(addr_gen_out)
        # self.job._fn(sync_for_loop)
        # with self.job._for(i, 0, i < b, 1):
        #     self.job._fn(k_load_in1)
        #     for k in softmax_pip:
        #         self.job._fn(k)

        #     self.job._fn(k_store)

        # self.job._fn(sync_for_loop_end)

        return self.job
