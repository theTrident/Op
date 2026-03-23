import copy
from typing import List
from AGOPS.operator_compiler.task.vector.normalization import Normalization
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind, CoreTileOrder
from AGOPS.utility import SHType, L2, ParallelDataMap, BufferType, Var, TernaryOp, BracketExpr, SHTensor, AddrGenerator, \
    EngineName

from AGOPS.operator_compiler.kernel import (KlTDMA, KlRDMA, KlDLT, RMSPowReduceKernel, ReduceSumKernel, RMSMulsAddsRsqrtKernel, KlWDMA, SyncKernel,
                                            AddKernel, MulKernel, RMSMulMul)
from AGOPS.utility.task.sh.sh_type import VectorAttrs


class RMSNormTask(Normalization):

    class RMSNormStruct():

        def __init__(self) -> None:
            self.load = []
            self.load_weight = []
            self.weight_separate = []
            self.weight_alloc = []
            self.pow_reduce = []
            self.gather_data = []
            self.depad = []
            self.global_sum = []
            self.global_sum_large = []
            self.core_gather_pass_1 = []
            self.core_gather_pass_2 = []
            self.redcue_core_pass_1 = []
            self.redcue_core_pass_2 = []
            self.broadcast_global_sum = []
            self.broadcore_global_sum = []
            self.rms = []
            self.change_layout = []
            self.mul_rms = []
            self.mul_weight = []
            self.store = []
            self.sync = []
            self.debug = []  # for debug kernel
            self.dump = []
            self.lora = []
            self.load_residual = []  # NEW: for RMSNormFusedAdd residual loading

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.temp_space = None
        self.input_space = None
        self.add_space = None

        self.main_struct = RMSNormTask.RMSNormStruct()
        self.res_struct = RMSNormTask.RMSNormStruct()

        if len(self.tensor_in_list[0].shape) == 5:
            T, K_, B, M, K16 = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(T, K_ * B, M, K16))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)
        if len(self.tensor_in_list[1].shape) == 5:
            T, K_, B, M, K16 = self.tensor_in_list[1].shape
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(T, K_ * B * M, K16))

        self.tilling_sz = self.get_tilling_size(tensor_in_list[0].shape)
        self.r_id = 0
        self.w_id = 0
        self.r_addrgen = []
        self.w_addrgen = []

        self.dump_data = False

        self.DEBUG_barrier = True

    def alloc_l2(self):
        self.temp_space = [L2.L2_GROUP_SIZE * i for i in range(4, 8)]
        self.input_space = [0]
        self.add_space = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]

    def alloc_barrier(self, inner_or_outer: bool, struct: RMSNormStruct):
        sync_one_kernel = SyncKernel('normal_add')
        sync_one_kernel.construct([], [], {})

        sync_for_begine = SyncKernel('sync_for_begin')
        sync_for_begine.construct([], [], {})
        sync_for_begine.set_sbarrier([15])

        sync_for_gather_begine = SyncKernel('sync for gather begine')
        sync_for_gather_begine.construct([], [], {'addr_id': 6})
        sync_for_gather_begine.set_head_addr_id(6)
        sync_for_gather_begine.set_inter_sbarrier([8])
        if self.dump_data:
            sync_for_gather_begine.set_wbarrier([len([*struct.load, *struct.pow_reduce, struct.dump[0]])])
        else:
            sync_for_gather_begine.set_wbarrier([len([*struct.load, *struct.pow_reduce])])
        sync_for_gather_begine.set_sbarrier([15])

        sync_for_end = SyncKernel('sync_for_begin')
        sync_for_end.construct([], [], {})
        sync_for_end.set_sbarrier([15])

        struct.sync.extend([sync_one_kernel, sync_for_begine, sync_for_end, sync_for_gather_begine])
        debug_sync_kernel = SyncKernel("debug_sync")
        debug_sync_kernel.construct([], [], {})
        struct.debug.extend([debug_sync_kernel])

        pip_1 = [*struct.load, *struct.pow_reduce]
        if self.dump_data:
            pip_1.append(struct.dump[0])
        pip_1[0].set_wbarrier([15])
        for i, k in enumerate(pip_1):
            if i != 0:
                k.set_wbarrier([i])
            if i != len(pip_1) - 1:
                k.set_sbarrier([i + 1])

        pip_1[-1].set_sbarrier([len(pip_1)])

        debug_sync_kernel.set_sbarrier([15])
        debug_sync_kernel.set_wbarrier([struct.load[-1].sbarrier[0]])

        struct.gather_data[0].set_wbarrier([len(pip_1)])
        struct.gather_data[0].set_sbarrier([len(pip_1) + 1])
        struct.gather_data[0].set_inter_sbarrier([6])
        struct.gather_data[0].set_inter_wbarrier([8])

        struct.sync[0].set_sbarrier([1, 14])
        struct.sync[0].set_wbarrier([len(pip_1) + 1])
        struct.sync[0].set_inter_wbarrier([7])

        struct.depad[0].set_inter_wbarrier([6])
        struct.depad[0].set_wbarrier([15])
        struct.depad[0].set_sbarrier([len(pip_1) + 1])

        for k in [*struct.global_sum, *struct.global_sum_large]:
            k.set_wbarrier([len(pip_1) + 1])
            k.set_sbarrier([len(pip_1) + 2])

        pip_2 = [*struct.core_gather_pass_1, *struct.redcue_core_pass_1, *struct.core_gather_pass_2, *struct.redcue_core_pass_2]

        for i, k in enumerate(pip_2):
            k.set_wbarrier([len(pip_1) + i + 2])
            k.set_sbarrier([len(pip_1) + i + 3])

        struct.broadcast_global_sum[0].set_wbarrier([len(pip_1) + 7])
        struct.broadcast_global_sum[0].set_sbarrier([1, 14])
        struct.broadcast_global_sum[0].set_inter_sbarrier([7])

        # TODO use for set barrier
        struct.broadcore_global_sum[0].set_sbarrier([3])
        struct.broadcore_global_sum[0].set_wbarrier([1])

        struct.broadcore_global_sum[1].set_sbarrier([4])
        struct.broadcore_global_sum[1].set_wbarrier([3])

        struct.broadcore_global_sum[2].set_sbarrier([5])
        struct.broadcore_global_sum[2].set_wbarrier([4])
        if self.dump_data:
            struct.dump[1].set_sbarrier([6])
            struct.dump[1].set_wbarrier([5])
            struct.rms[0].set_wbarrier([6])
            struct.rms[0].set_sbarrier([3, 15])
        else:
            struct.rms[0].set_wbarrier([5])
            struct.rms[0].set_sbarrier([3, 15])  # for scalar wait

        for i, k in enumerate(struct.mul_rms):
            k.set_wbarrier([(i + 3) % 8])
            k.set_sbarrier([(i + 4) % 8])

        struct.mul_rms[-1].sbarrier = [struct.mul_rms[-1].sbarrier[0], 1]  # for scalar wait.

        struct.load_weight[0].set_wbarrier([14])
        struct.load_weight[0].set_sbarrier([10])

        for i, k in enumerate(struct.weight_separate):
            k.set_wbarrier([i + 10])
            k.set_sbarrier([i + 11])

        for i, k in enumerate(struct.weight_alloc):
            k.set_wbarrier([(i + struct.weight_separate[-1].sbarrier[-1]) % 14])
            k.set_sbarrier([(i + struct.weight_separate[-1].sbarrier[-1] + 1) % 14])

        struct.weight_alloc[-1].set_sbarrier([struct.weight_alloc[-1].sbarrier[0], 15])

        for i, k in enumerate(struct.mul_weight):
            if i == 0:
                struct.mul_weight[i].set_wbarrier([struct.weight_alloc[-1].sbarrier[0], struct.mul_rms[-1].sbarrier[0]])
            else:
                struct.mul_weight[i].set_wbarrier([(i + 1) % 14])

            struct.mul_weight[i].set_sbarrier([(i + 2) % 14])

        for i, k in enumerate(struct.store):
            k.set_wbarrier([(i + struct.mul_weight[-1].sbarrier[0]) % 14])
            k.set_sbarrier([(i + struct.mul_weight[-1].sbarrier[0] + 1) % 14])

        struct.store[-1].set_sbarrier(self.sbarrier)
        return

    def alloc_static_barrier(self, inner_or_outer: bool, struct: RMSNormStruct):
        # just for debug.
        debug_sync_kernel = SyncKernel("debug_sync")
        debug_sync_kernel.construct([], [], {})
        struct.debug.extend([debug_sync_kernel])
        # barrier for the tile which send data to tile 0
        # not tile 0.
        sync_one_kernel = SyncKernel('normal_add')
        sync_one_kernel.construct([], [], {})
        struct.sync.append(sync_one_kernel)
        ########
        # tile 0.
        sync_for_gather_begine = SyncKernel('sync for gather begine')
        sync_for_gather_begine.construct([], [], {'addr_id': 6})
        sync_for_gather_begine.set_head_addr_id(6)
        struct.sync.append(sync_for_gather_begine)
        sync_for_loop_begine = SyncKernel('sync for loop begine')
        sync_for_loop_begine.construct([], [], {})
        sync_for_loop_begine.set_sbarrier([15])
        struct.sync.append(sync_for_loop_begine)
        ########
        pip_1 = [*struct.load, *struct.pow_reduce]
        for i, k in enumerate(pip_1):
            if i != 0:
                k.set_wbarrier([i])
            k.set_sbarrier([i + 1])

        struct.load[0].set_wbarrier([15])
        struct.load[-1].set_sbarrier([struct.load[-1].sbarrier[0], 12])
        struct.load_weight[0].set_wbarrier([12])
        struct.load_weight[0].set_sbarrier([14])

        # not tile 0.
        struct.gather_data[0].set_wbarrier([pip_1[-1].sbarrier[0]])
        struct.gather_data[0].set_sbarrier([(pip_1[-1].sbarrier[0] + 1) % 12])
        struct.gather_data[0].set_inter_sbarrier([6])
        struct.gather_data[0].set_inter_wbarrier([8])
        struct.sync[0].set_sbarrier([1])
        struct.sync[0].set_wbarrier([(struct.gather_data[0].sbarrier[0]) % 12])
        struct.sync[0].set_inter_wbarrier([7])
        #####
        # tile 0
        struct.sync[1].set_inter_sbarrier([8])
        struct.sync[1].set_wbarrier([pip_1[-1].sbarrier[0]])
        struct.sync[1].set_sbarrier([11])

        struct.gather_data[1].set_wbarrier([11])
        struct.gather_data[1].set_sbarrier([1])

        struct.global_sum[0].set_inter_wbarrier([6])
        struct.global_sum[0].set_wbarrier([1])
        struct.global_sum[0].set_sbarrier([2, 3, 13])

        struct.broadcore_global_sum[0].set_wbarrier([struct.global_sum[0].sbarrier[0]])
        struct.broadcast_global_sum[0].set_wbarrier([struct.global_sum[0].sbarrier[1]])
        struct.broadcast_global_sum[0].set_sbarrier([1])
        struct.broadcast_global_sum[0].set_inter_sbarrier([7])
        #####
        struct.rms[0].set_wbarrier([1])
        struct.rms[0].set_sbarrier([5])

        if len(struct.lora) == 0:
            for i, k in enumerate(struct.mul_rms):
                struct.mul_rms[i].set_wbarrier([(i + 5) % 12])
                struct.mul_rms[i].set_sbarrier([(i + 6) % 12])

            struct.mul_rms[0].set_wbarrier([14, 5])
            for i, k in enumerate(struct.store):
                k.set_wbarrier([(i + struct.mul_rms[-1].sbarrier[0]) % 12])
                k.set_sbarrier([(i + struct.mul_rms[-1].sbarrier[0] + 1) % 12])
        else:
            struct.lora[0].set_wbarrier([5])
            struct.lora[0].set_sbarrier([6])
            for i, k in enumerate(struct.mul_rms):
                struct.mul_rms[i].set_wbarrier([(i + 6) % 12])
                struct.mul_rms[i].set_sbarrier([(i + 7) % 12])
            struct.mul_rms[0].set_wbarrier([14, 6])
            struct.lora[-1].set_wbarrier(struct.mul_rms[-1].sbarrier)
            struct.lora[-1].set_sbarrier([(struct.mul_rms[-1].sbarrier[0] + 1) % 12])
            for i, k in enumerate(struct.store):
                k.set_wbarrier([(i + struct.lora[-1].sbarrier[0]) % 12])
                k.set_sbarrier([(i + struct.lora[-1].sbarrier[0] + 1) % 12])
        struct.store[-1].set_sbarrier(self.sbarrier)
        return

    def __pow_reduce(self, inputs: List[SHTensor], core_axis: int):
        sch = VecSchedule()
        sch.set_core_axis(1)
        k_pow_reduce_list = []
        t_pow_reduce_list = []

        _shape = inputs[0].shape
        _core_axis = _shape[1] if _shape[1] < 4 else _shape[1] // 4 * 4
        src = inputs[0].clone(shape=(1, _core_axis * _shape[2], _shape[3]), strides=None)
        res_addr = self.temp_space[0] if _shape[1] < 4 else self.temp_space[-1]
        k_pow_reduce, t_reduce_p1 = sch.reduce(RMSPowReduceKernel, src, res_addr, SHType.fp32)
        k_pow_reduce_list.append(k_pow_reduce)

        if core_axis % 4 == 0 and core_axis >= 4:
            src = t_reduce_p1.clone(shape=(1, _shape[1], _shape[2]))
            k_pow_reduce_2, t_reduce_p2 = sch.reduce(ReduceSumKernel, src, self.temp_space[0], SHType.fp32, attrs={"axis": -2})
            k_pow_reduce_list.append(k_pow_reduce_2)
            t_pow_reduce_list.append(t_reduce_p2.clone(strides=None))
        elif core_axis % 4 != 0 and core_axis > 4:
            _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            src = inputs[1].clone(shape=(core_axis % 4, *inputs[1].shape[1:]), core_map=_core_map, strides=None)
            _addr = self.temp_space[-1] + _shape[1] // 4 * _shape[2] * 4
            k_pow_reduce_res, t_reduce_p1_res = sch.reduce(RMSPowReduceKernel, src, _addr, SHType.fp32)
            k_pow_reduce_list.append(k_pow_reduce_res)

            # core differentiation at here.
            l_core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            r_core_map = ParallelDataMap(0, 4 - core_axis % 4, [i for i in range(core_axis % 4, 4)])
            l_src = t_reduce_p1.clone(shape=(core_axis % 4, core_axis // 4 + 1, inputs[0].shape[2]), core_map=l_core_map)
            r_src = t_reduce_p1.clone(shape=(4 - core_axis % 4, core_axis // 4, inputs[1].shape[2]), core_map=r_core_map)
            k_pow_reduce_l_2, t_reduce_l_2 = sch.reduce(ReduceSumKernel, l_src, self.temp_space[0], SHType.fp32, attrs={"axis": -2, "tile_n": 1})
            k_pow_reduce_r_2, t_reduce_r_2 = sch.reduce(ReduceSumKernel, r_src, self.temp_space[0], SHType.fp32, attrs={"axis": -2, "tile_n": 1})

            k_pow_reduce_list.extend([k_pow_reduce_l_2, k_pow_reduce_r_2])
            t_pow_reduce_list.extend([t_reduce_l_2.clone(strides=None), t_reduce_r_2.clone(strides=None)])
        else:
            t_pow_reduce_list.append(t_reduce_p1)

        return k_pow_reduce_list, t_pow_reduce_list

    def schedule(self, lid):
        self.alloc_l2()
        if self.ck_parallel_mode() == 3:  #multi tile mode.
            if self.tensor_in_list[0].shape[-1] == self.tensor_in_list[1].shape[-1]:
                self.main_struct = self.__core__(True, lid)
                self.res_struct = self.__core__(False, lid)
                self.alloc_barrier(True, self.main_struct)
                self.alloc_barrier(False, self.res_struct)
            else:
                # self.main_struct = self.__core_static__(True, lid)
                self.res_struct = self.__core_static__(False, lid)
                # self.alloc_static_barrier(True, self.main_struct)
                self.alloc_static_barrier(False, self.res_struct)
        elif self.ck_parallel_mode() == 1:
            self.main_struct = self.__core_one_tile__(True)
            self.res_struct = self.__core_one_tile__(False)
        else:
            self.main_struct = self.__core_split_m__(True)
            self.res_struct = self.__core_split_m__(False)

    def load_res(self, src: SHTensor, inner_or_outer: bool):
        vec = VecSchedule()
        tile_axis, core_axis, sequence_len, c16 = src.shape
        width = self.tensor_in_list[0].ele_bytes
        real_m = self.tensor_in_list[0].shape[2]
        m_len = self.tilling_sz if inner_or_outer else sequence_len

        _core_map = ParallelDataMap(1, core_axis % 4, [i for i in range(core_axis % 4)])
        _src_addr = src.addr + core_axis // 4 * 4 * real_m * c16 * width
        # only used in loop.
        addr_gen = AddrGenerator(EngineName.rdma, 1, _src_addr, 1, [real_m // self.tilling_sz], [self.tilling_sz * 16 * width])
        self.r_addrgen.append(addr_gen)
        _src_strides = [[m_len * c16 * width // 128, core_axis % 4, 1, 1], [1, real_m * 16 * width // 128, 0, 0]]

        _dst_strides = [[m_len * c16 * width // 128, core_axis % 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        _src = src.clone(shape=(1, core_axis % 4, m_len, c16), core_map=_core_map, addr=_src_addr, strides=_src_strides)
        if inner_or_outer:
            _src = _src.clone(addr_generator=addr_gen, addr=0)

        _l2_addr = core_axis // 4 * m_len * c16 * width
        k_load_res, t_load_res = vec.load(_src, _l2_addr, dst_strides=_dst_strides)
        return k_load_res, t_load_res

    def store_res(self, dst: SHTensor, inner_or_outer: bool):
        vec = VecSchedule()
        tile_axis, core_axis, sequence_len, c16 = dst.shape
        width = self.tensor_in_list[0].ele_bytes
        real_m = self.tensor_in_list[0].shape[2]
        m_len = self.tilling_sz if inner_or_outer else sequence_len

        _core_map = ParallelDataMap(1, core_axis % 4, [i for i in range(core_axis % 4)])
        _src_addr = self.temp_space[0] + core_axis // 4 * m_len * c16 * width
        _dst_addr = dst.addr + core_axis // 4 * 4 * real_m * c16 * width
        # only used in loop.
        addr_gen = AddrGenerator(EngineName.wdma, 1, _dst_addr, 1, [real_m // self.tilling_sz], [self.tilling_sz * 16 * width])
        self.w_addrgen.append(addr_gen)

        _src_strides = [[m_len * c16 * width // 128, core_axis % 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        _dst_strides = [[m_len * c16 * width // 128, core_axis % 4, 1, 1], [1, real_m * 16 * width // 128, 0, 0]]

        _dst = dst.clone(shape=(1, core_axis % 4, m_len, c16), core_map=_core_map, addr=_dst_addr, strides=_dst_strides)
        if inner_or_outer:
            _dst = _dst.clone(addr_generator=addr_gen, addr=0)

        k_store, _ = vec.store(_dst, _src_addr, src_strides=_src_strides, dst_strides=_dst_strides)
        return k_store

    def __core__(self, inner_or_outer: bool, lid):

        def load_input(m):
            m_len = self.tilling_sz if inner_or_outer else tensor_list[0].shape[2]
            _width = tensor_list[0].ele_bytes
            addr_gen = AddrGenerator(EngineName.rdma, 0, tensor_list[0].addr, 1, [m // self.tilling_sz], [self.tilling_sz * 16 * _width])

            integer_core_axis = core_axis // 4 * 4
            _shape = (1, integer_core_axis, sequence_len, c16)

            self.r_addrgen.append(addr_gen)
            _src_strides = [[m_len * 16 * _width // 128, integer_core_axis, 1, 1], [1, m * 16 * _width // 128, 0, 0]]

            if inner_or_outer:
                src = tensor_list[0].clone(addr_generator=addr_gen, addr=0, strides=_src_strides, shape=_shape)
            else:
                src = tensor_list[0].clone(strides=_src_strides, shape=_shape)

            k_load, t_input = sch.load(src, 0, 4, 1)

            return [k_load], [t_input]

        def store(m, l2_addr):
            m_len = self.tilling_sz if inner_or_outer else tensor_list[-1].shape[2]
            _width = tensor_list[-1].ele_bytes
            addr_gen = AddrGenerator(EngineName.wdma, self.w_id, tensor_list[-1].addr, 1, [m // self.tilling_sz], [self.tilling_sz * 16 * _width])

            integer_core_axis = core_axis // 4 * 4
            _shape = (1, integer_core_axis, sequence_len, c16)

            self.w_addrgen.append(addr_gen)
            _dst_strides = [[m_len * 16 * _width // 128, integer_core_axis, 1, 1], [1, m * 16 * _width // 128, 0, 0]]
            if inner_or_outer:
                dst = tensor_list[-1].clone(addr_generator=addr_gen, addr=0, shape=_shape)
            else:
                dst = tensor_list[-1].clone(shape=_shape)

            k_store, _ = sch.store(dst, l2_addr, 4, 1, dst_strides=_dst_strides)
            return [k_store]

        cur_struct = RMSNormTask.RMSNormStruct()
        tensor_list = self.tile_parallel()
        sch = VecSchedule()
        if inner_or_outer:  # inner static shape.
            _shape = list(tensor_list[0].shape)
            _shape[2] = self.tilling_sz
            tensor_list[0] = tensor_list[0].clone(shape=_shape)
            tensor_list[-1] = tensor_list[-1].clone(shape=_shape)
        else:
            _shape = list(tensor_list[0].shape)
            _addr_strides = _shape[2] // self.tilling_sz * self.tilling_sz * tensor_list[0].ele_bytes * 16
            _shape[2] = _shape[2] - _shape[2] // self.tilling_sz * self.tilling_sz
            _src_addr = tensor_list[0].addr + _addr_strides
            _dst_addr = tensor_list[-1].addr + _addr_strides
            tensor_list[0] = tensor_list[0].clone(shape=_shape, addr=_src_addr)
            tensor_list[-1] = tensor_list[-1].clone(shape=_shape, addr=_dst_addr)

        tile_axis, core_axis, sequence_len, c16 = tensor_list[0].shape
        _addr_stride = (sequence_len * 16 * tensor_list[0].ele_bytes + 127) // 128 * 128
        k_load_list, t_load_list = [], []
        if core_axis >= 4:
            k_load_list, t_load_list = load_input(self.tensor_in_list[0].shape[2])
        if core_axis % 4 != 0:  # load res.
            k_load_res, t_load_res = self.load_res(tensor_list[0], inner_or_outer)
            k_load_list.append(k_load_res)
            t_load_list.append(t_load_res)
        cur_struct.load.extend(k_load_list)
        # load weight. -> g1 g2
        _shape = ((tensor_list[1].shape[1] * 16 + 127) // 128 * 128 // 16, 16)
        k_load_weight, t_weight_l2 = sch.load(tensor_list[1].clone(shape=_shape), self.temp_space[1])
        cur_struct.load_weight.extend([k_load_weight])
        # pow reduce.  -> g4
        k_pow_reduce_list, t_reduce_res = self.__pow_reduce(t_load_list, core_axis)
        cur_struct.pow_reduce.extend(k_pow_reduce_list)
        # dump data which before noc.
        if self.dump_data:
            _dump_addr = self.tensor_out_list[0].addr + core_axis * sequence_len * c16 * self.tensor_out_list[0].ele_bytes
            _shape = (4, t_reduce_res[0].shape[1], (t_reduce_res[0].shape[2] + 127) // 128 * 128)
            t_reduce_tcm = self.tensor_out_list[0].clone(shape=_shape, addr=_dump_addr)
            k_dump_1, _ = sch.store(t_reduce_tcm, t_reduce_res[0].addr, 4, 0)
            cur_struct.dump.append(k_dump_1)

        # gather data. -> noc_g4
        # at rms norm, the last axis is 16 need to aligned at 128B.
        _t_target_shape = (1, 4, self.up_align_128B(sequence_len * 4) // 4, 1)
        noc_src = t_reduce_res[0].clone(shape=_t_target_shape,
                                        addr=self.temp_space[0],
                                        strides=[[(_t_target_shape[-2] * 4 + 127) // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        if inner_or_outer:
            _noc_addr = self.temp_space[0] + lid * ((self.tilling_sz * 4 + 127) // 128 * 128)
        else:
            _noc_addr = self.temp_space[0] + lid * ((sequence_len * 4 + 127) // 128 * 128)
        k_write_one, t_partial_sum = sch.noc_write(noc_src, _noc_addr, NocKind.noc_gather)
        cur_struct.gather_data.extend([k_write_one])
        _real_tile_axis = self.tensor_in_list[0].shape[0]
        t_all_partial_sum = t_partial_sum.clone(name='global_partial_sum',
                                                shape=(1, 1, _real_tile_axis, sequence_len),
                                                addr=self.temp_space[0],
                                                strides=[[sequence_len * 4 // 16, _real_tile_axis, 1, 1],
                                                         [1, (sequence_len * 4 + 127) // 128 * 128 // 16, 0, 0]])
        # depad -> g2
        t_global_partial_sum_dst = t_all_partial_sum.clone('part_sum_dst', addr=self.add_space[0], strides=None)
        k_depad = sch.dlt(t_all_partial_sum, t_global_partial_sum_dst)
        cur_struct.depad.extend([k_depad])

        # get global sum at 64 tile.
        # TODO remove this reshape when dlt support core map.
        _reduce_core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        t_global_sum = t_global_partial_sum_dst.clone('global_sum', shape=(1, 4, _real_tile_axis, sequence_len), core_map=_reduce_core_map)
        k_global_sum, t_global_sum_dst = sch.reduce(ReduceSumKernel, t_global_sum, self.temp_space[2], attrs={"axis": -2, " tile_n": 0})
        cur_struct.global_sum.extend([k_global_sum])
        # sequence len > 32 need use this kernel for tile n.
        k_global_sum_large, _ = sch.reduce(ReduceSumKernel, t_global_sum, self.temp_space[2], attrs={"axis": -2, "tile_n": 1})
        cur_struct.global_sum_large.extend([k_global_sum_large])

        # at rms norm , the last axis is 16 need to aligned at 128B.
        _t_target_shape = (1, 1, 1, (t_global_sum_dst.shape[-1] * 4 + 127) // 128 * 128 // 4)
        _t_global_sum_dst = t_global_sum_dst.clone(shape=_t_target_shape)
        k_move_1 = sch.core_move(_t_global_sum_dst, self.temp_space[3], 2, 0, 1)
        k_move_2 = sch.core_move(_t_global_sum_dst, self.temp_space[3], 3, 1, 1)
        cur_struct.core_gather_pass_1.extend([k_move_1, k_move_2])

        t_add_partal_sum_l = t_global_sum_dst.clone('add_input_l', addr=self.temp_space[2])
        t_add_partal_sum_r = t_global_sum_dst.clone('add_input_r', addr=self.temp_space[3])

        k_add, t_add_dst = sch.compute(AddKernel, [t_add_partal_sum_l, t_add_partal_sum_r], self.temp_space[0])
        cur_struct.redcue_core_pass_1.extend([k_add])
        # at rms norm, the last axis is 16 need to aligned at 128B.
        _t_add_dst = t_add_dst.clone(shape=_t_target_shape)
        k_move_3 = sch.core_move(_t_add_dst, self.temp_space[1], 1, 0, 1)
        cur_struct.core_gather_pass_2.extend([k_move_3])

        t_add_partal_sum_l_2 = t_add_dst.clone('addl', addr=self.temp_space[0])
        t_add_partal_sum_r_2 = t_add_dst.clone('addr', addr=self.temp_space[1])
        k_add_2, t_add2_dst = sch.compute(AddKernel, [t_add_partal_sum_l_2, t_add_partal_sum_r_2], self.temp_space[2])
        cur_struct.redcue_core_pass_2.extend([k_add_2])

        # broadcast global sum to each tile.
        k_broad, t_global_sum_all = sch.noc_write(t_add2_dst, self.temp_space[2], NocKind.noc_broadcast)
        cur_struct.broadcast_global_sum.extend([k_broad])

        # broadcast global sum to each core.
        # at rms norm, the last axis is 16 need to aligned at 128B.
        _t_global_sum_dst = t_global_sum_all.clone(shape=_t_target_shape)
        k_move_global0 = sch.core_move(_t_global_sum_dst, t_global_sum_all.addr, 0, 1, 1)
        k_move_global1 = sch.core_move(_t_global_sum_dst, t_global_sum_all.addr, 0, 2, 1)
        k_move_global2 = sch.core_move(_t_global_sum_dst, t_global_sum_all.addr, 0, 3, 1)
        cur_struct.broadcore_global_sum.extend([k_move_global0, k_move_global1, k_move_global2])
        if self.dump_data:
            _dump2_addr = _dump_addr + 4 * (t_reduce_res[0].shape[2] + 127) // 128 * 128 * self.tensor_out_list[0].ele_bytes
            _dump2_shape = (4, _t_global_sum_dst.shape[1], (_t_global_sum_dst.shape[2] + 127) // 128 * 128)
            t_global_mean_tcm = self.tensor_out_list[0].clone(shape=_dump2_shape, addr=_dump2_addr)
            k_dump_2, _ = sch.store(t_global_mean_tcm, t_global_sum_all.addr, 4, 0)
            cur_struct.dump.append(k_dump_2)
        # calculate rms.
        input_shape = self.tensor_in_list[0].shape
        mean_tensor = tensor_list[-1].clone('mean', scalar=1 / (input_shape[0] * input_shape[1] * input_shape[-1]))
        eps_tensor = tensor_list[-1].clone('epsilon', scalar=1e-5)
        k_rms, t_rms = sch.compute(RMSMulsAddsRsqrtKernel, [t_global_sum_all, mean_tensor, eps_tensor], self.temp_space[0], SHType.bf16)
        cur_struct.rms.extend([k_rms])

        # mul rms
        _broadcast_attrs = {'broadcast': "m_packed"}
        k_muls_list = []
        t_muls_list = []
        _input_width = self.tensor_in_list[0].ele_bytes
        for i in range(core_axis // 4):
            _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * i
            core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)
            out_addr = (self.add_space[0] + i * ((sequence_len * 16 * _input_width + 127) // 128 * 128))
            k_muls, t_muls_res = sch.compute(MulKernel, [core_data, t_rms], out_addr, attrs=_broadcast_attrs)
            k_muls_list.append(k_muls)
            t_muls_list.append(t_muls_res)

        if core_axis % 4 != 0:
            _res_addr = t_load_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
            _res_shape = (core_axis % 4, sequence_len, 16)
            _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            res_core_data = t_load_list[0].clone(shape=_res_shape, addr=_res_addr, core_map=_core_map, strides=None)
            res_out_addr = (self.add_space[0] + core_axis // 4 * ((sequence_len * 16 * _input_width + 127) // 128 * 128))
            k_muls_res, t_muls_res = sch.compute(MulKernel, [res_core_data, t_rms], res_out_addr, attrs=_broadcast_attrs)
            k_muls_list.append(k_muls_res)
            t_muls_list.append(t_muls_res)

        cur_struct.mul_rms.extend(k_muls_list)
        # split weight.
        # pad single core wieght to 128B aligned.
        weight_split_list = []
        w_shape = t_weight_l2.shape
        w_width = t_weight_l2.ele_bytes
        w_m = min(w_shape[-2] // 4, self.tensor_in_list[1].shape[-2] // 4)  # w_shape is align to 128B when load.
        t_real_weight = t_weight_l2.clone(shape=(4, self.tensor_in_list[1].shape[-2] // 4, 16))
        t_weight_l2_separate = t_weight_l2.clone('weight_separate',
                                                 addr=self.temp_space[3],
                                                 shape=(4, w_m * 16),
                                                 strides=[[w_m * 16 * w_width // 16, 4, 1, 1],
                                                          [1, (w_m * 16 * w_width + 127) // 128 * 128 // 16, 0, 0]])

        k_weight_separate = sch.dlt(t_real_weight, t_weight_l2_separate)
        weight_split_list.append(k_weight_separate)
        if core_axis % 4 != 0:
            w_res_addr = t_weight_l2.addr + 4 * w_m * 16 * w_width
            w_dst_res_addr = self.temp_space[3] + (w_m * 16 * w_width + 127) // 128 * 128 * 4
            _dst_strides = [[w_m * 16 * w_width // 16, core_axis % 4, 1, 1], [1, (w_m * 16 * w_width + 127) // 128 * 128 // 16, 0, 0]]

            t_res_w = t_weight_l2.clone(shape=(core_axis % 4, w_m, 16), addr=w_res_addr)
            t_res_w_dst = t_weight_l2.clone(shape=(core_axis % 4, w_m, 16), addr=w_dst_res_addr, strides=_dst_strides)

            k_weight_res_separate = sch.dlt(t_res_w, t_res_w_dst)
            weight_split_list.append(k_weight_res_separate)

        cur_struct.weight_separate.extend(weight_split_list)

        # broadcast weight to each core.
        t_weight_core0 = t_weight_l2_separate.clone(shape=(1, (w_m * w_shape[-1] * w_width + 127) // 128 * 128 // w_width),
                                                    strides=None,
                                                    core_map=ParallelDataMap(0, 0, [0]))
        if core_axis % 4 != 0:
            t_w_c0_res = t_res_w_dst.clone(shape=(1, (w_m * w_shape[-1] * w_width + 127) // 128 * 128 // w_width),
                                           strides=None,
                                           core_map=ParallelDataMap(0, 0, [0]))

        k_move_weight_list = []
        for i in range(1, 4):
            _t_weight = t_weight_core0.clone(addr=i * ((w_m * w_shape[-1] * w_width + 127) // 128 * 128) + t_weight_core0.addr)
            k_move_weight = sch.core_move(_t_weight, t_weight_core0.addr, 0, i, 0)
            k_move_weight_list.append(k_move_weight)

        if core_axis % 4 != 0 or core_axis % 4 != 1:
            for i in range(1, core_axis % 4):
                _addr = i * (w_m * w_shape[-1] * w_width + 127) // 128 * 128 + t_w_c0_res.addr
                _t_res_weight = t_w_c0_res.clone(addr=_addr)
                k_move_weight = sch.core_move(_t_res_weight, t_w_c0_res.addr, 0, i, 0)
                k_move_weight_list.append(k_move_weight)

        cur_struct.weight_alloc.extend(k_move_weight_list)

        k_mul_weight_list = []
        for i in range(core_axis // 4):
            t_input = t_muls_list[0].clone(shape=(4, sequence_len, c16),
                                           core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                           addr=self.add_space[0] + sequence_len * c16 * t_muls_list[0].ele_bytes * i)

            t_weight = t_weight_core0.clone(shape=(4, 1, c16),
                                            core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                            addr=t_weight_core0.addr + i * c16 * w_width)

            _out_addr = self.temp_space[0] + i * sequence_len * c16 * t_muls_list[0].ele_bytes
            k_mul_weight, t_mul_weight = sch.compute(MulKernel, [t_input, t_weight], _out_addr, attrs={'broadcast': "n"})
            k_mul_weight_list.append(k_mul_weight)

        if core_axis % 4 != 0:
            _m_w_res_c_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            t_input_res = t_muls_list[0].clone(shape=(core_axis % 4, sequence_len, c16),
                                               core_map=_m_w_res_c_map,
                                               addr=self.add_space[0] + core_axis // 4 * sequence_len * c16 * t_muls_list[0].ele_bytes)

            t_weight_res = t_weight_core0.clone(shape=(core_axis % 4, 1, c16),
                                                core_map=_m_w_res_c_map,
                                                addr=t_weight_core0.addr + (w_m * c16 * w_width + 127) // 128 * 128 * (core_axis // 4) * 4)

            _out_addr = self.temp_space[0] + core_axis // 4 * sequence_len * c16 * t_muls_list[0].ele_bytes
            k_mul_weight_res, t_mul_weight = sch.compute(MulKernel, [t_input_res, t_weight_res], _out_addr, attrs={'broadcast': "n"})
            k_mul_weight_list.append(k_mul_weight_res)

        cur_struct.mul_weight.extend(k_mul_weight_list)
        # store.
        k_store_list = store(self.tensor_in_list[0].shape[2], self.temp_space[0])
        if core_axis % 4 != 0:
            k_store_res = self.store_res(tensor_list[-1], inner_or_outer)
            k_store_list.append(k_store_res)
        cur_struct.store.extend(k_store_list)

        return cur_struct

    def __core_static__(self, inner_or_outer: bool, lid):

        def load_input():
            _width = tensor_list[0].ele_bytes
            all_sequence_len = self.tensor_in_list[0].shape[2]

            addr_gen = AddrGenerator(EngineName.rdma, 0, tensor_list[0].addr, 1, [all_sequence_len // 16], [16 * 16 * _width])

            self.r_addrgen.append(addr_gen)
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, 16, 16)
            _src_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1], [1, all_sequence_len * 16 * _width // 128, 0, 0]]

            _dst_strides = [[16 * 16 * _width // 128, min(_core_axis, 4), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]

            src = tensor_list[0].clone(shape=_shape, addr=0, strides=_src_strides, addr_generator=addr_gen)

            k_load, t_input = sch.load(src, 0, dst_strides=_dst_strides)

            return [k_load], [t_input]

        def store(m, l2_addr):
            # TODO support tilling use addr generator.
            _width = tensor_list[2].ele_bytes
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, sequence_len, c16)
            addr_gen = AddrGenerator(EngineName.wdma, 0, tensor_list[2].addr, 1, [self.tensor_in_list[0].shape[2] // 16], [16 * 16 * _width])

            self.w_addrgen.append(addr_gen)

            _src_strides = [[16 * 16 * _width // 128, min(4, _core_axis), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]

            _dst_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1], [1, self.tensor_in_list[0].shape[2] * 16 * _width // 128, 0, 0]]

            dst = tensor_list[2].clone(shape=_shape, addr=0, addr_generator=addr_gen)

            k_store, _ = sch.store(dst, l2_addr, src_strides=_src_strides, dst_strides=_dst_strides)
            return [k_store]

        is_lora = True if len(self.tensor_out_list) != 1 else False
        cur_struct = RMSNormTask.RMSNormStruct()
        _shape = list(self.tensor_in_list[0].shape)
        _shape[2] = 16

        tensor_list = self.tile_parallel()
        tensor_list[0] = self.tensor_in_list[0].clone(shape=_shape)
        tensor_list[-1] = self.tensor_out_list[0].clone(shape=_shape)
        sch = VecSchedule()

        i = Var('i', dtype=SHType.int32)
        tile_axis, core_axis, sequence_len, c16 = tensor_list[0].shape
        # load input
        k_load_list, t_load_list = load_input()
        in1_width = self.tensor_in_list[0].ele_bytes
        t_load_p2 = t_load_list[0].clone(addr=t_load_list[0].addr + core_axis // 4 * 16 * 16 * in1_width,
                                         shape=(1, 1, 16, 16),
                                         strides=None,
                                         core_map=ParallelDataMap(1, 1, [0]))

        _real_core_axis = min(core_axis, 4)
        _core_map = ParallelDataMap(1, _real_core_axis, [i for i in range(_real_core_axis)])
        t_load_list[0] = t_load_list[0].clone(core_map=_core_map)
        t_load_list.append(t_load_p2)
        cur_struct.load.extend(k_load_list)
        # load weight. -> g1 g2
        # weight last axis pad to 128B from graph compiler.
        _shape = (core_axis, self.tensor_in_list[1].shape[-1])
        _w_dst_stride = [[128 // 128, _real_core_axis, (core_axis + 3) // 4, 1], [1, L2.L2_SIZE // 128, 128 // 128, 0]]
        k_load_weight, t_weight_l2 = sch.load(tensor_list[1], self.temp_space[1], dst_strides=_w_dst_stride)
        # if core axis < 4 shape will be change when use.
        t_weight_l2 = t_weight_l2.clone(shape=(core_axis // 4 * 4, self.tensor_in_list[1].shape[-1]), strides=None)
        cur_struct.load_weight.extend([k_load_weight])
        # pow reduce.  -> g4
        k_pow_reduce_list, t_reduce_res = self.__pow_reduce(t_load_list, core_axis)
        cur_struct.pow_reduce.extend(k_pow_reduce_list)
        # gather data. -> noc_g4
        # at rms norm, the last axis is 16 need to aligned at 128B.
        _t_target_shape = (1, min(4, core_axis), 32, 1)
        noc_src = t_reduce_res[0].clone(shape=_t_target_shape,
                                        addr=self.temp_space[0],
                                        strides=[[1, min(4, core_axis), 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        _noc_addr = self.temp_space[0] + lid * 32 * min(4, core_axis) * 4

        k_write_one, t_partial_sum = sch.noc_write(noc_src, _noc_addr, NocKind.noc_gather, strides=None)
        cur_struct.gather_data.extend([k_write_one])
        ncore_data = core_axis - 1 if core_axis < 4 else 4 - 1
        # move tile0 partial sum to c0.
        # exec on tile0. When core_axis=1, use ncore_data_safe=1 to avoid src_len=0 assertion
        # The kernel will execute a harmless data movement in this case
        ncore_data_safe = max(ncore_data, 1)  # ensure ncore_data >= 1
        t_mv_partial_sum = t_partial_sum.clone(shape=(1, ncore_data_safe, 32),
                                               addr=self.temp_space[0],
                                               strides=[[32 * 4 // 128, ncore_data_safe, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        k_mv_partial_sum = sch.core_move(t_mv_partial_sum, self.temp_space[0] + 32 * 4, 1, 0, 0)
        cur_struct.gather_data.append(k_mv_partial_sum)

        _real_tile_axis = self.tensor_in_list[0].shape[0]

        # globalsum all tile all core k'
        _reduce_core_map = ParallelDataMap(0, 1, [i for i in range(1)])
        t_all_partial_sum = t_partial_sum.clone(name='global_partial_sum',
                                                shape=(1, tile_axis * min(4, core_axis), 32),
                                                addr=self.temp_space[0],
                                                strides=None,
                                                core_map=_reduce_core_map)
        k_global_sum, t_global_sum_dst = sch.reduce(ReduceSumKernel,
                                                    t_all_partial_sum,
                                                    self.temp_space[2],
                                                    attrs={
                                                        "axis": -2,
                                                        " tile_n": 0,
                                                        "valid_len": 16
                                                    })
        cur_struct.global_sum.extend([k_global_sum])
        # broadcast global sum to each tile.
        _broadcast_src = t_global_sum_dst.clone(shape=(1, 32))
        k_broad, t_global_sum_all = sch.noc_write(_broadcast_src, self.temp_space[2] + 0x200000, NocKind.noc_broadcast)
        cur_struct.broadcast_global_sum.extend([k_broad])

        # broadcast global sum to each core.
        t_mv_c = t_global_sum_all.clone(shape=(1, 3, 32), addr=self.temp_space[2], strides=[[32 * 4 // 128, 3, 1, 1], [1, 0, 0, 0]])

        _dst_stride = [[32 * 4 // 128, 3, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        k_move_global0 = sch.core_move(t_mv_c, self.temp_space[2], 0, 1, 0, dst_strides=_dst_stride)
        cur_struct.broadcore_global_sum.extend([k_move_global0])
        # calculate rms.
        input_shape = self.tensor_in_list[0].shape
        if 'valid_length' in self.attrs:
            mean_tensor = tensor_list[-1].clone('mean', scalar=1 / self.attrs['valid_length'])
        else:
            mean_tensor = tensor_list[-1].clone('mean', scalar=1 / (input_shape[0] * input_shape[1] * input_shape[-1]))
        eps_tensor = tensor_list[-1].clone('epsilon', scalar=self.attrs['eps'])
        t_rms_src = t_global_sum_all.clone(shape=(4, 16), addr=self.temp_space[2], core_map=ParallelDataMap(0, 4, [i for i in range(4)]))
        if is_lora:
            k_rms, t_rms = sch.compute(RMSMulsAddsRsqrtKernel, [t_rms_src, mean_tensor, eps_tensor], self.temp_space[0],
                                       self.tensor_out_list[2].dtype)
        else:
            k_rms, t_rms = sch.compute(RMSMulsAddsRsqrtKernel, [t_rms_src, mean_tensor, eps_tensor], self.temp_space[0], SHType.fp32)
        cur_struct.rms.extend([k_rms])
        if is_lora:  # store scalar.
            _, t_s_rms = sch.pad(t_rms, -1, 128 // t_rms.ele_bytes)
            t_s_rms = sch.reshape(t_s_rms, (1, t_s_rms.shape[-1]))
            t_s_rms = sch.c_map_remap(t_s_rms, 0, 1, [0])
            rms_addr_offset = self.prod(t_s_rms.shape) * t_s_rms.ele_bytes

            s_rms_info = SplitInfo(LayoutKind.K16)
            k_store_rms, _ = sch.store_pattern(t_s_rms, self.tensor_out_list[2].addr + i * rms_addr_offset, s_rms_info)
            cur_struct.lora.append(k_store_rms)

        if is_lora:
            k_mul_rms_list = []
            k_mul_weight_list = []
            t_mul_rms_list = []
            _input_width = self.tensor_in_list[0].ele_bytes
            _out_width = self.tensor_out_list[0].ele_bytes
            _out_2width = self.tensor_out_list[1].ele_bytes
            for i in range(core_axis // 4):
                _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * i
                core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)
                out_addr = (self.add_space[0] + i * ((sequence_len * 16 * _out_2width + 127) // 128 * 128))
                res_addr = (self.temp_space[2] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128))
                _w_p1 = t_weight_l2.clone(shape=(4, self.tensor_in_list[0].shape[-1]),
                                          addr=self.temp_space[1] + i * 128,
                                          core_map=ParallelDataMap(0, 4, [i for i in range(4)]))

                broadcast_attrs = {'broadcast': 'm_packed'}
                k_mul_rms, t_mul_rms = sch.compute(MulKernel, [core_data, t_rms],
                                                   out_addr,
                                                   dst_dtype=self.tensor_out_list[1].dtype,
                                                   attrs=broadcast_attrs)

                k_mul_weight, t_mul_weight_res = sch.compute(MulKernel, [t_mul_rms, _w_p1],
                                                             res_addr,
                                                             dst_dtype=self.tensor_out_list[0].dtype,
                                                             attrs={'broadcast': 'n'})
                k_mul_rms_list.append(k_mul_rms)
                k_mul_weight_list.append(k_mul_weight)

            t_mul_rms = self.tensor_out_list[1].clone()
            t_mul_rms = sch.reshape(t_mul_rms, (1, *t_mul_rms.shape[1:]))
            t_mul_rms = sch.c_map_remap(t_mul_rms, 1, 4, [i for i in range(4)])
            t_mul_rms, addr_gen_lora = sch.tilling(t_mul_rms, 2, 16)
            t_mul_rms = t_mul_rms.clone(addr=self.add_space[0])
            s_mul_rms_info = SplitInfo(LayoutKind.K16, [1],
                                       addr_gen=addr_gen_lora,
                                       addr_gen_id=1,
                                       out_tile_axis=2,
                                       before_tilling=self.tensor_out_list[1].shape[2],
                                       core_tile_order=CoreTileOrder.horizontal)
            k_store_mul_weight, _ = sch.store_pattern(t_mul_rms, self.tensor_out_list[1].addr, s_mul_rms_info)
            self.w_addrgen.append(addr_gen_lora)

            cur_struct.mul_rms.extend(k_mul_rms_list)
            cur_struct.mul_rms.extend(k_mul_weight_list)
            cur_struct.lora.append(k_store_mul_weight)
            k_store_list = store(self.tensor_in_list[0].shape[2], self.temp_space[2])
        else:
            # mul rms and weight
            k_muls_list = []
            t_muls_list = []
            _input_width = self.tensor_in_list[0].ele_bytes
            _out_width = self.tensor_out_list[0].ele_bytes
            for i in range(core_axis // 4):
                _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * i
                core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)
                out_addr = (self.add_space[0] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128))
                _w_p1 = t_weight_l2.clone(shape=(4, self.tensor_in_list[1].shape[-1]),
                                          addr=self.temp_space[1] + i * 128,
                                          core_map=ParallelDataMap(0, 4, [i for i in range(4)]))
                k_muls, t_muls_res = sch.compute(RMSMulMul, [core_data, t_rms, _w_p1], out_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_muls_list.append(k_muls)
                t_muls_list.append(t_muls_res)

            if core_axis < 4:
                core_data = t_load_list[0].clone(shape=(1, core_axis, sequence_len, 16), strides=None)
                out_addr = self.add_space[0]
                _w_p1 = t_weight_l2.clone(shape=(core_axis, self.tensor_in_list[1].shape[-1]),
                                          addr=self.temp_space[1],
                                          core_map=ParallelDataMap(0, core_axis, [i for i in range(core_axis)]))
                k_muls, t_muls_res = sch.compute(RMSMulMul, [core_data, t_rms, _w_p1], out_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_muls_list.append(k_muls)
                t_muls_list.append(t_muls_res)

            if core_axis % 4 != 0 and core_axis > 4:
                _res_addr = t_load_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
                _res_shape = (core_axis % 4, sequence_len, 16)
                _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
                _w_p2 = t_weight_l2.clone(shape=(1, self.tensor_in_list[1].shape[-1]), addr=self.temp_space[1] + core_axis // 4 * 128, strides=None)
                res_core_data = t_load_list[0].clone(shape=_res_shape, addr=_res_addr, core_map=_core_map, strides=None)
                res_out_addr = (self.add_space[0] + core_axis // 4 * ((sequence_len * 16 * _input_width + 127) // 128 * 128))
                k_muls_res, t_muls_res = sch.compute(RMSMulMul, [res_core_data, t_rms, _w_p2], res_out_addr, dst_dtype=self.tensor_out_list[0].dtype)

                k_muls_list.append(k_muls_res)
                t_muls_list.append(t_muls_res)

            cur_struct.mul_rms.extend(k_muls_list)
            k_store_list = store(self.tensor_in_list[0].shape[2], self.add_space[0])

        cur_struct.store.extend(k_store_list)

        return cur_struct

    def __core_one_tile__(self, inner_or_outer: bool):
        cur_struct = RMSNormTask.RMSNormStruct()
        tensor_list = self.tile_parallel()
        sch = VecSchedule()
        _, _, sequence_len, vocabulary_len = tensor_list[0].shape
        width = tensor_list[0].ele_bytes
        core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        tensor_list[0] = tensor_list[0].clone(shape=(_, 16, vocabulary_len), core_map=core_map)

        k_load, t_in_l2 = sch.load(tensor_list[0], self.input_space[0], 4, 1)
        k_sum, t_sum = sch.reduce(RMSPowReduceKernel, [t_in_l2.clone(strides=None)], self.add_space[0])
        _mean_scale = self.tensor_out_list[0].clone(scalar=1 / vocabulary_len)
        _eps_scale = self.tensor_out_list[0].clone(scalar=1e-5)
        k_mean, t_mean = sch.compute(RMSMulsAddsRsqrtKernel, [t_sum, _mean_scale, _eps_scale], self.temp_space[0])
        # k_mul_rms, t_mul_rms = sch.compute(MulKernel, [t_in_l2.clone(strides=None), t_mean], self.add_space[0], attrs={'broadcast': "m_packed"})
        k_load_weight, t_weight_l2 = sch.load(tensor_list[1], self.temp_space[2], attrs={'rdma_mode': 'broadcast'})
        k_mul, t_mul = sch.compute(RMSMulMul, [t_in_l2.clone(strides=None), t_mean, t_weight_l2.clone(strides=None)], self.add_space[0])

        k_store, _ = sch.store(self.tensor_out_list[0], self.add_space[0], 4, 1)
        return [k_load, k_sum, k_mean, k_load_weight, k_mul, k_store]

    def __core_split_m__(self, inner_or_outer: bool):
        tensor_list = []
        for t in [self.tensor_in_list[0], *self.tensor_out_list]:
            tile_map = t.tile_map
            _shape = list(t.shape)
            _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num
            _name = self.tensor_in_list[0].name + '_single_tile'
            tensor_list.append(t.clone(_name, shape=_shape))

        sch = VecSchedule()
        _, vocabulary_len = tensor_list[0].shape
        width = tensor_list[0].ele_bytes
        core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        tensor_list[0] = tensor_list[0].clone(shape=(4, vocabulary_len // 4), core_map=core_map)
        tensor_list[-1] = tensor_list[-1].clone(shape=(4, vocabulary_len // 4), core_map=core_map)

        k_load, t_in_l2 = sch.load(tensor_list[0], self.input_space[0], 4, 0)
        k_sum, t_sum = sch.reduce(RMSPowReduceKernel, [t_in_l2.clone(strides=None)], self.add_space[0])

        _t_global_sum_dst = t_sum.clone(shape=(1, 128 // width))
        k_core_gather0 = sch.core_move(_t_global_sum_dst, t_sum.addr + 128, 1, 0, 0)
        k_core_gather1 = sch.core_move(_t_global_sum_dst, t_sum.addr + 128 * 2, 2, 0, 0)
        k_core_gather2 = sch.core_move(_t_global_sum_dst, t_sum.addr + 128 * 3, 3, 0, 0)
        t_per_core_sum = t_sum.clone(shape=(4, 128 // width), core_map=ParallelDataMap(0, 1, [0]))
        k_global_sum, t_global_sum = sch.reduce(ReduceSumKernel, t_per_core_sum, self.temp_space[0], attrs={'axis': -2})
        k_core_move0 = sch.core_move(t_global_sum, t_global_sum.addr, 0, 1, 0)
        k_core_move1 = sch.core_move(t_global_sum, t_global_sum.addr, 0, 2, 0)
        k_core_move2 = sch.core_move(t_global_sum, t_global_sum.addr, 0, 3, 0)

        _mean_scale = self.tensor_out_list[0].clone(scalar=1 / vocabulary_len)
        _eps_scale = self.tensor_out_list[0].clone(scalar=1e-5)
        t_mean_src = t_global_sum.clone(shape=(4, 128 // width), core_map=core_map)

        k_mean, t_mean = sch.compute(RMSMulsAddsRsqrtKernel, [t_mean_src, _mean_scale, _eps_scale], self.add_space[0])
        _weight_src = self.tensor_in_list[1].clone(shape=(4, vocabulary_len // 4))
        k_load_weight, t_weight_l2 = sch.load(_weight_src, self.temp_space[2], 4, 0)
        k_mul, t_mul = sch.compute(RMSMulMul, [t_in_l2.clone(strides=None), t_mean,
                                               t_weight_l2.clone(shape=(1, vocabulary_len // 4), strides=None)], self.temp_space[0])
        k_store, _ = sch.store(self.tensor_out_list[0].clone(shape=(4, vocabulary_len // 4)), self.temp_space[0], 4, 0)
        #k_load, k_sum, k_core_gather0, k_core_gather1, k_core_gather2, k_global_sum, k_core_move0,
        #        k_core_move1, k_core_move2, k_mean, k_load_weight, k_mul, k_store
        return [
            k_load, k_sum, k_core_gather0, k_core_gather1, k_core_gather2, k_global_sum, k_core_move0, k_core_move1, k_core_move2, k_mean,
            k_load_weight, k_mul, k_store
        ]

    def get_tilling_size(self, input_shape, width=2):
        if self.ck_parallel_mode() == 2:
            return -1
        else:
            tile_axis, core_axis, sequence_len, c16 = input_shape
            if core_axis % 4 != 0:
                a = (32 * 1024 // ((core_axis // 4 * 4 + 1) * c16 * width)) // 16 * 16
            else:
                a = (32 * 1024 // ((core_axis // 4) * c16 * width)) // 16 * 16
            return a

    def __lower_single_tile(self):
        for i, k in enumerate(self.main_struct):
            k.set_sbarrier([(i + 1) % 14])
            k.set_wbarrier([(i) % 14])
        self.main_struct[0].wbarrier = []
        self.main_struct[-1].set_sbarrier(self.sbarrier)

        for k in self.main_struct:
            self.job._fn(k)

    def __lower_tile_m(self):
        for i, k in enumerate(self.main_struct):
            k.set_sbarrier([(i + 1) % 14])
            k.set_wbarrier([(i) % 14])
        self.main_struct[0].wbarrier = []
        self.main_struct[-1].set_sbarrier(self.sbarrier)

        for k in self.main_struct:
            self.job._fn(k)

    def __lower_multi_tile(self):

        def rms_lower(struct):
            for k in struct.load:
                self.job._fn(k)
            # self.job._fn(struct.debug[0])
            for k in struct.pow_reduce:
                self.job._fn(k)
            if self.dump_data:
                self.job._fn(struct.dump[0])
            with self.job._if(lid != 0):
                self.job._fn(struct.gather_data[0])
                self.job._fn(struct.sync[0])
            with self.job._else():
                self.job._fn(struct.sync[3])
                self.job._fn(struct.depad[0])
                with self.job._if(sequence_len > 32):
                    self.job._fn(struct.global_sum_large[0])
                with self.job._else():
                    self.job._fn(struct.global_sum[0])
                for k in struct.core_gather_pass_1:
                    self.job._fn(k)
                self.job._fn(struct.redcue_core_pass_1[0])
                for k in struct.core_gather_pass_2:
                    self.job._fn(k)
                self.job._fn(struct.redcue_core_pass_2[0])
                self.job._fn(struct.broadcast_global_sum[0])

            for k in struct.broadcore_global_sum:
                self.job._fn(k)

            if self.dump_data:
                self.job._fn(struct.dump[1])
            self.job._fn(struct.rms)
            self.job.scalar_wait(False, [15])

            for k in struct.mul_rms:
                self.job._fn(k)
            self.job.scalar_wait(False, [1])

            self.job._fn(struct.load_weight[0])
            for k in struct.weight_separate:
                self.job._fn(k)

            for k in struct.weight_alloc:
                self.job._fn(k)

            self.job.scalar_wait(False, [15])
            for k in struct.mul_weight:
                self.job._fn(k)

            for k in struct.store:
                self.job._fn(k)

        # loading dynamic info.
        i = Var('i', dtype=SHType.int32)
        lid = Var('lid', SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]
        with self.job._if(lid == 0):
            self.job.set_inter_barrier_semaphore(6, self.tensor_in_list[0].shape[0] - 1)
        with self.job._if(sequence_len >= self.tilling_sz):
            self.job._fn(self.main_struct.sync[1])
        # exec pipline
        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.w_addrgen[0])
        if self.tensor_in_list[0].shape[1] % 4 != 0:
            self.job.set_addr_generator(self.r_addrgen[1])
            self.job.set_addr_generator(self.w_addrgen[1])
        with self.job._for(i, 0, i < sequence_len // self.tilling_sz, 1):
            rms_lower(self.main_struct)

        with self.job._if(sequence_len >= self.tilling_sz):
            with self.job._if(sequence_len % self.tilling_sz != 0):
                self.job.sync_inter_barrier([15])

        with self.job._if(sequence_len % self.tilling_sz != 0):
            self.job._fn(self.main_struct.sync[2])
            rms_lower(self.res_struct)

        # resote inter barrier semaphore.
        with self.job._if(lid == 0):
            self.job.set_inter_barrier_semaphore(6, 1)

    def __lower_static(self):

        def rms_lower(struct):
            for k in struct.load:
                self.job._fn(k)

            for k in struct.load_weight:
                self.job._fn(k)

            for k in struct.pow_reduce:
                self.job._fn(k)

            with self.job._if(lid != 0):
                self.job._fn(struct.gather_data[0])
                self.job._fn(struct.sync[0])
            with self.job._else():
                self.job._fn(struct.sync[1])
                self.job._fn(struct.gather_data[1])
                self.job._fn(struct.global_sum[0])
                self.job._fn(struct.broadcore_global_sum[0])
                self.job._fn(struct.broadcast_global_sum[0])

            self.job._fn(struct.rms[0])
            # self.job.scalar_wait(False, struct.rms[0].wbarrier)
            # self.job.scalar_wait(False, [14])
            # self.job.scalar_set(struct.store[-1].sbarrier)
            if len(struct.lora) != 0:
                self.job._fn(struct.lora[0])

            for k in struct.mul_rms:
                self.job._fn(k)

            if len(struct.lora) != 0:
                self.job._fn(struct.lora[1])

            for k in struct.store:
                self.job._fn(k)

        # loading dynamic info.
        lid = Var('lid', SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]

        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.w_addrgen[0])
        if len(self.res_struct.lora) != 0:
            self.job.set_addr_generator(self.w_addrgen[-1])

        self.job._fn(self.res_struct.sync[-1])
        i = Var('i', dtype=SHType.int32)
        with self.job._for(i, 0, i < sequence_len // 16, 1):
            with self.job._if(lid == 0):
                self.job.set_inter_barrier_semaphore(6, self.tensor_in_list[0].shape[0] - 1)
            rms_lower(self.res_struct)
            # resote inter barrier semaphore.
            with self.job._if(lid == 0):
                self.job.scalar_wait(False, [13])
                self.job.set_inter_barrier_semaphore(6, 1)

    def ck_parallel_mode(self):
        """ 1b1 single tile 1b0 multi tile."""
        if 'mode' in self.attrs and self.attrs['mode'] == 'one_tile':
            return 1
        elif 'mode' in self.attrs and self.attrs['mode'] == 'tile_m':
            return 2
        elif 'mode' in self.attrs and self.attrs['mode'] == 'group':
            return 4
        else:
            return 3

    def alloc_l2_new(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE]
        self.block_1 = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                assert t.shape[t.tile_map.axis] == t.tile_map.tile_num, '[Task][add]-nonsupport tile num != axis.'
                new_shape = t.shape
                new_shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num
                t.reshape(tuple(new_shape))
                # t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def __lower_group__(self):

        def __core_group_gt_1__():
            T, C1, b, C2 = t_in.shape
            k_ld_f, t_ld_f = sch.load_pattern(t_in, self.block_0[0], ld_info)
            k_ld_f.set_wbarrier([14])
            k_ld_f.set_sbarrier([0])
            k_ld_f.head_addr_id = 9
            k_ld_f.set_inter_sbarrier([0])
            self.job._fn(k_ld_f)

            base_len = b // L2.CORE_NUM * C2 * ele_bytes
            strides = [[base_len // L2.DMA_UNITS, L2.CORE_NUM, C1, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, base_len // L2.DMA_UNITS, 0]]
            offset = self.prod(t_ld_f.shape[1:]) // 4 * ele_bytes

            for r in range(group_num - 1):
                #ring
                k_gr, t_gr = sch.noc_write(t_ld_f.clone(strides=strides, addr=(self.block_0[0] + r * L2.L2_GROUP_SIZE)),
                                           (self.block_0[0] + (r + 1) * L2.L2_GROUP_SIZE),
                                           NocKind.noc_groupring,
                                           strides=strides)
                k_gr.set_wbarrier([(2 * r + 0) % 14])
                k_gr.set_sbarrier([(2 * r + 1) % 14])
                k_gr.set_inter_wbarrier([(2 * r + 0) % 14])
                k_gr.set_inter_sbarrier([(2 * r + 1) % 14])
                self.job._fn(k_gr)

                #dlt
                t_gr_src = t_gr.clone(strides=None, shape=(T, C1, b // 4, C2))
                t_gr_dst = t_gr.clone('group_dlt', addr=((r + 1) * offset + self.block_0[0]), strides=None, shape=(T, C1, b // 4, C2))
                k_dlt = sch.dlt(t_gr_src, t_gr_dst)
                k_dlt.set_wbarrier([(2 * r + 1) % 14])
                k_dlt.set_sbarrier([(2 * r + 2) % 14])
                k_dlt.head_addr_id = 9
                k_dlt.set_inter_wbarrier([(2 * r + 1) % 14])
                k_dlt.set_inter_sbarrier([(2 * r + 2) % 14])
                self.job._fn(k_dlt)

                #trans
            len0 = C2 * ele_bytes // 16
            str0 = 1
            len1 = C1 * group_num
            str1 = b // 4 * C2 * ele_bytes // 16
            len2 = b // 4
            str2 = len0
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
            t_in_all = t_ld_f.clone('t_in_all', shape=(T, C1 * group_num, b // 4, C2), strides=strides)
            core_map = ParallelDataMap(1, 4, [i for i in range(4)])
            t_trans = t_gr_src.clone('trans', shape=(T, b // 4, C1 * group_num, C2), core_map=core_map, strides=None, addr=self.block_0[1])
            k_trans = sch.dlt(t_in_all, t_trans)
            k_trans.set_wbarrier([(2 * (group_num - 1)) % 14])
            k_trans.set_sbarrier([(2 * (group_num - 1) + 1) % 14])
            k_trans.set_inter_wbarrier([(2 * (group_num - 1)) % 14])
            self.job._fn(k_trans)
            t_trans = sch.reshape(t_trans, (1, b, self.prod(t_trans.shape[2:])), core_map_axis=1)

            #power-rds
            k_pow_rds, t_pow_rds = sch.reduce(RMSPowReduceKernel, [t_trans.clone(strides=None)], self.block_1[0], SHType.fp32)  #vector 2-1
            k_pow_rds.set_wbarrier([(2 * (group_num - 1) + 1) % 14])
            k_pow_rds.set_sbarrier([(2 * (group_num - 1) + 2) % 14])
            self.job._fn(k_pow_rds)

            k_mean, t_mean = sch.compute(RMSMulsAddsRsqrtKernel, [t_pow_rds, _mean_scale, _eps_scale], self.block_1[1])  # vector 3
            k_mean.set_wbarrier([(2 * (group_num - 1) + 2) % 14])
            k_mean.set_sbarrier([(2 * (group_num - 1) + 3) % 14])
            self.job._fn(k_mean)

            k_weight, t_weight = sch.load(self.tensor_in_list[1], self.block_2[0], attrs={'rdma_mode': 'broadcast'})  # 5
            k_weight.set_wbarrier([(2 * (group_num - 1) + 3) % 14])
            k_weight.set_sbarrier([(2 * (group_num - 1) + 4) % 14])
            self.job._fn(k_weight)

            len0 = t_trans.shape[-1] // group_num * ele_bytes // 32
            str0 = 1
            len1 = b // 4
            str1 = t_trans.shape[-1] * ele_bytes // 32
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
            t_trans_slice = t_trans.clone(shape=(1, b, t_trans.shape[-1] // group_num), strides=strides)
            k_mul, t_res = sch.compute(RMSMulMul, [t_trans_slice, t_mean, t_weight], self.block_3[0], no_trans=False)  # 6
            k_mul.set_wbarrier([(2 * (group_num - 1) + 4) % 14])
            k_mul.set_sbarrier([(2 * (group_num - 1) + 5) % 14])
            self.job._fn(k_mul)

            #trans_b
            len0 = C2 * ele_bytes // 16
            str0 = 1
            len1 = b // 4
            str1 = C1 * C2 * ele_bytes // 16
            len2 = C1
            str2 = len0
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
            t_res_copy = t_res.clone('res_trans', shape=(1, b // 4, C1, C2), strides=strides)

            core_map = ParallelDataMap(2, 4, [i for i in range(4)])
            t_res_trans = t_res.clone('trans', shape=(1, C1, b // 4, C2), core_map=core_map, strides=None, addr=self.block_3[1])  # 2
            k_trans_b = sch.dlt(t_res_copy, t_res_trans)
            k_trans_b.set_wbarrier([(2 * (group_num - 1) + 5) % 14])
            k_trans_b.set_sbarrier([(2 * (group_num - 1) + 6) % 14])
            self.job._fn(k_trans_b)

            t_res_trans = sch.reshape(t_res_trans, (1, C1, b, C2), core_map_axis=2)
            k_store, _ = sch.store_pattern(t_res_trans, self.tensor_out_list[0].addr, sv_info)
            k_store.set_wbarrier([(2 * (group_num - 1) + 6) % 14])
            k_store.set_sbarrier([14])
            self.job._fn(k_store)

        def __core_group_le_1_():
            T, C1, b, C2 = t_in.shape
            #load
            k_ld_f, t_ld_f = sch.load_pattern(t_in, self.block_0[0], ld_info)
            k_ld_f.set_wbarrier([14])
            k_ld_f.set_sbarrier([0])
            self.job._fn(k_ld_f)

            #trans
            len0 = C2 * ele_bytes // 16
            str0 = 1
            len1 = C1
            str1 = b // 4 * C2 * ele_bytes // 16
            len2 = b // 4
            str2 = len0
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
            t_in_all = t_ld_f.clone('in_all', shape=(T, C1, b // 4, C2), strides=strides)
            core_map = ParallelDataMap(1, 4, [i for i in range(4)])
            t_trans = t_ld_f.clone('t_trans',
                                   shape=(T, int(b // (4 * group_num)), int(C1 * group_num), C2),
                                   strides=None,
                                   addr=self.block_0[1],
                                   core_map=core_map)
            k_trans = sch.dlt(t_in_all, t_trans)
            k_trans.set_wbarrier([0])
            k_trans.set_sbarrier([1])
            self.job._fn(k_trans)

            #power_rds
            k_pow_rds, t_pow_rds = sch.reduce(RMSPowReduceKernel, [t_trans.clone(shape=(T, int(b // group_num), int(C1 * C2 * group_num)))],
                                              self.block_1[0], SHType.fp32)
            k_pow_rds.set_wbarrier([1])
            k_pow_rds.set_sbarrier([2])
            self.job._fn(k_pow_rds)

            #rms
            k_mean, t_mean = sch.compute(RMSMulsAddsRsqrtKernel, [t_pow_rds, _mean_scale, _eps_scale], self.block_1[1])
            k_mean.set_wbarrier([2])
            k_mean.set_sbarrier([3])
            self.job._fn(k_mean)

            #weight
            k_weight, t_weight = sch.load(self.tensor_in_list[1], self.block_2[0], attrs={'rdma_mode': 'broadcast'})  # 5
            k_weight.set_wbarrier([3])
            k_weight.set_sbarrier([4])
            self.job._fn(k_weight)

            #RMSMulMul
            t_trans = sch.reshape(t_trans, shape=(T, int(b // group_num), int(C1 * C2 * group_num)))
            k_tmp, t_tmp = sch.compute(MulKernel, [t_trans, t_mean], self.block_2[1], attrs={'broadcast': 'm_packed', 'alloc_new': True})
            self.job._fn(k_tmp)
            t_tmp = sch.reshape(t_tmp, shape=(T, b, C1 * C2))
            k_mul, t_res = sch.compute(MulKernel, [t_tmp, t_weight], self.block_3[0], attrs={'broadcast': 'n', 'alloc_new': True})
            k_mul.set_wbarrier([4])
            k_mul.set_sbarrier([5])
            self.job._fn(k_mul)

            #transb
            len0 = C2 * ele_bytes // 16
            str0 = 1
            len1 = b // 4
            str1 = C1 * C2 * ele_bytes // 16
            len2 = C1
            str2 = len0
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
            t_res_copy = t_res.clone('res_copy', shape=(1, b // 4, C1, C2), strides=strides)

            core_map = ParallelDataMap(2, 4, [i for i in range(4)])
            t_res_trans = t_res.clone('trans', shape=(1, C1, b // 4, C2), core_map=core_map, strides=None, addr=self.block_3[1])  # 2
            k_trans_b = sch.dlt(t_res_copy, t_res_trans)
            k_trans_b.set_wbarrier([5])
            k_trans_b.set_sbarrier([6])
            self.job._fn(k_trans_b)

            t_res_trans = sch.reshape(t_res_trans, (1, C1, b, C2), core_map_axis=2)
            k_store, _ = sch.store_pattern(t_res_trans, self.tensor_out_list[0].addr, sv_info)
            k_store.set_wbarrier([6])
            k_store.set_sbarrier([14])
            self.job._fn(k_store)
        lid = Var('lid', SHType.int32)
        
        with self.job._if(lid < self.attrs['tile_used']):
            assert 'group_num' in self.attrs, 'attrs which need not found'
            if self.attrs['group_num'] > 1:
                self.job._group_init(self.attrs['group_num'])
            T, C1, b, C2 = self.tensor_in_list[0].shape
            group_num = self.attrs['group_num']
            self.alloc_l2_new()
            sch = VecSchedule()
            self.tile_split()
            in0_shape = self.tensor_in_list[0].shape
            if len(in0_shape) == 5:
                self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(T, in0_shape[1], in0_shape[2] * in0_shape[3], in0_shape[4]))
                self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=(T, in0_shape[1], in0_shape[2] * in0_shape[3], in0_shape[4]))
            B = self.tensor_in_list[0].shape[2]
            m_unit = 16

            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, m_unit)
            _, t_out_addr_gen = sch.tilling_new(self.tensor_out_list[0], 2, m_unit)
            t_in = sch.c_map_remap(t_in, 2, 4, [0, 1, 2, 3])
            ld_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B)
            sv_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B)
            sv_info.tcm_region = self.tensor_out_list[0].tcm_region

            i = Var('i', dtype=SHType.int32)
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
            self.job.scalar_set([14])

            ele_bytes = t_in.ele_bytes

            valid_length = self.attrs[VectorAttrs.valid_len]
            _mean_scale = self.tensor_out_list[0].clone(scalar=1 / valid_length)
            _eps_scale = self.tensor_out_list[0].clone(scalar=self.attrs['eps'])

            with self.job._for(i, 0, i < B // m_unit, 1):
                if group_num > 1:
                    group_num = int(group_num)
                    __core_group_gt_1__()
                else:
                    __core_group_le_1_()

            self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)
        return self.job

    def __core_single_tile__(self, t_in, out_addr, info_ld: SplitInfo, info_sv: SplitInfo, sch: VecSchedule):
        #ld
        T, C1, B, C2 = t_in.shape
        k_ld_in, t_ld_in = sch.load_pattern(t_in, self.block_0[0], info_ld)  #Rdma 0 [1, 32, 4, 16]
        k_ld_in.set_wbarrier([14])
        k_ld_in.set_sbarrier([0])

        #trans
        k_trans, t_trans = sch.trans(t_ld_in, self.block_0[1], [0, 2, 1, 3])
        k_trans.set_wbarrier([0])
        k_trans.set_sbarrier([1])
        t_in_all = sch.reshape(t_trans, (T, t_trans.shape[1], self.prod(t_trans.shape[2:])))

        #pow_rds
        k_pow_rds, t_pow_rds = sch.reduce(RMSPowReduceKernel, [t_in_all.clone(strides=None)], self.block_1[0], SHType.fp32)
        k_pow_rds.set_wbarrier([1])
        k_pow_rds.set_sbarrier([2])

        # rmsmulsaddsRsqrt
        sq_len = self.attrs[VectorAttrs.valid_len]
        _mean_scale = self.tensor_out_list[0].clone(scalar=1 / sq_len)
        _eps_scale = self.tensor_out_list[0].clone(scalar=self.attrs['eps'])
        k_mean, t_mean = sch.compute(RMSMulsAddsRsqrtKernel, [t_pow_rds, _mean_scale, _eps_scale], self.block_1[1])
        k_mean.set_wbarrier([2])
        k_mean.set_sbarrier([3])

        #ld weight
        k_weight, t_weight = sch.load(self.tensor_in_list[1], self.block_2[0], attrs={'rdma_mode': 'broadcast'})
        k_weight.set_wbarrier([3])
        k_weight.set_sbarrier([4])

        #dltself.core_size = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // L2.DMA_UNITS
        w_ele_bytes = self.tensor_in_list[1].ele_bytes
        strides = [[C2 * w_ele_bytes // 16, C1, 1, 1], [1, self.tensor_in_list[1].shape[-1] * w_ele_bytes // 16, 0, 0]]

        t_weight_copy = t_weight.clone(addr=self.block_2[1], strides=None, shape=(C1, C2))
        k_dlt = sch.dlt(t_weight.clone(shape=(1, C1 * C2), strides=strides), t_weight_copy)
        k_dlt.set_wbarrier([4])
        k_dlt.set_sbarrier([5])

        #mulmul
        k_mul, t_mul = sch.compute(RMSMulMul, [t_in_all, t_mean, t_weight_copy], self.block_3[0], attrs={'alloc_new': 1})
        k_mul.set_wbarrier([5])
        k_mul.set_sbarrier([6])

        #trans
        t_mul = sch.reshape(t_mul, (T, B, C1, C2))
        k_trans_b, t_res = sch.trans(t_mul, self.block_3[1], [0, 2, 1, 3])
        k_trans_b.set_wbarrier([6])
        k_trans_b.set_sbarrier([7])
        #stosre
        k_store, _ = sch.store_pattern(t_res, out_addr, info_sv)
        k_store.set_wbarrier([7])
        k_store.set_sbarrier([14])

        return [k_ld_in, k_trans, k_pow_rds, k_mean, k_weight, k_dlt, k_mul, k_trans_b, k_store]

    def __lower_one_tile__(self):
        self.alloc_l2_new()
        sch = VecSchedule()
        T, C1, B, C2 = self.tensor_in_list[0].shape
        _width = self.tensor_in_list[0].ele_bytes
        max_batch = 16
        if max_batch < B:
            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_batch)
            t_out, t_out_addr_gen = sch.tilling_new(self.tensor_out_list[0], 2, max_batch)
            t_in = sch.c_map_remap(t_in, 2, 4, [0, 1, 2, 3])
            ld_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B)
            sv_info = SplitInfo(LayoutKind.K16, [2], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B)

            # ld_rem_info = SplitInfo(LayoutKind.K16, [2], before_tilling=B, out_tile_axis=2)
            # sv_rem_info = SplitInfo(LayoutKind.K16, [2], before_tilling=B, out_tile_axis=2)
        else:
            t_in = self.tensor_in_list[0]
            t_out = self.tensor_out_list[0]
            ld_info = SplitInfo(LayoutKind.K16, [2])
            sv_info = SplitInfo(LayoutKind.K16, [2])
            # ld_rem_info = SplitInfo(LayoutKind.K16, [2])
            # sv_rem_info = SplitInfo(LayoutKind.K16, [2])
        sv_info.tcm_region = self.tensor_out_list[0].tcm_region
        # sv_rem_info.tcm_region = self.tensor_out_list[0].tcm_region

        shape_rem = B % max_batch
        tcm_addr_offset = B // max_batch * max_batch * C2 * _width
        t_in_rem = t_in.clone(shape=(1, C1, shape_rem, C2), addr=t_in.addr + tcm_addr_offset)

        exec_loop = self.__core_single_tile__(t_in, self.tensor_out_list[0].addr, ld_info, sv_info, sch)

        # if shape_rem != 0:
        #     out_addr = t_out.addr + tcm_addr_offset // t_in.ele_bytes * t_out.ele_bytes
        #     exec_rem = self.__core_single_tile__(t_in_rem, out_addr, ld_rem_info, sv_rem_info, sch)

        #lower + sync
        i = Var('i', dtype=SHType.int32)
        if max_batch < B:
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < B // max_batch, 1):
            self.job._fn(exec_loop[0])  # ld_in
            self.job._fn(exec_loop[1])  # trans
            self.job._fn(exec_loop[2])  # pow_rds
            self.job._fn(exec_loop[3])  # rmsmulsaddsRsqrt
            self.job._fn(exec_loop[4])  # ld_weight
            self.job._fn(exec_loop[5])  # dlt
            self.job._fn(exec_loop[6])  # mulmul
            self.job._fn(exec_loop[7])  # trans_b
            self.job._fn(exec_loop[8])  # store
        # if shape_rem != 0:
        #     self.job._fn(exec_rem[0])   # ld_in
        #     self.job._fn(exec_rem[1])   # trans
        #     self.job._fn(exec_rem[2])   # pow_rds
        #     self.job._fn(exec_rem[3])   # rmsmulsaddsRsqrt
        #     self.job._fn(exec_rem[4])   # ld_weight
        #     self.job._fn(exec_rem[5])   # dlt
        #     self.job._fn(exec_rem[6])   # mulmul
        #     self.job._fn(exec_rem[7])   # trans_b
        #     self.job._fn(exec_rem[8])   # store
        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)

        return self.job

    def lower(self):
        # loading dynamic info.
        i = Var('i', dtype=SHType.int32)
        lid = Var('lid', SHType.int32)
        self.job.loading_variable(self.search_vars(), self.vars_address)
        if self.ck_parallel_mode() == 4:
            # with self.job._if(lid < self.attrs['tile_used']):
            #     self.job._job(self.__lower_group__())
            # self.job.scalar_set(self.sbarrier)
            # return self.job
            return self.__lower_group__()
        # generate schedule info.
        self.schedule(lid)
        # lowering.
        self.job.scalar_wait(0, self.wbarrier)
        if self.ck_parallel_mode() == 1:
            # self.__lower_single_tile()
            self.__lower_one_tile__()
        elif self.ck_parallel_mode() == 2:
            self.__lower_tile_m()
        else:
            if self.tensor_in_list[0].shape[-1] != self.tensor_in_list[1].shape[-1]:
                self.__lower_static()
            else:

                self.__lower_multi_tile()


#            if self.tensor_in_list[0].is_dynamic_shape():
#                self.__lower_multi_tile()
#            else:
#                self.__lower_static()

        return self.job

    """discard."""

    def old_lower(self):
        # tile specify axis according to tile map.
        tensor_list = self.tile_parallel()
        # load var from ddr to c.
        self.job.loading_variable(self.search_vars(), self.vars_address)
        # split l2 for input output and temp.
        # support max m is 512.data
        l2_groups = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 1, L2.L2_GROUP_SIZE * 1, L2.L2_GROUP_SIZE * 1]
        layout = tensor_list[0].shape
        ele_width = self.tensor_in_list[0].ele_bytes
        m_ceil = self.job._var_init('m_ceil', SHType.int32, TernaryOp(layout[2], 128 // ele_width, '>'))
        m_ceil_aligned_128 = self.job._var_init('m_ceil_aligned_128', SHType.int32, BracketExpr(m_ceil * ele_width + 127) / 128 * 128 / ele_width)
        m_ceil_aligned_128_fp32 = self.job._var_init('m_ceil_aligned_128_fp32', SHType.int32, BracketExpr(m_ceil * 4 + 127) / 128 * 128 / 4)
        reduce_axis_len = layout[1] * layout[-1] * ele_width
        # tilling tensor.
        tensor_size_per_core = layout[2] * layout[3] * ele_width
        v_tensor_size_per_core = self.job._var_init('tensor_size_per_core', SHType.int32, tensor_size_per_core)

        input_l2_name = tensor_list[0].name + '_l2'
        input_tcm_name = tensor_list[0].name + '_tcm'
        output_l2_name = tensor_list[-1].name + '_l2'
        output_tcm_name = tensor_list[-1].name + '_tcm'

        core_map = ParallelDataMap(0, tile_num=4, tile_id_list=[i for i in range(4)])
        core_shape = (layout[1], layout[2], layout[3])

        load_tensor_tcm = tensor_list[0].clone(name=input_tcm_name, addr=self.tensor_in_list[0].addr)
        store_tensor_tcm = tensor_list[-1].clone(name=output_tcm_name, addr=self.tensor_out_list[0].addr)
        weight_tensor_tcm = tensor_list[1].clone(name='weight_tcm', addr=self.tensor_in_list[1].addr)

        load_tensor_l2 = tensor_list[0].clone(input_l2_name,
                                              loc=BufferType.L2,
                                              addr=0,
                                              shape=core_shape,
                                              strides=[[v_tensor_size_per_core / 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                                              core_map=core_map)

        load_weight_l2 = tensor_list[1].clone('weight', loc=BufferType.L2, addr=l2_groups[0] * 2 + l2_groups[2] * 2, core_map=core_map)

        dlt_weight_l2 = tensor_list[1].clone('weight_dlt',
                                             loc=BufferType.L2,
                                             addr=l2_groups[0] * 2 + l2_groups[2] * 3,
                                             strides=[[layout[-1] * ele_width // 16, 4, 1, 1], [1, 128 // 16, 0, 0]])

        weight_c0_map = ParallelDataMap(0, tile_num=1, tile_id_list=[0])
        weight_c1_map = ParallelDataMap(0, tile_num=1, tile_id_list=[1])
        weight_c2_map = ParallelDataMap(0, tile_num=1, tile_id_list=[2])
        weight_c3_map = ParallelDataMap(0, tile_num=1, tile_id_list=[3])
        weight_core0_l2 = tensor_list[1].clone('weight_core1',
                                               loc=BufferType.L2,
                                               shape=(1, m_ceil),
                                               core_map=weight_c0_map,
                                               addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 0)
        weight_core1_l2_dst = tensor_list[1].clone('weight_core1',
                                                   loc=BufferType.L2,
                                                   shape=(1, m_ceil),
                                                   core_map=weight_c1_map,
                                                   addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 0)
        weight_core2_l2_dst = tensor_list[1].clone('weight_core1',
                                                   loc=BufferType.L2,
                                                   shape=(1, m_ceil),
                                                   core_map=weight_c2_map,
                                                   addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 0)
        weight_core3_l2_dst = tensor_list[1].clone('weight_core1',
                                                   loc=BufferType.L2,
                                                   shape=(1, m_ceil),
                                                   core_map=weight_c3_map,
                                                   addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 0)

        weight_core1_l2 = tensor_list[1].clone('weight_core1',
                                               loc=BufferType.L2,
                                               shape=(1, m_ceil),
                                               core_map=weight_c0_map,
                                               addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 128 * 1)
        weight_core2_l2 = tensor_list[1].clone('weight_core1',
                                               loc=BufferType.L2,
                                               shape=(1, m_ceil),
                                               core_map=weight_c0_map,
                                               addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 128 * 2)
        weight_core3_l2 = tensor_list[1].clone('weight_core1',
                                               loc=BufferType.L2,
                                               shape=(1, m_ceil),
                                               core_map=weight_c0_map,
                                               addr=l2_groups[0] * 2 + l2_groups[2] * 3 + 128 * 3)

        src_l2 = tensor_list[-1].clone('src_l2',
                                       loc=BufferType.L2,
                                       addr=l2_groups[0],
                                       dtype=SHType.fp32,
                                       shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                       core_map=core_map,
                                       strides=[[4, m_ceil_aligned_128_fp32 * 4 // 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]])

        src_l2_2 = tensor_list[-1].clone('src_l2_2',
                                         loc=BufferType.L2,
                                         addr=l2_groups[0] * 2,
                                         dtype=SHType.fp32,
                                         shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                         core_map=core_map,
                                         strides=[[4, m_ceil_aligned_128_fp32 * 4 // 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]])

        src_l2_3 = tensor_list[-1].clone('src_l2_3',
                                         loc=BufferType.L2,
                                         addr=l2_groups[0] * 2 + l2_groups[2],
                                         shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                         core_map=core_map,
                                         dtype=SHType.fp32,
                                         strides=[[4, m_ceil_aligned_128_fp32 * 4 // 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]])

        # buffer for accept data from other tile.
        noc_res_l2 = tensor_list[-1].clone('noc_res',
                                           loc=BufferType.NOC_L2,
                                           addr=l2_groups[0],
                                           dtype=SHType.fp32,
                                           shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                           core_map=core_map,
                                           strides=[[4, m_ceil_aligned_128_fp32 * 4 / 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]],
                                           inter_addr_id=1)

        noc_res_l2_2 = tensor_list[-1].clone('noc_res_2',
                                             loc=BufferType.NOC_L2,
                                             addr=l2_groups[0] * 2,
                                             dtype=SHType.fp32,
                                             strides=[[4, m_ceil_aligned_128_fp32 * 4 / 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]],
                                             shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                             core_map=core_map,
                                             inter_addr_id=1)

        noc_res_l2_3 = tensor_list[-1].clone('noc_res_3',
                                             loc=BufferType.NOC_L2,
                                             addr=l2_groups[0] * 2 + l2_groups[2],
                                             dtype=SHType.fp32,
                                             strides=[[4, m_ceil_aligned_128_fp32 * 4 / 128, 1, 1], [L2.L2_SIZE // 128, 1, 0, 0]],
                                             shape=(layout[1], 1, m_ceil_aligned_128_fp32),
                                             core_map=core_map,
                                             inter_addr_id=1)
        # merge core axis tensor.
        reduce_res_core_0_map = ParallelDataMap(-1, 1, [0])
        reduce_res_core_1_map = ParallelDataMap(-1, 1, [1])
        reduce_res_core_2_map = ParallelDataMap(-1, 1, [2])
        reduce_res_core_3_map = ParallelDataMap(-1, 1, [3])
        reduce_core_0_res_dst = tensor_list[-1].clone('core0_l2',
                                                      loc=BufferType.L2,
                                                      addr=l2_groups[0] * 2,
                                                      shape=(m_ceil,),
                                                      dtype=SHType.fp32,
                                                      core_map=reduce_res_core_0_map)

        reduce_core_1_res_dst = tensor_list[-1].clone('core1_l2',
                                                      loc=BufferType.L2,
                                                      addr=l2_groups[0] * 2,
                                                      shape=(m_ceil,),
                                                      dtype=SHType.fp32,
                                                      core_map=reduce_res_core_1_map)

        move_core_2_1_res_dst = tensor_list[-1].clone('core0_l2_2',
                                                      loc=BufferType.L2,
                                                      addr=l2_groups[0] * 2,
                                                      shape=(m_ceil,),
                                                      dtype=SHType.fp32,
                                                      core_map=reduce_res_core_0_map)

        move_core_2_1_res = tensor_list[-1].clone('core1_l2_2',
                                                  loc=BufferType.L2,
                                                  addr=l2_groups[0] * 2 + l2_groups[2],
                                                  shape=(m_ceil,),
                                                  dtype=SHType.fp32,
                                                  core_map=reduce_res_core_1_map)

        reduce_core_2_res = tensor_list[-1].clone('core2_l2',
                                                  loc=BufferType.L2,
                                                  addr=l2_groups[0],
                                                  dtype=SHType.fp32,
                                                  shape=(m_ceil,),
                                                  core_map=reduce_res_core_2_map)
        reduce_core_3_res = tensor_list[-1].clone('core3_l2',
                                                  loc=BufferType.L2,
                                                  addr=l2_groups[0],
                                                  dtype=SHType.fp32,
                                                  shape=(m_ceil,),
                                                  core_map=reduce_res_core_3_map)
        # store global reduce_sum to tcm.
        tcm_global_sum_res = tensor_list[-1].clone('global_sum_tcm',
                                                   loc=BufferType.TCM,
                                                   dtype=SHType.fp32,
                                                   addr=self.tensor_out_list[0].addr,
                                                   shape=(m_ceil,))
        l2_global_sum_src = tensor_list[-1].clone('global_sum_l2_src', loc=BufferType.L2, addr=l2_groups[0], dtype=SHType.fp32, shape=(m_ceil,))
        # mean tensor
        mean_core_map = ParallelDataMap(0, tile_num=4, tile_id_list=[i for i in range(4)])
        l2_global_mean = tensor_list[-1].clone('global_mean_l2',
                                               loc=BufferType.L2,
                                               addr=l2_groups[0],
                                               dtype=SHType.fp32,
                                               shape=(4, m_ceil),
                                               core_map=mean_core_map)
        _input_shape = self.tensor_in_list[0].shape
        mean_tensor = tensor_list[-1].clone('mean', scalar=1 / (_input_shape[0] * _input_shape[1] * _input_shape[-1]))
        eps_tensor = tensor_list[-1].clone('epsilon', scalar=1e-5)

        l2_global_mean_res = tensor_list[-1].clone('global_mean_res',
                                                   loc=BufferType.L2,
                                                   addr=l2_groups[0] * 2,
                                                   dtype=SHType.bf16,
                                                   shape=(4, m_ceil),
                                                   core_map=mean_core_map)
        # mul rms and mul weight tensor.
        rms_l2 = tensor_list[-1].clone('rms', loc=BufferType.L2, addr=l2_groups[0] * 2, shape=(4, layout[2]), core_map=mean_core_map)
        mul_rms_res = tensor_list[-1].clone('rms_res',
                                            loc=BufferType.L2,
                                            addr=l2_groups[0] * 2 + l2_groups[2],
                                            shape=(layout[1], layout[2], layout[-1]),
                                            core_map=mean_core_map)
        mul_weight_res = tensor_list[0].clone('mul_weight_res',
                                              loc=BufferType.L2,
                                              addr=l2_groups[0],
                                              shape=(layout[1], layout[2], layout[3]),
                                              core_map=mean_core_map)

        store_res = tensor_list[-1].clone('store_res',
                                          loc=BufferType.L2,
                                          addr=l2_groups[0],
                                          shape=(4, layout[2], layout[3]),
                                          core_map=mean_core_map,
                                          strides=[[v_tensor_size_per_core / 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        # [[4, v_tensor_size_per_core / 128, 4, 1, 1],
        #                                           [L2.L2_SIZE // 128, 1, 0, 0]],
        # construct kernel.
        load_kernel = KlRDMA('load')
        load_kernel.construct([copy.deepcopy(load_tensor_tcm)], [copy.deepcopy(load_tensor_l2)], {})
        load_kernel.set_sbarrier([1])

        reduce_sum_kernel = RMSPowReduceKernel('first_reducesum')
        reduce_sum_kernel.construct([copy.deepcopy(load_tensor_l2)], [copy.deepcopy(src_l2)], {})
        reduce_sum_kernel.set_wbarrier([1])
        reduce_sum_kernel.set_sbarrier([2])
        reduce_sum_kernel.set_inter_sbarrier([6])
        reduce_sum_kernel.set_head_addr_id(1)

        k_write_to_next = KlWDMA('write_to_next')
        k_write_to_next.construct([copy.deepcopy(src_l2)], [copy.deepcopy(noc_res_l2_2)], {})
        k_write_to_next.set_wbarrier([2])
        k_write_to_next.set_sbarrier([4, 10])
        k_write_to_next.set_inter_sbarrier([5])
        k_write_to_next.set_inter_wbarrier([6])
        k_write_to_next.set_head_addr_id(1)

        k_write_to_next_2 = KlWDMA("write_to_next_2")
        k_write_to_next_2.construct([copy.deepcopy(src_l2_2)], [copy.deepcopy(noc_res_l2)], {'reuse': 1})
        k_write_to_next_2.set_wbarrier([10])
        k_write_to_next_2.set_sbarrier([11])
        k_write_to_next_2.set_inter_sbarrier([8])
        k_write_to_next_2.set_inter_wbarrier([7])
        k_write_to_next_2.set_head_addr_id(1)

        k_write_to_next_3 = KlWDMA("write_to_next_3")
        k_write_to_next_3.construct([copy.deepcopy(src_l2)], [copy.deepcopy(noc_res_l2_3)], {'reuse': 1})
        k_write_to_next_3.set_wbarrier([12])
        k_write_to_next_3.set_sbarrier([13])
        k_write_to_next_3.set_inter_sbarrier([10])
        k_write_to_next_3.set_inter_wbarrier([9])
        k_write_to_next_3.set_head_addr_id(1)

        k_write_to_next_4 = KlWDMA("write_to_next_4")
        k_write_to_next_4.construct([copy.deepcopy(src_l2_3)], [copy.deepcopy(noc_res_l2_2)], {'reuse': 1})
        k_write_to_next_4.set_wbarrier([14])
        k_write_to_next_4.set_sbarrier([1])
        k_write_to_next_4.set_inter_sbarrier([12])
        k_write_to_next_4.set_inter_wbarrier([11])
        k_write_to_next_4.set_head_addr_id(1)

        k_add = AddKernel('add')
        k_add.construct([copy.deepcopy(src_l2), copy.deepcopy(noc_res_l2_2)], [copy.deepcopy(src_l2_3)], {})
        k_add.set_wbarrier([4])
        k_add.set_inter_wbarrier([5])
        k_add.set_inter_sbarrier([7])
        k_add.set_head_addr_id(1)
        k_add.set_sbarrier([10])

        k_add_2 = AddKernel('add_2')
        k_add_2.construct([copy.deepcopy(src_l2_3), copy.deepcopy(noc_res_l2)], [copy.deepcopy(src_l2_2)], {'reuse': 1})
        k_add_2.set_sbarrier([12])
        k_add_2.set_wbarrier([11])
        k_add_2.set_inter_wbarrier([8])
        k_add_2.set_inter_sbarrier([9])
        k_add_2.set_head_addr_id(1)

        k_add_3 = AddKernel('add_3')
        k_add_3.construct([copy.deepcopy(src_l2_2), copy.deepcopy(noc_res_l2_3)], [copy.deepcopy(src_l2)], {'reuse': 1})
        k_add_3.set_wbarrier([13])
        k_add_3.set_sbarrier([14])
        k_add_3.set_inter_wbarrier([10])
        k_add_3.set_inter_sbarrier([11])
        k_add_3.set_head_addr_id(1)

        k_add_4 = AddKernel('add_4')
        k_add_4.construct([copy.deepcopy(src_l2), copy.deepcopy(noc_res_l2_2)], [copy.deepcopy(src_l2_3)], {'reuse': 1})
        k_add_4.set_wbarrier([1])
        k_add_4.set_sbarrier([10])
        k_add_4.set_inter_wbarrier([12])
        k_add_4.set_inter_sbarrier([7])
        k_add_4.set_head_addr_id(1)
        # merge core axis kernel.
        k_c3_to_c1 = KlTDMA('core4tocore2')
        k_c3_to_c1.construct([copy.deepcopy(reduce_core_3_res)], [copy.deepcopy(reduce_core_1_res_dst)])
        k_c3_to_c1.set_inter_wbarrier([11])
        k_c3_to_c1.set_wbarrier([14])
        k_c3_to_c1.set_sbarrier([1])

        k_c2_to_c0 = KlTDMA('core3tocore1')
        k_c2_to_c0.construct([copy.deepcopy(reduce_core_2_res)], [copy.deepcopy(reduce_core_0_res_dst)], {'reuse': 1})
        k_c2_to_c0.set_wbarrier([1])
        k_c2_to_c0.set_sbarrier([2])

        k_add_merge_0 = AddKernel('add_merge_0')
        k_add_merge_0.construct([copy.deepcopy(src_l2), copy.deepcopy(src_l2_2)], [copy.deepcopy(src_l2_3)], {'reuse': 1})
        k_add_merge_0.set_wbarrier([2])
        k_add_merge_0.set_sbarrier([3])

        k_c1_to_c0 = KlTDMA('core2tocore1')
        k_c1_to_c0.construct([copy.deepcopy(move_core_2_1_res)], [copy.deepcopy(move_core_2_1_res_dst)], {'reuse': 1})
        k_c1_to_c0.set_wbarrier([3])
        k_c1_to_c0.set_sbarrier([4])

        k_add_merge_1 = AddKernel('add_merge_1')
        k_add_merge_1.construct([copy.deepcopy(src_l2_3), copy.deepcopy(src_l2_2)], [copy.deepcopy(src_l2)], {'reuse': 1})
        k_add_merge_1.set_wbarrier([4])
        k_add_merge_1.set_sbarrier([5])
        # broadcast global reducesum res.
        k_store_global_reducesum = KlWDMA('store_global_res')
        k_store_global_reducesum.construct([copy.deepcopy(l2_global_sum_src)], [copy.deepcopy(tcm_global_sum_res)], {})
        k_store_global_reducesum.set_wbarrier([5])
        k_store_global_reducesum.set_sbarrier([6])

        k_load_global_resducesum = KlRDMA('load_global_res')
        k_load_global_resducesum.construct([copy.deepcopy(tcm_global_sum_res)], [copy.deepcopy(l2_global_sum_src)], {'rdma_mode': 'broadcast'})
        k_load_global_resducesum.set_wbarrier([6])
        k_load_global_resducesum.set_sbarrier([7, 2])
        # mean adds rsqrt kernel
        k_denominator_kernel = RMSMulsAddsRsqrtKernel('mean_kernel')
        k_denominator_kernel.construct(
            [copy.deepcopy(l2_global_mean), copy.deepcopy(mean_tensor),
             copy.deepcopy(eps_tensor)], [copy.deepcopy(l2_global_mean_res)])
        k_denominator_kernel.set_wbarrier([7])
        k_denominator_kernel.set_sbarrier([8])
        # mul rms and mul weight.
        k_mul_rms = MulKernel('mul_rms')
        k_mul_rms.construct([copy.deepcopy(load_tensor_l2), copy.deepcopy(rms_l2)], [copy.deepcopy(mul_rms_res)], {'broadcast': "m_packed"})
        k_mul_rms.set_wbarrier([8])
        k_mul_rms.set_sbarrier([9])

        k_load_weight = KlRDMA('load_weight')
        k_load_weight.construct([copy.deepcopy(weight_tensor_tcm)], [copy.deepcopy(load_weight_l2)], {'rdma_mode': 'broadcast'})
        k_load_weight.set_wbarrier([9])
        k_load_weight.set_sbarrier([10])

        k_split_weight = KlDLT('split_weight')
        k_split_weight.construct([copy.deepcopy(load_weight_l2)], [copy.deepcopy(dlt_weight_l2)], {})
        k_split_weight.set_wbarrier([10])
        k_split_weight.set_sbarrier([11])

        k_move_weight1 = KlTDMA('move_weight1')
        k_move_weight1.construct([copy.deepcopy(weight_core1_l2)], [copy.deepcopy(weight_core1_l2_dst)], {'reuse': 1})
        k_move_weight1.set_core_id([1])
        k_move_weight1.set_wbarrier([11])
        k_move_weight1.set_sbarrier([12])

        k_move_weight2 = KlTDMA('move_weight2')
        k_move_weight2.construct([copy.deepcopy(weight_core2_l2)], [copy.deepcopy(weight_core2_l2_dst)], {'reuse': 1})
        k_move_weight1.set_core_id([2])
        k_move_weight2.set_wbarrier([12])
        k_move_weight2.set_sbarrier([13])

        k_move_weight3 = KlTDMA('move_weight3')
        k_move_weight3.construct([copy.deepcopy(weight_core3_l2)], [copy.deepcopy(weight_core3_l2_dst)], {'reuse': 1})
        k_move_weight1.set_core_id([3])
        k_move_weight3.set_wbarrier([13])
        k_move_weight3.set_sbarrier([14])

        k_mul_weight = MulKernel('mul_weight')
        k_mul_weight.construct([copy.deepcopy(mul_rms_res), copy.deepcopy(weight_core0_l2)], [copy.deepcopy(mul_weight_res)], {'broadcast': "n"})
        k_mul_weight.set_wbarrier([14])
        k_mul_weight.set_sbarrier([1])
        # store
        k_store_res = KlWDMA('store_res')
        k_store_res.construct([store_res], [store_tensor_tcm], {})
        k_store_res.set_wbarrier([1])
        k_store_res.set_sbarrier([2])
        # construct exec stream.
        self.job.scalar_wait(0, self.wbarrier)

        self.job._fn(load_kernel)
        self.job._fn(reduce_sum_kernel)
        self.job._fn(k_write_to_next)
        self.job.scalar_wait(0, [10])
        self.job._fn(k_add)

        i = Var('i', dtype=SHType.int32)
        # TODO (jack) change first add to loop can remove if from for loop.
        with self.job._for(i, 0, i < (self.tensor_in_list[0].tile_map.tile_num - 1) // 3, 1):
            self.job._fn(k_write_to_next_2)
            self.job._fn(k_add_2)
            self.job._fn(k_write_to_next_3)
            self.job._fn(k_add_3)
            with self.job._if(i != 20):
                self.job._fn(k_write_to_next_4)
                self.job._fn(k_add_4)

        # self.job.scalar_wait(True, [11])
        self.job._fn(k_c3_to_c1)
        self.job._fn(k_c2_to_c0)
        self.job._fn(k_add_merge_0)
        self.job._fn(k_c1_to_c0)
        self.job._fn(k_add_merge_1)

        self.job._fn(k_store_global_reducesum)
        self.job._fn(k_load_global_resducesum)
        self.job.scalar_wait(0, [2])
        self.job._fn(k_denominator_kernel)
        self.job._fn(k_mul_rms)
        self.job._fn(k_load_weight)
        self.job._fn(k_split_weight)
        self.job._fn(k_move_weight1)
        self.job._fn(k_move_weight2)
        self.job._fn(k_move_weight3)
        self.job._fn(k_mul_weight)
        self.job._fn(k_store_res)

        sync_kernel = SyncKernel('normal_add')
        sync_kernel.construct([], [], {})
        # sync_kernel.set_inter_wbarrier([11])
        sync_kernel.set_sbarrier(self.sbarrier)
        sync_kernel.set_wbarrier([2])
        self.job._fn(sync_kernel)
        return self.job
