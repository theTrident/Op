"""
L2 Norm Task Implementation
Simplified version based on RMSNorm, without weight parameter
"""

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


class L2NormStruct:
    """L2 Norm kernel structure (simplified RMSNormStruct without weight)"""

    def __init__(self) -> None:
        self.load = []              # Load input
        self.pow_reduce = []        # x² → sum
        self.gather_data = []       # NOC gather
        self.global_sum = []        # Global sum
        self.broadcast_global_sum = []  # Broadcast sum
        self.broadcore_global_sum = []  # Core broadcast
        self.rms = []               # rsqrt calculation
        self.mul_rms = []           # x * rsqrt
        self.store = []             # Store result
        self.sync = []              # Synchronization


class L2NormTask(Normalization):
    """
    L2 Norm Task

    Pipeline (simplified RMSNorm without weight):
    1. load_input → L2
    2. pow_reduce → sum(x²)
    3. gather → global_sum → broadcast
    4. rsqrt(sum + eps)
    5. mul_rms → x * rsqrt
    6. store → output
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

        # L2 Norm doesn't use mean, directly use sum
        self.use_mean = False

        # Memory spaces
        self.temp_space = None
        self.input_space = None

        # Main structure
        self.main_struct = L2NormStruct()
        self.res_struct = L2NormStruct()

        # Handle 5D shape (collapse to 4D)
        if len(self.tensor_in_list[0].shape) == 5:
            T, K_, B, M, K16 = self.tensor_in_list[0].shape
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(T, K_ * B, M, K16))
            self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)

        self.tilling_sz = self.get_tilling_size(tensor_in_list[0].shape)
        self.r_id = 0
        self.w_id = 0
        self.r_addrgen = []
        self.w_addrgen = []

    def alloc_l2(self):
        """Allocate L2 memory spaces"""
        self.temp_space = [L2.L2_GROUP_SIZE * i for i in range(4, 8)]
        self.input_space = [0]

    def get_tilling_size(self, input_shape, width=2):
        if self.attrs.get('mode') != 'global':
            return -1  # Local path: M dimension controlled by for loop
        # Global (NOC) path: calculate tile size based on L2 capacity
        tile_axis, core_axis, sequence_len, c16 = input_shape
        if core_axis % 4 != 0:
            a = (32 * 1024 // ((core_axis // 4 * 4 + 1) * c16 * width)) // 16 * 16
        else:
            a = (32 * 1024 // ((core_axis // 4) * c16 * width)) // 16 * 16
        return a
    def alloc_static_barrier(self, struct: L2NormStruct):
        """
        Barrier chain with proper branch convergence (following RMSNorm pattern)
        Creates sync kernels and configures barriers in one place.

        Branch 1 (lid != 0):
            gather_data[0] (w=2, s=3) → sync[0] (w=3, s=1)  → rms
                                               ↓
        Branch 2 (lid == 0):                   汇合点 barrier=1
            sync[1] (w=2, s=11) → gather[1] (w=11, s=4) → global_sum → broadcast → broadcore (s=1) → rms
        """
        # === Create sync kernels (following RMSNorm alloc_static_barrier pattern) ===
        # sync[0]: convergence point for lid != 0 branch
        sync_one_kernel = SyncKernel('normal_add')
        sync_one_kernel.construct([], [], {})
        struct.sync.append(sync_one_kernel)

        # sync[1]: lid == 0 branch entry point
        sync_for_gather_begine = SyncKernel('sync for gather begine')
        sync_for_gather_begine.construct([], [], {'addr_id': 6})
        sync_for_gather_begine.set_head_addr_id(6)
        struct.sync.append(sync_for_gather_begine)

        # sync[2]: for loop begin synchronization (called BEFORE the loop)
        sync_for_loop_begine = SyncKernel('sync for loop begine')
        sync_for_loop_begine.construct([], [], {})
        sync_for_loop_begine.set_sbarrier([15])
        struct.sync.append(sync_for_loop_begine)

        # === Configure barriers (existing logic) ===
        # Load input
        for k in struct.load:
            k.set_sbarrier([1])
        struct.load[0].set_wbarrier([15])  # Wait for previous iteration store completion

        # Pow reduce: wait for load, signal to branches
        for k in struct.pow_reduce:
            k.set_wbarrier([1])
            k.set_sbarrier([2])

        # === Branch 1 (lid != 0): gather → sync[0] ===
        struct.gather_data[0].set_wbarrier([2])
        struct.gather_data[0].set_sbarrier([3])
        struct.gather_data[0].set_inter_sbarrier([6])
        struct.gather_data[0].set_inter_wbarrier([8])

        # sync[0] as convergence point for lid != 0
        struct.sync[0].set_wbarrier([3])
        struct.sync[0].set_sbarrier([1])  # Convergence barrier
        struct.sync[0].set_inter_wbarrier([7])

        # === Branch 2 (lid == 0): sync[1] → gather[1] → global_sum → broadcast ===
        struct.sync[1].set_wbarrier([2])
        struct.sync[1].set_sbarrier([11])
        struct.sync[1].set_inter_sbarrier([8])

        struct.gather_data[1].set_wbarrier([11])
        struct.gather_data[1].set_sbarrier([4])  # Different from branch 1

        # Global sum: wait for gather[1]
        for k in struct.global_sum:
            k.set_wbarrier([4])
            k.set_sbarrier([5, 13])  # Add barrier 13 for loop end synchronization
            k.set_inter_wbarrier([6])

        # Broadcast: wait for global_sum
        for k in struct.broadcast_global_sum:
            k.set_wbarrier([5])
            k.set_sbarrier([6])
            k.set_inter_sbarrier([7])

        # Broadcore: wait for broadcast
        for k in struct.broadcore_global_sum:
            k.set_wbarrier([6])
            k.set_sbarrier([1])  # Convergence barrier (same as sync[0])

        # === Convergence point: all tiles wait for barrier 1 ===

        # RMS (rsqrt): wait for convergence
        for k in struct.rms:
            k.set_wbarrier([1])
            k.set_sbarrier([7])

        # Mul RMS: wait for rms
        for k in struct.mul_rms:
            k.set_wbarrier([7])
            k.set_sbarrier([8])

        # Store: wait for mul_rms, signal for next iteration
        for k in struct.store:
            k.set_wbarrier([8])
            k.set_sbarrier([15])

    def schedule_global(self, lid):
        """Generate schedule info for the global (NOC cross-tile) path."""
        self.alloc_l2()
        if self.ck_parallel_mode() == 3:
            self.res_struct = self.__core_static__(False, lid)
            self.alloc_static_barrier(self.res_struct)

    def __pow_reduce(self, inputs, core_axis):
        """Power reduce: compute sum(x²) — full version with remainder c1 handling.

        Three branches (ported from RMSNormTask.__pow_reduce):
          Branch 1: c1 % 4 == 0 and c1 >= 4 — intra-core ReduceSumKernel
          Branch 2: c1 % 4 != 0 and c1 > 4  — remainder PowReduce + left/right ReduceSum
          Branch 3: c1 < 4                   — direct return
        """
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
            # Branch 1: c1 divisible by 4 — intra-core ReduceSumKernel
            src = t_reduce_p1.clone(shape=(1, _shape[1], _shape[2]))
            k_pow_reduce_2, t_reduce_p2 = sch.reduce(
                ReduceSumKernel, src, self.temp_space[0], SHType.fp32, attrs={"axis": -2})
            k_pow_reduce_list.append(k_pow_reduce_2)
            t_pow_reduce_list.append(t_reduce_p2.clone(strides=None))
        elif core_axis % 4 != 0 and core_axis > 4:
            # Branch 2: c1 not divisible by 4, c1 > 4 — remainder handling
            _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            src = inputs[1].clone(shape=(core_axis % 4, *inputs[1].shape[1:]),
                                  core_map=_core_map, strides=None)
            _addr = self.temp_space[-1] + _shape[1] // 4 * _shape[2] * 4
            k_pow_reduce_res, t_reduce_p1_res = sch.reduce(
                RMSPowReduceKernel, src, _addr, SHType.fp32)
            k_pow_reduce_list.append(k_pow_reduce_res)

            # Left cores (0..rem-1): c1//4 + 1 groups; Right cores (rem..3): c1//4 groups
            l_core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            r_core_map = ParallelDataMap(0, 4 - core_axis % 4,
                                         [i for i in range(core_axis % 4, 4)])
            l_src = t_reduce_p1.clone(
                shape=(core_axis % 4, core_axis // 4 + 1, inputs[0].shape[2]),
                core_map=l_core_map)
            r_src = t_reduce_p1.clone(
                shape=(4 - core_axis % 4, core_axis // 4, inputs[1].shape[2]),
                core_map=r_core_map)
            k_l2, t_l2 = sch.reduce(ReduceSumKernel, l_src, self.temp_space[0],
                                     SHType.fp32, attrs={"axis": -2, "tile_n": 1})
            k_r2, t_r2 = sch.reduce(ReduceSumKernel, r_src, self.temp_space[0],
                                     SHType.fp32, attrs={"axis": -2, "tile_n": 1})
            k_pow_reduce_list.extend([k_l2, k_r2])
            t_pow_reduce_list.extend([t_l2.clone(strides=None), t_r2.clone(strides=None)])
        else:
            # Branch 3: c1 < 4 — direct return
            t_pow_reduce_list.append(t_reduce_p1)

        return k_pow_reduce_list, t_pow_reduce_list

    def __core_static__(self, inner_or_outer: bool, lid):
        """Core implementation for static mode (simplified from RMSNorm)"""

        def load_input():
            """Load input tensor from L2"""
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
            """Store output tensor to L2"""
            _width = tensor_list[1].ele_bytes  # Note: output is tensor_list[1] for L2Norm (no weight)
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, sequence_len, c16)
            addr_gen = AddrGenerator(EngineName.wdma, 0, tensor_list[1].addr, 1, [self.tensor_in_list[0].shape[2] // 16], [16 * 16 * _width])

            self.w_addrgen.append(addr_gen)

            _src_strides = [[16 * 16 * _width // 128, min(4, _core_axis), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]

            _dst_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1], [1, self.tensor_in_list[0].shape[2] * 16 * _width // 128, 0, 0]]

            dst = tensor_list[1].clone(shape=_shape, addr=0, addr_generator=addr_gen)

            k_store, _ = sch.store(dst, l2_addr, src_strides=_src_strides, dst_strides=_dst_strides)
            return [k_store]

        cur_struct = L2NormStruct()
        _shape = list(self.tensor_in_list[0].shape)
        _shape[2] = 16

        tensor_list = self.tile_parallel()
        tensor_list[0] = self.tensor_in_list[0].clone(shape=_shape)
        tensor_list.append(self.tensor_out_list[0].clone(shape=_shape))  # Add output tensor
        sch = VecSchedule()

        i = Var('i', dtype=SHType.int32)
        tile_axis, core_axis, sequence_len, c16 = tensor_list[0].shape

        # Load input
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

        # NO load_weight for L2 Norm

        # Pow reduce: pass full t_load_list (including t_load_p2 for remainder c1 handling)
        k_pow_reduce_list, t_reduce_res = self.__pow_reduce(t_load_list, core_axis)
        cur_struct.pow_reduce.extend(k_pow_reduce_list)

        # Gather data
        _t_target_shape = (1, min(4, core_axis), 32, 1)
        noc_src = t_reduce_res[0].clone(shape=_t_target_shape,
                                        addr=self.temp_space[0],
                                        strides=[[1, min(4, core_axis), 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        _noc_addr = self.temp_space[0] + lid * 32 * min(4, core_axis) * 4

        k_write_one, t_partial_sum = sch.noc_write(noc_src, _noc_addr, NocKind.noc_gather, strides=None)
        cur_struct.gather_data.extend([k_write_one])
        ncore_data = core_axis - 1 if core_axis < 4 else 4 - 1

        # Move tile0 partial sum to c0 (exec on tile0)
        t_mv_partial_sum = t_partial_sum.clone(shape=(1, ncore_data, 32),
                                               addr=self.temp_space[0],
                                               strides=[[32 * 4 // 128, ncore_data, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        k_mv_partial_sum = sch.core_move(t_mv_partial_sum, self.temp_space[0] + 32 * 4, 1, 0, 0)
        cur_struct.gather_data.append(k_mv_partial_sum)

        _real_tile_axis = self.tensor_in_list[0].shape[0]

        # Global sum all tile all core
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

        # Broadcast global sum to each tile
        _broadcast_src = t_global_sum_dst.clone(shape=(1, 32))
        k_broad, t_global_sum_all = sch.noc_write(_broadcast_src, self.temp_space[2] + 0x200000, NocKind.noc_broadcast)
        cur_struct.broadcast_global_sum.extend([k_broad])

        # Broadcast global sum to each core
        t_mv_c = t_global_sum_all.clone(shape=(1, 3, 32), addr=self.temp_space[2], strides=[[32 * 4 // 128, 3, 1, 1], [1, 0, 0, 0]])

        _dst_stride = [[32 * 4 // 128, 3, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        k_move_global0 = sch.core_move(t_mv_c, self.temp_space[2], 0, 1, 0, dst_strides=_dst_stride)
        cur_struct.broadcore_global_sum.extend([k_move_global0])

        # Calculate L2 norm factor (rsqrt without dividing by n)
        # For L2 Norm: use sum directly (no mean), so scalar = 1 (no division)
        scalar_tensor = tensor_list[-1].clone('scalar', scalar=1.0)  # L2 uses sum, not mean
        eps_tensor = tensor_list[-1].clone('epsilon', scalar=self.attrs.get('eps', 1e-5))
        t_rms_src = t_global_sum_all.clone(shape=(4, 16), addr=self.temp_space[2], core_map=ParallelDataMap(0, 4, [i for i in range(4)]))

        # Use RMSMulsAddsRsqrtKernel: rsqrt(sum * 1 + eps) = rsqrt(sum + eps)
        k_rms, t_rms = sch.compute(RMSMulsAddsRsqrtKernel, [t_rms_src, scalar_tensor, eps_tensor], self.temp_space[0], SHType.fp32)
        cur_struct.rms.extend([k_rms])

        # Mul rms (x * rsqrt) - NO mul_weight for L2 Norm
        k_mul_rms_list = []
        _input_width = self.tensor_in_list[0].ele_bytes
        _out_width = self.tensor_out_list[0].ele_bytes

        for i in range(core_axis // 4):
            _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * i
            core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)
            res_addr = (self.temp_space[2] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128))

            broadcast_attrs = {'broadcast': 'm_packed'}
            k_mul_rms, t_mul_rms = sch.compute(MulKernel, [core_data, t_rms],
                                               res_addr,
                                               dst_dtype=self.tensor_out_list[0].dtype,
                                               attrs=broadcast_attrs)

            k_mul_rms_list.append(k_mul_rms)

        # Handle remaining cores when core_axis is not divisible by 4 (following RMSNorm pattern)
        if core_axis % 4 != 0:
            _res_addr = t_load_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
            _res_shape = (1, core_axis % 4, sequence_len, 16)
            _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
            res_core_data = t_load_list[0].clone(shape=_res_shape, addr=_res_addr, core_map=_core_map, strides=None)
            res_out_addr = (self.temp_space[2] + (core_axis // 4) * ((sequence_len * 16 * _out_width + 127) // 128 * 128))

            broadcast_attrs = {'broadcast': 'm_packed'}
            k_mul_rms_res, _ = sch.compute(MulKernel, [res_core_data, t_rms],
                                           res_out_addr,
                                           dst_dtype=self.tensor_out_list[0].dtype,
                                           attrs=broadcast_attrs)
            k_mul_rms_list.append(k_mul_rms_res)

        cur_struct.mul_rms.extend(k_mul_rms_list)

        # Store output
        k_store_list = store(self.tensor_in_list[0].shape[2], self.temp_space[2])
        cur_struct.store.extend(k_store_list)

        # Barrier allocation moved to schedule() - alloc_static_barrier will create and configure syncs
        return cur_struct

    def __core_split_m__(self):
        """Build core_move based kernel list for local (non-NOC) single-tile path.

        Returns a flat kernel list:
          [Load, PowReduce, *Gather, [GlobalSum, *Broadcast], Rsqrt, *Mul, Store]

        c1=1 fast path: skips Gather / GlobalSum / Broadcast entirely.
        Pipeline per 16-row M-tile:
          Load → PowReduce → [Gather × (real_core-1)] → GlobalSum
               → [Broadcast × (real_core-1)] → Rsqrt → Mul(s) → Store
        """
        sch = VecSchedule()
        tile_axis, core_axis, all_sequence_len, c16 = self.tensor_in_list[0].shape
        _width = self.tensor_in_list[0].ele_bytes
        _out_width = self.tensor_out_list[0].ele_bytes
        real_core = min(4, core_axis)
        _core_map = ParallelDataMap(1, real_core, [i for i in range(real_core)])

        # --- Load input: 16-row tile, AddrGenerator steps M dimension ---
        r_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1,
                                   [all_sequence_len // 16], [16 * 16 * _width])
        self.r_addrgen.append(r_addr_gen)

        _src_strides = [[16 * 16 * _width // 128, core_axis, 1, 1],
                        [1, all_sequence_len * 16 * _width // 128, 0, 0]]
        _dst_strides = [[16 * 16 * _width // 128, min(core_axis, 4), (core_axis + 3) // 4, 1],
                        [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]

        t_load_src = self.tensor_in_list[0].clone(
            shape=(1, core_axis, 16, c16), addr=0, strides=_src_strides, addr_generator=r_addr_gen)
        k_load, t_input = sch.load(t_load_src, self.input_space[0], dst_strides=_dst_strides)
        t_input = t_input.clone(core_map=_core_map)

        # Handle remainder slice (NOC version pattern for c1 % 4 != 0)
        in1_width = self.tensor_in_list[0].ele_bytes
        t_load_p2 = t_input.clone(addr=t_input.addr + core_axis // 4 * 16 * 16 * in1_width,
                                   shape=(1, 1, 16, c16), strides=None,
                                   core_map=ParallelDataMap(1, 1, [0]))

        # --- PowReduce: sum(x²) per core → temp_space[0], 32 fp32 per core ---
        k_pow_reduce_list, t_reduce_list = self.__pow_reduce([t_input, t_load_p2], core_axis)
        t_pow_result = t_reduce_list[0]  # at temp_space[0]

        # --- Gather (core_move): cores 1..real_core-1 → core 0 ---
        # Each core's partial sum is 32 fp32 = 128 bytes at temp_space[0].
        # Move core i's result to core 0's L2 at temp_space[0] + i * 128.
        gather_kernels = []
        global_sum_kernels = []
        broadcast_kernels = []

        if real_core > 1:
            _t_per_core = t_pow_result.clone(shape=(1, 32))
            for i in range(1, real_core):
                k_gather = sch.core_move(_t_per_core, self.temp_space[0] + i * 128, i, 0, 0)
                gather_kernels.append(k_gather)

            # --- GlobalSum (core 0 only): reduce real_core partial sums → temp_space[1] ---
            t_all_partial = t_pow_result.clone(
                shape=(real_core, 32),
                addr=self.temp_space[0],
                strides=None,
                core_map=ParallelDataMap(0, 1, [0])
            )
            k_global_sum, t_global_sum = sch.reduce(
                ReduceSumKernel, t_all_partial, self.temp_space[1],
                attrs={'axis': -2, 'valid_len': 16}
            )
            global_sum_kernels.append(k_global_sum)

            # --- Broadcast (core_move): core 0 → cores 1..real_core-1 ---
            for i in range(1, real_core):
                k_bcast = sch.core_move(t_global_sum, t_global_sum.addr, 0, i, 0)
                broadcast_kernels.append(k_bcast)

            # Rsqrt reads from temp_space[1] (global sum), writes to temp_space[0] (safe reuse)
            rms_input_addr = self.temp_space[1]
            rms_output_addr = self.temp_space[0]
            rms_n_cores = real_core
            rms_src_base = t_global_sum
        else:
            # c1=1 fast path: PowReduce result is the global sum.
            # Read from temp_space[0], write to temp_space[1] to avoid in-place overwrite.
            rms_input_addr = self.temp_space[0]
            rms_output_addr = self.temp_space[1]
            rms_n_cores = 1
            rms_src_base = t_pow_result

        # --- Rsqrt: rsqrt(sum * 1.0 + eps) ---
        scalar_tensor = self.tensor_out_list[0].clone('scalar', scalar=1.0)
        eps_tensor = self.tensor_out_list[0].clone('epsilon', scalar=self.attrs.get('eps', 1e-5))
        t_rms_src = rms_src_base.clone(
            shape=(rms_n_cores, 16), addr=rms_input_addr,
            core_map=ParallelDataMap(0, rms_n_cores, [i for i in range(rms_n_cores)])
        )
        k_rms, t_rms = sch.compute(RMSMulsAddsRsqrtKernel,
                                    [t_rms_src, scalar_tensor, eps_tensor],
                                    rms_output_addr, SHType.fp32)

        # --- Mul: x * rsqrt(sum + eps) → temp_space[2] ---
        mul_kernels = []
        sequence_len = 16
        for i in range(core_axis // 4):
            _addr = t_input.addr + sequence_len * 16 * _width * i
            core_data = t_input.clone(shape=(1, 4, sequence_len, c16), strides=None, addr=_addr)
            res_addr = self.temp_space[2] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128)
            k_mul, _ = sch.compute(MulKernel, [core_data, t_rms], res_addr,
                                   dst_dtype=self.tensor_out_list[0].dtype,
                                   attrs={'broadcast': 'm_packed'})
            mul_kernels.append(k_mul)

        if core_axis % 4 != 0:
            _rem = core_axis % 4
            _addr = t_input.addr + sequence_len * 16 * _width * (core_axis // 4)
            res_data = t_input.clone(shape=(1, _rem, sequence_len, c16), addr=_addr,
                                     core_map=ParallelDataMap(0, _rem, [i for i in range(_rem)]),
                                     strides=None)
            res_addr = self.temp_space[2] + (core_axis // 4) * ((sequence_len * 16 * _out_width + 127) // 128 * 128)
            k_mul_res, _ = sch.compute(MulKernel, [res_data, t_rms], res_addr,
                                       dst_dtype=self.tensor_out_list[0].dtype,
                                       attrs={'broadcast': 'm_packed'})
            mul_kernels.append(k_mul_res)

        # --- Store output: AddrGenerator steps M dimension ---
        w_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1,
                                   [all_sequence_len // 16], [16 * 16 * _out_width])
        self.w_addrgen.append(w_addr_gen)

        _src_strides = [[16 * 16 * _out_width // 128, min(4, core_axis), (core_axis + 3) // 4, 1],
                        [1, L2.L2_SIZE // 128, 16 * 16 * _out_width // 128, 0, 0]]
        _dst_strides = [[16 * 16 * _out_width // 128, core_axis, 1, 1],
                        [1, all_sequence_len * 16 * _out_width // 128, 0, 0]]

        t_store_dst = self.tensor_out_list[0].clone(
            shape=(1, core_axis, 16, c16), addr=0, addr_generator=w_addr_gen)
        k_store, _ = sch.store(t_store_dst, self.temp_space[2],
                                src_strides=_src_strides, dst_strides=_dst_strides)

        # Build flat kernel list
        kernel_list = [k_load] + k_pow_reduce_list
        kernel_list.extend(gather_kernels)
        kernel_list.extend(global_sum_kernels)
        kernel_list.extend(broadcast_kernels)
        kernel_list.append(k_rms)
        kernel_list.extend(mul_kernels)
        kernel_list.append(k_store)
        return kernel_list

    def __lower_local(self):
        """Lower local (core_move + M-tiling loop) path.

        Design: "core_move + M-tiling loop" mode (R1).
        Barrier chain: linear chain with [15] as loop barrier, mod 14 for inner barriers.
        [15] is the cycle barrier; inner barriers 0-13 are safe for any kernel count (R4).
        """
        kernels = self.main_struct  # flat kernel list from __core_split_m__

        # Set linear barrier chain: [15] → k[0] → [0] → k[1] → [1] → ... → k[-1] → [15]
        for i, k in enumerate(kernels):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])
        kernels[0].set_wbarrier([15])   # First kernel waits for loop barrier (or scalar_set init)
        kernels[-1].set_sbarrier([15])  # Last kernel (Store) re-arms loop barrier

        # Register AddrGenerators for M stepping
        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.w_addrgen[0])

        i = Var('i', dtype=SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]

        # Initialize loop barrier, then iterate over M in 16-row tiles
        self.job.scalar_set([15])
        with self.job._for(i, 0, i < sequence_len // 16, 1):
            for k in kernels:
                self.job._fn(k)

        # Wait for last iteration's Store to complete, then signal task completion
        self.job.scalar_wait(False, [15])
        self.job.scalar_set(self.sbarrier)

    def __lower_global(self):
        """Lower global (NOC cross-tile) path execution."""

        def l2_lower(struct):
            """Execute L2 Norm pipeline"""
            # Load input
            for k in struct.load:
                self.job._fn(k)

            # NO load_weight for L2 Norm

            # Pow reduce
            for k in struct.pow_reduce:
                self.job._fn(k)

            # Gather and global sum
            with self.job._if(lid != 0):
                self.job._fn(struct.gather_data[0])
                self.job._fn(struct.sync[0])
            with self.job._else():
                self.job._fn(struct.sync[1])
                self.job._fn(struct.gather_data[1])
                self.job._fn(struct.global_sum[0])
                self.job._fn(struct.broadcast_global_sum[0])
                self.job._fn(struct.broadcore_global_sum[0])

            # RMS (rsqrt)
            self.job._fn(struct.rms[0])

            # Mul rms (x * rsqrt)
            for k in struct.mul_rms:
                self.job._fn(k)

            # NO mul_weight for L2 Norm

            # Store output
            for k in struct.store:
                self.job._fn(k)

        # Loading dynamic info
        lid = Var('lid', SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]

        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.w_addrgen[0])

        self.job._fn(self.res_struct.sync[-1])
        i = Var('i', dtype=SHType.int32)
        with self.job._for(i, 0, i < sequence_len // 16, 1):
            with self.job._if(lid == 0):
                self.job.set_inter_barrier_semaphore(6, self.tensor_in_list[0].shape[0] - 1)
            l2_lower(self.res_struct)
            # Restore inter barrier semaphore
            with self.job._if(lid == 0):
                self.job.scalar_wait(False, [13])
                self.job.set_inter_barrier_semaphore(6, 1)

    def ck_parallel_mode(self):
        """Check parallel mode"""
        if 'mode' in self.attrs and self.attrs['mode'] == 'one_tile':
            return 1
        elif 'mode' in self.attrs and self.attrs['mode'] == 'tile_m':
            return 2
        else:
            return 3  # Static mode (default)

    def tile_split(self):
        """Split tiles if needed"""
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                assert t.shape[t.tile_map.axis] == t.tile_map.tile_num, '[Task][L2Norm]-nonsupport tile num != axis.'
                new_shape = t.shape
                new_shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num
                t.reshape(tuple(new_shape))

    def lower(self):
        """Main compilation entry.

        Routing:
          mode == 'global' → NOC cross-tile path (schedule_global + __lower_global)
          default          → local core_move path (__core_split_m__ + __lower_local)
        """
        lid = Var('lid', SHType.int32)
        self.job.loading_variable(self.search_vars(), self.vars_address)

        if self.attrs.get('mode') == 'global':
            # NOC path: cross-tile normalization (original logic)
            self.schedule_global(lid)
            self.job.scalar_wait(0, self.wbarrier)
            self.__lower_global()
        else:
            # Default local path: core_move, single tile, M-tiling loop
            self.alloc_l2()
            self.main_struct = self.__core_split_m__()
            self.job.scalar_wait(0, self.wbarrier)
            self.__lower_local()

        return self.job
