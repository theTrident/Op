"""
RMSNorm Gated Task - L2 Fusion Implementation

Implements output = RMSNorm(x) * SiLU(gate).

Design:
- Inherits RMSNormTask to reuse Phase 1 (Load→PowReduce→Gather→GlobalSum→Broadcast→RMS)
- Phase 2 exploits hardware parallelism:
    RMSMulMul (Vector engine)  wait[14,5] → set[11]
    Load_gate (RDMA)           wait[12]   → set[4]   (parallel with mul_rms!)
    LutKernel (Tensor engine)  wait[4]    → set[9]   (parallel with mul_rms!)
    MulKernel (Vector engine)  wait[11,9] → set[10]  (join)
    Store (WDMA)               wait[10]
- Only implements static path (__core_static__ + __lower_static)
"""

import copy
from copy import deepcopy
from AGOPS.operator_compiler.task.vector.rms_norm import RMSNormTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind
from AGOPS.utility import L2, ParallelDataMap, SHType, AddrGenerator, EngineName, Var, BufferType

from AGOPS.operator_compiler.kernel import (
    RMSMulMul, MulKernel, LutKernel, KlRDMA,
    RMSPowReduceKernel, ReduceSumKernel, RMSMulsAddsRsqrtKernel
)


class RMSNormGatedTask(RMSNormTask):
    """
    RMSNorm Gated Task: output = RMSNorm(x) * SiLU(gate)

    Inputs:
    - tensor_in_list[0]: x         (T, C1, M, 16) - main input
    - tensor_in_list[1]: weight    (T, C1, 64)    - RMSNorm weight
    - tensor_in_list[2]: gate      (T, C1, M, 16) - gate input, same shape as x
    - tensor_in_list[3]: lut_table (T, 1280)      - SiLU LUT, dtype uint8

    Output:
    - tensor_out_list[0]: output   (T, C1, M, 16) - RMSNorm(x) * SiLU(gate)

    L2 Layout:
    - g0 = input_space[0]: x load → MulKernel output → store
    - g2-g3 = add_space[0-1]: gate load → LutKernel input
    - g4 = temp_space[0]: partial sums → rms value
    - g5 = temp_space[1]: weight
    - g6 = temp_space[2]: global sum → RMSMulMul output
    - g7 = temp_space[3]: LutKernel output (SiLU(gate))
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        assert len(tensor_in_list) == 4, "RMSNormGatedTask requires 4 inputs: x, weight, gate, lut_table"
        assert len(tensor_out_list) == 1, "RMSNormGatedTask requires 1 output"

        self.gate_tensor = tensor_in_list[2]
        self.lut_table_tensor = tensor_in_list[3]

        # Initialize parent with [x, weight] only (matching RMSNormFusedAddTask pattern)
        super().__init__(
            name,
            [tensor_in_list[0], tensor_in_list[1]],
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address
        )
        # Include gate in tensor_in_list_ so search_vars() finds its dynamic address
        self.tensor_in_list_.append(deepcopy(tensor_in_list[2]))

    def __core_static__(self, inner_or_outer: bool, lid):
        """Override parent's __core_static__ to add Phase 2 gated computation.

        Phase 1: replicated from RMSNormTask (Load_x → PowReduce → Gather → GlobalSum → Broadcast → RMS)
        Phase 2 (new): Load_gate || RMSMulMul → LutKernel → MulKernel → Store
        """

        def load_input():
            _width = tensor_list[0].ele_bytes
            all_sequence_len = self.tensor_in_list[0].shape[2]
            addr_gen = AddrGenerator(EngineName.rdma, 0, tensor_list[0].addr, 1,
                                     [all_sequence_len // 16], [16 * 16 * _width])
            self.r_addrgen.append(addr_gen)
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, 16, 16)
            _src_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1],
                            [1, all_sequence_len * 16 * _width // 128, 0, 0]]
            _dst_strides = [[16 * 16 * _width // 128, min(_core_axis, 4), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]
            src = tensor_list[0].clone(shape=_shape, addr=0, strides=_src_strides, addr_generator=addr_gen)
            k_load, t_input = sch.load(src, 0, dst_strides=_dst_strides)
            return [k_load], [t_input]

        def load_gate():
            """Load gate tensor to add_space[0] (g2-g3) using rdma_id=1."""
            _width = self.gate_tensor.ele_bytes
            all_sequence_len = self.tensor_in_list[0].shape[2]
            addr_gen = AddrGenerator(EngineName.rdma, 1, self.gate_tensor.addr, 1,
                                     [all_sequence_len // 16], [16 * 16 * _width])
            self.r_addrgen.append(addr_gen)
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, 16, 16)
            _src_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1],
                            [1, all_sequence_len * 16 * _width // 128, 0, 0]]
            _dst_strides = [[16 * 16 * _width // 128, min(_core_axis, 4), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]
            src = self.gate_tensor.clone(shape=_shape, addr=0, strides=_src_strides, addr_generator=addr_gen)
            k_load, t_gate = sch.load(src, self.add_space[0], dst_strides=_dst_strides)
            return [k_load], [t_gate]

        def store(m, l2_addr):
            _width = tensor_list[2].ele_bytes
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, sequence_len, c16)
            addr_gen = AddrGenerator(EngineName.wdma, 0, tensor_list[2].addr, 1,
                                     [self.tensor_in_list[0].shape[2] // 16], [16 * 16 * _width])
            self.w_addrgen.append(addr_gen)
            _src_strides = [[16 * 16 * _width // 128, min(4, _core_axis), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]
            _dst_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1],
                            [1, self.tensor_in_list[0].shape[2] * 16 * _width // 128, 0, 0]]
            dst = tensor_list[2].clone(shape=_shape, addr=0, addr_generator=addr_gen)
            k_store, _ = sch.store(dst, l2_addr, src_strides=_src_strides, dst_strides=_dst_strides)
            return [k_store]

        cur_struct = RMSNormTask.RMSNormStruct()
        cur_struct.load_gate = []
        cur_struct.lut_silu = []
        cur_struct.mul_final = []

        _shape = list(self.tensor_in_list[0].shape)
        _shape[2] = 16

        tensor_list = self.tile_parallel()
        tensor_list[0] = self.tensor_in_list[0].clone(shape=_shape)
        tensor_list[-1] = self.tensor_out_list[0].clone(shape=_shape)
        sch = VecSchedule()

        i = Var('i', dtype=SHType.int32)
        tile_axis, core_axis, sequence_len, c16 = tensor_list[0].shape

        # ===== Phase 1 (replicated from RMSNormTask.__core_static__) =====

        # Load x → g0 (input_space[0])
        k_load_list, t_load_list = load_input()
        in1_width = self.tensor_in_list[0].ele_bytes
        t_load_p2 = t_load_list[0].clone(
            addr=t_load_list[0].addr + core_axis // 4 * 16 * 16 * in1_width,
            shape=(1, 1, 16, 16),
            strides=None,
            core_map=ParallelDataMap(1, 1, [0]))

        _real_core_axis = min(core_axis, 4)
        _core_map = ParallelDataMap(1, _real_core_axis, [j for j in range(_real_core_axis)])
        t_load_list[0] = t_load_list[0].clone(core_map=_core_map)
        t_load_list.append(t_load_p2)
        cur_struct.load.extend(k_load_list)

        # Load weight → temp_space[1] (g5)
        _w_shape = (core_axis, self.tensor_in_list[1].shape[-1])
        _w_dst_stride = [[128 // 128, _real_core_axis, (core_axis + 3) // 4, 1],
                         [1, L2.L2_SIZE // 128, 128 // 128, 0]]
        k_load_weight, t_weight_l2 = sch.load(tensor_list[1], self.temp_space[1], dst_strides=_w_dst_stride)
        t_weight_l2 = t_weight_l2.clone(shape=(core_axis // 4 * 4, self.tensor_in_list[1].shape[-1]), strides=None)
        cur_struct.load_weight.extend([k_load_weight])

        # Pow reduce → temp_space[0] (g4)
        k_pow_reduce_list, t_reduce_res = self._RMSNormTask__pow_reduce(t_load_list, core_axis)
        cur_struct.pow_reduce.extend(k_pow_reduce_list)

        # Gather data
        _t_target_shape = (1, min(4, core_axis), 32, 1)
        noc_src = t_reduce_res[0].clone(
            shape=_t_target_shape,
            addr=self.temp_space[0],
            strides=[[1, min(4, core_axis), 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        _noc_addr = self.temp_space[0] + lid * 32 * min(4, core_axis) * 4
        k_write_one, t_partial_sum = sch.noc_write(noc_src, _noc_addr, NocKind.noc_gather, strides=None)
        cur_struct.gather_data.extend([k_write_one])

        ncore_data = core_axis - 1 if core_axis < 4 else 4 - 1
        ncore_data_safe = max(ncore_data, 1)
        t_mv_partial_sum = t_partial_sum.clone(
            shape=(1, ncore_data_safe, 32),
            addr=self.temp_space[0],
            strides=[[32 * 4 // 128, ncore_data_safe, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        k_mv_partial_sum = sch.core_move(t_mv_partial_sum, self.temp_space[0] + 32 * 4, 1, 0, 0)
        cur_struct.gather_data.append(k_mv_partial_sum)

        # Global sum → temp_space[2] (g6)
        _reduce_core_map = ParallelDataMap(0, 1, [j for j in range(1)])
        t_all_partial_sum = t_partial_sum.clone(
            name='global_partial_sum',
            shape=(1, tile_axis * min(4, core_axis), 32),
            addr=self.temp_space[0],
            strides=None,
            core_map=_reduce_core_map)
        k_global_sum, t_global_sum_dst = sch.reduce(
            ReduceSumKernel,
            t_all_partial_sum,
            self.temp_space[2],
            attrs={"axis": -2, " tile_n": 0, "valid_len": 16})
        cur_struct.global_sum.extend([k_global_sum])

        # Broadcast global sum to each tile
        _broadcast_src = t_global_sum_dst.clone(shape=(1, 32))
        k_broad, t_global_sum_all = sch.noc_write(
            _broadcast_src, self.temp_space[2] + 0x200000, NocKind.noc_broadcast)
        cur_struct.broadcast_global_sum.extend([k_broad])

        t_mv_c = t_global_sum_all.clone(
            shape=(1, 3, 32), addr=self.temp_space[2],
            strides=[[32 * 4 // 128, 3, 1, 1], [1, 0, 0, 0]])
        _dst_stride = [[32 * 4 // 128, 3, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        k_move_global0 = sch.core_move(t_mv_c, self.temp_space[2], 0, 1, 0, dst_strides=_dst_stride)
        cur_struct.broadcore_global_sum.extend([k_move_global0])

        # Calculate rms → temp_space[0] (g4)
        input_shape = self.tensor_in_list[0].shape
        if 'valid_length' in self.attrs:
            mean_tensor = tensor_list[-1].clone('mean', scalar=1 / self.attrs['valid_length'])
        else:
            mean_tensor = tensor_list[-1].clone(
                'mean', scalar=1 / (input_shape[0] * input_shape[1] * input_shape[-1]))
        eps_tensor = tensor_list[-1].clone('epsilon', scalar=self.attrs['eps'])
        t_rms_src = t_global_sum_all.clone(
            shape=(4, 16), addr=self.temp_space[2],
            core_map=ParallelDataMap(0, 4, [j for j in range(4)]))
        k_rms, t_rms = sch.compute(
            RMSMulsAddsRsqrtKernel, [t_rms_src, mean_tensor, eps_tensor],
            self.temp_space[0], SHType.fp32)
        cur_struct.rms.extend([k_rms])

        # ===== Phase 2 (new): fork after rms =====

        # Load gate → add_space[0] (g2-g3), triggered by rms sbarrier [12]
        k_load_gate_list, t_gate_list = load_gate()
        cur_struct.load_gate.extend(k_load_gate_list)

        # RMSMulMul: x * rms * weight → temp_space[2] (g6), triggered by rms sbarrier [5]
        k_muls_list = []
        t_muls_res = None
        _input_width = self.tensor_in_list[0].ele_bytes
        _out_width = self.tensor_out_list[0].ele_bytes

        for j in range(core_axis // 4):
            _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * j
            core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)
            out_addr = (self.temp_space[2] + j * ((sequence_len * 16 * _out_width + 127) // 128 * 128))
            _w_p1 = t_weight_l2.clone(
                shape=(4, self.tensor_in_list[1].shape[-1]),
                addr=self.temp_space[1] + j * 128,
                core_map=ParallelDataMap(0, 4, [jj for jj in range(4)]))
            k_muls, t_muls_res = sch.compute(
                RMSMulMul, [core_data, t_rms, _w_p1], out_addr,
                dst_dtype=self.tensor_out_list[0].dtype)
            k_muls_list.append(k_muls)

        if core_axis < 4:
            core_data = t_load_list[0].clone(shape=(1, core_axis, sequence_len, 16), strides=None)
            out_addr = self.temp_space[2]
            _w_p1 = t_weight_l2.clone(
                shape=(core_axis, self.tensor_in_list[1].shape[-1]),
                addr=self.temp_space[1],
                core_map=ParallelDataMap(0, core_axis, [jj for jj in range(core_axis)]))
            k_muls, t_muls_res = sch.compute(
                RMSMulMul, [core_data, t_rms, _w_p1], out_addr,
                dst_dtype=self.tensor_out_list[0].dtype)
            k_muls_list.append(k_muls)

        if core_axis % 4 != 0 and core_axis > 4:
            _res_addr = t_load_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
            _res_shape = (core_axis % 4, sequence_len, 16)
            _core_map_res = ParallelDataMap(0, core_axis % 4, [jj for jj in range(core_axis % 4)])
            _w_p2 = t_weight_l2.clone(
                shape=(1, self.tensor_in_list[1].shape[-1]),
                addr=self.temp_space[1] + core_axis // 4 * 128,
                strides=None)
            res_core_data = t_load_list[0].clone(
                shape=_res_shape, addr=_res_addr, core_map=_core_map_res, strides=None)
            res_out_addr = (self.temp_space[2] + core_axis // 4 * ((sequence_len * 16 * _input_width + 127) // 128 * 128))
            k_muls_res, t_muls_res = sch.compute(
                RMSMulMul, [res_core_data, t_rms, _w_p2], res_out_addr,
                dst_dtype=self.tensor_out_list[0].dtype)
            k_muls_list.append(k_muls_res)

        cur_struct.mul_rms.extend(k_muls_list)

        # LutKernel: gate (add_space[0]) → SiLU(gate) (temp_space[3] / g7)
        # parse_cfgs() requires 3D shape kh,m,kl — no batch dim, strides=None
        # TensorKernel.process() requires core_map; must match gate RDMA distribution
        # Split into batches like RMSMulMul: 4-core groups + remainder
        _gate_width = self.gate_tensor.ele_bytes
        _lut_slice_size = ((16 * 16 * _gate_width + 127) // 128 * 128)

        _lut_cm = ParallelDataMap(0, 4, [jj for jj in range(4)])
        for j in range(core_axis // 4):
            t_gate_batch = t_gate_list[0].clone(
                shape=(4, 16, 16), strides=None,
                addr=self.add_space[0] + j * _lut_slice_size,
                core_map=_lut_cm)
            t_silu_batch = t_gate_batch.clone(
                addr=self.temp_space[3] + j * _lut_slice_size)
            lut_k = LutKernel("silu_lut")
            lut_k.construct([t_gate_batch], [t_silu_batch], {})
            cur_struct.lut_silu.append(lut_k)

        if core_axis < 4:
            _lut_cm = ParallelDataMap(0, core_axis, [jj for jj in range(core_axis)])
            t_gate_for_lut = t_gate_list[0].clone(
                shape=(core_axis, 16, 16), strides=None,
                addr=self.add_space[0],
                core_map=_lut_cm)
            t_silu_out = t_gate_for_lut.clone(addr=self.temp_space[3])
            lut_k = LutKernel("silu_lut")
            lut_k.construct([t_gate_for_lut], [t_silu_out], {})
            cur_struct.lut_silu.append(lut_k)

        if core_axis % 4 != 0 and core_axis > 4:
            _res_core = core_axis % 4
            _lut_cm_res = ParallelDataMap(0, _res_core, [jj for jj in range(_res_core)])
            _res_lut_off = core_axis // 4 * _lut_slice_size
            t_gate_res = t_gate_list[0].clone(
                shape=(_res_core, 16, 16), strides=None,
                addr=self.add_space[0] + _res_lut_off,
                core_map=_lut_cm_res)
            t_silu_res = t_gate_res.clone(addr=self.temp_space[3] + _res_lut_off)
            lut_k_res = LutKernel("silu_lut")
            lut_k_res.construct([t_gate_res], [t_silu_res], {})
            cur_struct.lut_silu.append(lut_k_res)

        # MulKernel: RMSNorm(x) (temp_space[2]) × SiLU(gate) (temp_space[3]) → input_space[0]
        # Must align batches with RMSMulMul and LutKernel output distribution
        _mul_slice_size = ((sequence_len * 16 * _out_width + 127) // 128 * 128)

        _mul_cm = ParallelDataMap(0, 4, [jj for jj in range(4)])
        for j in range(core_axis // 4):
            t_rmsnorm_batch = t_muls_res.clone(
                shape=(4, sequence_len, 16), strides=None,
                addr=self.temp_space[2] + j * _mul_slice_size,
                core_map=_mul_cm)
            t_silu_batch_mul = t_muls_res.clone(
                shape=(4, sequence_len, 16), strides=None,
                addr=self.temp_space[3] + j * _lut_slice_size,
                core_map=_mul_cm)
            k_mul, _ = sch.compute(
                MulKernel, [t_rmsnorm_batch, t_silu_batch_mul],
                self.input_space[0] + j * _mul_slice_size,
                dst_dtype=self.tensor_out_list[0].dtype)
            cur_struct.mul_final.append(k_mul)

        if core_axis < 4:
            t_rmsnorm_3d = t_muls_res.clone(
                shape=(core_axis, sequence_len, 16), strides=None,
                addr=self.temp_space[2])
            t_silu_3d = t_muls_res.clone(
                shape=(core_axis, sequence_len, 16), strides=None,
                addr=self.temp_space[3])
            k_mul_final, _ = sch.compute(
                MulKernel, [t_rmsnorm_3d, t_silu_3d],
                self.input_space[0], dst_dtype=self.tensor_out_list[0].dtype)
            cur_struct.mul_final.append(k_mul_final)

        if core_axis % 4 != 0 and core_axis > 4:
            _res_core = core_axis % 4
            _res_mul_off = core_axis // 4 * _mul_slice_size
            _res_lut_off = core_axis // 4 * _lut_slice_size
            _mul_cm_res = ParallelDataMap(0, _res_core, [jj for jj in range(_res_core)])
            t_rmsnorm_res = t_muls_res.clone(
                shape=(_res_core, sequence_len, 16), strides=None,
                addr=self.temp_space[2] + _res_mul_off,
                core_map=_mul_cm_res)
            t_silu_res_mul = t_muls_res.clone(
                shape=(_res_core, sequence_len, 16), strides=None,
                addr=self.temp_space[3] + _res_lut_off,
                core_map=_mul_cm_res)
            k_mul_res, _ = sch.compute(
                MulKernel, [t_rmsnorm_res, t_silu_res_mul],
                self.input_space[0] + _res_mul_off,
                dst_dtype=self.tensor_out_list[0].dtype)
            cur_struct.mul_final.append(k_mul_res)

        # Store: from input_space[0]
        k_store_list = store(self.tensor_in_list[0].shape[2], self.input_space[0])
        cur_struct.store.extend(k_store_list)

        return cur_struct

    def alloc_static_barrier(self, inner_or_outer: bool, struct):
        """Configure Phase 2 barrier chain for parallel RMSMulMul || LutKernel execution.

        After parent sets up Phase 1 barriers, override Phase 2:
          rms:       set [5, 12]   fork: [5]→mul_rms, [12]→load_gate
          mul_rms:   wait[14,5]   → set[11]    (Vector engine)
          load_gate: wait[12]     → set[4]     (RDMA, parallel with mul_rms)
          lut_silu:  wait[4]      → set[9]     (Tensor engine, parallel with mul_rms!)
          mul_final: wait[11, 9]  → set[10]    (join both paths)
          store:     wait[10]
        Note: [4] is safe - pip_1 chain consumes [4] only within Phase 1, released before Phase 2.
        """
        super().alloc_static_barrier(inner_or_outer, struct)

        # Fork rms output to both paths
        struct.rms[0].set_sbarrier([5, 12])

        if struct.mul_rms:
            struct.mul_rms[0].set_wbarrier([14, 5])
            struct.mul_rms[-1].set_sbarrier([11])

        if struct.load_gate:
            # Use [12] to avoid conflict with mul_rms chain's (i+6)%12 range
            struct.load_gate[0].set_wbarrier([12])
            struct.load_gate[-1].set_sbarrier([4])

        if struct.lut_silu:
            struct.lut_silu[0].set_wbarrier([4])
            struct.lut_silu[-1].set_sbarrier([9])

        if struct.mul_final:
            struct.mul_final[0].set_wbarrier([11, 9])
            struct.mul_final[-1].set_sbarrier([10])

        if struct.store and struct.mul_final:
            for k in struct.store:
                k.set_wbarrier([10])

    def _RMSNormTask__lower_static(self):
        """Override to: register gate DMA channel, load LUT table, run two-phase pipeline."""

        def rms_lower(struct):
            # Phase 1 (same as RMSNormTask)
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

            # Phase 2 (new): mul_rms and load_gate fire in parallel from rms fork
            for k in struct.mul_rms:
                self.job._fn(k)

            for k in struct.load_gate:
                self.job._fn(k)

            for k in struct.lut_silu:
                self.job._fn(k)

            for k in struct.mul_final:
                self.job._fn(k)

            for k in struct.store:
                self.job._fn(k)

        lid = Var('lid', SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]

        # Register DMA channels: x(rdma_id=0), gate(rdma_id=1), output(wdma_id=0)
        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.r_addrgen[1])
        self.job.set_addr_generator(self.w_addrgen[0])

        # Load SiLU LUT table into dedicated LUT SRAM before the main loop.
        # Target: BufferType.LUT (independent of L2, not consumed by barrier).
        # RDMA serialization ensures this completes before any gate RDMA fires.
        lut_table_1d = self.lut_table_tensor.clone(shape=(self.lut_table_tensor.shape[-1],))
        lut_src = copy.deepcopy(lut_table_1d)
        lut_dst = copy.deepcopy(lut_table_1d.clone(addr=0, loc=BufferType.LUT))
        load_lut = KlRDMA('load_lut')
        load_lut.construct([lut_src], [lut_dst], {"rdma_mode": "broadcast"})
        self.job._fn(load_lut)

        self.job._fn(self.res_struct.sync[-1])
        i = Var('i', dtype=SHType.int32)
        with self.job._for(i, 0, i < sequence_len // 16, 1):
            with self.job._if(lid == 0):
                self.job.set_inter_barrier_semaphore(6, self.tensor_in_list[0].shape[0] - 1)
            rms_lower(self.res_struct)
            with self.job._if(lid == 0):
                self.job.scalar_wait(False, [13])
                self.job.set_inter_barrier_semaphore(6, 1)
