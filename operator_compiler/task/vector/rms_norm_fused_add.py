"""
RMSNorm Fused Add Task - L2 Fusion Implementation

Implements output = RMSNorm(x) + residual using two-step L2 fusion.

Design approach:
- Inherits RMSNormTask to reuse most logic
- Two-step computation: RMSMulMul → AddKernel (intermediate results in L2 temp_space)
- Avoids DMA channel limitation (Vector unit supports max 3 Load DMA channels)
"""

from typing import List
from copy import deepcopy
from AGOPS.operator_compiler.task.vector.rms_norm import RMSNormTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind, CoreTileOrder
from AGOPS.utility import L2, ParallelDataMap, SHTensor, SHType, AddrGenerator, EngineName, Var

from AGOPS.operator_compiler.kernel import (
    RMSMulMul, AddKernel,
    RMSPowReduceKernel, ReduceSumKernel, RMSMulsAddsRsqrtKernel
)


class RMSNormFusedAddTask(RMSNormTask):
    """
    RMSNorm Fused Add Task - L2 Fusion Implementation

    Inputs:
    - tensor_in_list[0]: x (M, N) - main input
    - tensor_in_list[1]: weight (1, N) - RMSNorm weight
    - tensor_in_list[2]: residual (M, N) - residual input

    Output:
    - tensor_out_list[0]: output (M, N) - RMSNorm(x) + residual

    Implementation:
    - Inherits RMSNormTask, reusing load, pow_reduce, rms computation logic
    - Two-step pipeline: RMSMulMul (x*rms*weight) → AddKernel (+residual)
    - Intermediate results stored in L2 temp_space[3]
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        assert len(tensor_in_list) == 3, "RMSNormFusedAddTask requires 3 inputs: x, weight, residual"
        assert len(tensor_out_list) == 1, "RMSNormFusedAddTask requires 1 output"

        self.residual_tensor = tensor_in_list[2]

        # Initialize parent with [x, weight] only
        super().__init__(
            name,
            [tensor_in_list[0], tensor_in_list[1]],
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address
        )
        # Fix: Ensure residual is included in tensor_in_list_ for search_vars()
        # This allows graph compiler to find dynamic address variables via loading_variable()
        self.tensor_in_list_.append(deepcopy(tensor_in_list[2]))

    def __core_static__(self, inner_or_outer: bool, lid):
        """Override parent's __core_static__ to implement two-step L2 fusion

        Pipeline:
        1. Load residual to L2 (temp_space[2]) after global_sum
        2. RMSMulMul: x * rms * weight → temp_space[3]
        3. AddKernel: normalized + residual → add_space[0]
        4. Store final result
        """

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

        def load_residual():
            """Load residual tensor to L2 - NEW for RMSNormFusedAdd

            Loads residual to L2 Group 6-7 (temp_space[2-3]), reusing space after global_sum completes.
            Loading pattern is identical to x (load_input).
            """
            _width = self.residual_tensor.ele_bytes
            all_sequence_len = self.tensor_in_list[0].shape[2]

            # Create AddrGenerator for residual using rdma_id=1
            addr_gen = AddrGenerator(EngineName.rdma, 1, self.residual_tensor.addr, 1, [all_sequence_len // 16], [16 * 16 * _width])

            self.r_addrgen.append(addr_gen)
            _core_axis = self.tensor_in_list[0].shape[1]
            _shape = (1, _core_axis, 16, 16)
            _src_strides = [[16 * 16 * _width // 128, _core_axis, 1, 1], [1, all_sequence_len * 16 * _width // 128, 0, 0]]

            _dst_strides = [[16 * 16 * _width // 128, min(_core_axis, 4), (_core_axis + 3) // 4, 1],
                            [1, L2.L2_SIZE // 128, 16 * 16 * _width // 128, 0, 0]]

            # Load to add_space[0] (L2 Group 2-3), reusing global_sum space
            # CRITICAL FIX: Use residual tensor to ensure unique kernel name and independent SET_MODIFY_DATA
            src = self.residual_tensor.clone(shape=_shape, addr=0, strides=_src_strides, addr_generator=addr_gen)

            k_load, t_residual = sch.load(src, self.add_space[0], dst_strides=_dst_strides)

            return [k_load], [t_residual]

        def store(m, l2_addr):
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
        cur_struct.add = []  # Add new field for AddKernel in two-step approach
        _shape = list(self.tensor_in_list[0].shape)
        _shape[2] = 16

        tensor_list = self.tile_parallel()
        tensor_list[0] = self.tensor_in_list[0].clone(shape=_shape)
        tensor_list[-1] = self.tensor_out_list[0].clone(shape=_shape)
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

        # Load weight
        _shape = (core_axis, self.tensor_in_list[1].shape[-1])
        _w_dst_stride = [[128 // 128, _real_core_axis, (core_axis + 3) // 4, 1], [1, L2.L2_SIZE // 128, 128 // 128, 0]]
        k_load_weight, t_weight_l2 = sch.load(tensor_list[1], self.temp_space[1], dst_strides=_w_dst_stride)
        t_weight_l2 = t_weight_l2.clone(shape=(core_axis // 4 * 4, self.tensor_in_list[1].shape[-1]), strides=None)
        cur_struct.load_weight.extend([k_load_weight])

        # Pow reduce
        k_pow_reduce_list, t_reduce_res = self._RMSNormTask__pow_reduce(t_load_list, core_axis)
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

        t_mv_partial_sum = t_partial_sum.clone(shape=(1, ncore_data, 32),
                                               addr=self.temp_space[0],
                                               strides=[[32 * 4 // 128, ncore_data, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        k_mv_partial_sum = sch.core_move(t_mv_partial_sum, self.temp_space[0] + 32 * 4, 1, 0, 0)
        cur_struct.gather_data.append(k_mv_partial_sum)

        _real_tile_axis = self.tensor_in_list[0].shape[0]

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

        # Broadcast global sum
        _broadcast_src = t_global_sum_dst.clone(shape=(1, 32))
        k_broad, t_global_sum_all = sch.noc_write(_broadcast_src, self.temp_space[2] + 0x200000, NocKind.noc_broadcast)
        cur_struct.broadcast_global_sum.extend([k_broad])

        t_mv_c = t_global_sum_all.clone(shape=(1, 3, 32), addr=self.temp_space[2], strides=[[32 * 4 // 128, 3, 1, 1], [1, 0, 0, 0]])

        _dst_stride = [[32 * 4 // 128, 3, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        k_move_global0 = sch.core_move(t_mv_c, self.temp_space[2], 0, 1, 0, dst_strides=_dst_stride)
        cur_struct.broadcore_global_sum.extend([k_move_global0])

        # Calculate rms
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

        # ===== NEW: Load residual after rms calculation (temp_space[2] now available) =====
        k_load_residual_list, t_residual_list = load_residual()
        t_residual_p2 = t_residual_list[0].clone(addr=t_residual_list[0].addr + core_axis // 4 * 16 * 16 * in1_width,
                                                  shape=(1, 1, 16, 16),
                                                  strides=None,
                                                  core_map=ParallelDataMap(1, 1, [0]))
        t_residual_list[0] = t_residual_list[0].clone(core_map=_core_map)
        t_residual_list.append(t_residual_p2)
        # Store residual load kernels in struct (to ensure codegen generates SET_MODIFY_DATA)
        cur_struct.load_residual.extend(k_load_residual_list)

        if is_lora:
            # LoRA branch - not used in our test case, keep parent's implementation
            raise NotImplementedError("RMSNormFusedAdd does not support LoRA mode yet")
        else:
            # Two-step approach: RMSMulMul + AddKernel
            k_muls_list = []
            k_add_list = []
            _input_width = self.tensor_in_list[0].ele_bytes
            _out_width = self.tensor_out_list[0].ele_bytes

            # Main loop: core_axis // 4
            for i in range(core_axis // 4):
                _addr = t_load_list[0].addr + sequence_len * 16 * _input_width * i
                core_data = t_load_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_addr)

                # Step 1: RMSMulMul output to temp_space[2]
                normalized_addr = (self.temp_space[2] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128))
                _w_p1 = t_weight_l2.clone(shape=(4, self.tensor_in_list[1].shape[-1]),
                                          addr=self.temp_space[1] + i * 128,
                                          core_map=ParallelDataMap(0, 4, [i for i in range(4)]))

                k_muls, t_normalized = sch.compute(RMSMulMul, [core_data, t_rms, _w_p1], normalized_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_muls_list.append(k_muls)

                # Step 2: AddKernel (normalized + residual -> input_space[0])
                _res_addr = t_residual_list[0].addr + sequence_len * 16 * _input_width * i
                residual_data = t_residual_list[0].clone(shape=(1, 4, sequence_len, 16), strides=None, addr=_res_addr)
                final_out_addr = (self.input_space[0] + i * ((sequence_len * 16 * _out_width + 127) // 128 * 128))

                k_add, t_add_res = sch.compute(AddKernel, [t_normalized, residual_data], final_out_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_add_list.append(k_add)

            # Branch: core_axis < 4
            if core_axis < 4:
                core_data = t_load_list[0].clone(shape=(1, core_axis, sequence_len, 16), strides=None)
                normalized_addr = self.temp_space[2]
                _w_p1 = t_weight_l2.clone(shape=(core_axis, self.tensor_in_list[1].shape[-1]),
                                          addr=self.temp_space[1],
                                          core_map=ParallelDataMap(0, core_axis, [i for i in range(core_axis)]))

                k_muls, t_normalized = sch.compute(RMSMulMul, [core_data, t_rms, _w_p1], normalized_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_muls_list.append(k_muls)

                residual_data = t_residual_list[0].clone(shape=(1, core_axis, sequence_len, 16), strides=None)
                final_out_addr = self.input_space[0]

                k_add, t_add_res = sch.compute(AddKernel, [t_normalized, residual_data], final_out_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_add_list.append(k_add)

            # Branch: core_axis % 4 != 0 and core_axis > 4
            if core_axis % 4 != 0 and core_axis > 4:
                _res_addr = t_load_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
                _res_shape = (core_axis % 4, sequence_len, 16)
                _core_map = ParallelDataMap(0, core_axis % 4, [i for i in range(core_axis % 4)])
                _w_p2 = t_weight_l2.clone(shape=(1, self.tensor_in_list[1].shape[-1]), addr=self.temp_space[1] + core_axis // 4 * 128, strides=None)
                res_core_data = t_load_list[0].clone(shape=_res_shape, addr=_res_addr, core_map=_core_map, strides=None)
                normalized_addr = (self.temp_space[2] + core_axis // 4 * ((sequence_len * 16 * _input_width + 127) // 128 * 128))

                k_muls_res, t_normalized = sch.compute(RMSMulMul, [res_core_data, t_rms, _w_p2], normalized_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_muls_list.append(k_muls_res)

                _residual_res_addr = t_residual_list[0].addr + sequence_len * 16 * _input_width * (core_axis // 4)
                res_residual_data = t_residual_list[0].clone(shape=_res_shape, addr=_residual_res_addr, core_map=_core_map, strides=None)
                final_out_addr = (self.input_space[0] + core_axis // 4 * ((sequence_len * 16 * _input_width + 127) // 128 * 128))

                k_add_res, t_add_res = sch.compute(AddKernel, [t_normalized, res_residual_data], final_out_addr, dst_dtype=self.tensor_out_list[0].dtype)
                k_add_list.append(k_add_res)

            cur_struct.mul_rms.extend(k_muls_list)
            cur_struct.add.extend(k_add_list)
            k_store_list = store(self.tensor_in_list[0].shape[2], self.input_space[0])

        cur_struct.store.extend(k_store_list)

        return cur_struct

    def alloc_static_barrier(self, inner_or_outer: bool, struct):
        """Configure barriers for two-step pipeline: RMSMulMul → AddKernel

        Barrier chain:
        - mul_rms: wait [14, 5] → set [11]
        - load_residual: wait [11] → set [9]
        - add: wait [9] → set [6]
        - store: wait [6]
        """
        # First call parent to configure basic barriers
        super().alloc_static_barrier(inner_or_outer, struct)

        # Override rms sbarrier to set [5, 12] for parallel consumption
        # [5] triggers mul_rms chain, [12] triggers load_residual (avoid conflict with mul_rms[2]'s [8])
        struct.rms[0].set_sbarrier([5, 12])

        # Configure barriers for RMSMulMul + AddKernel pipeline
        if struct.mul_rms:
            # mul_rms waits for weight(14), rms(5)
            struct.mul_rms[0].set_wbarrier([14, 5])
            # mul_rms signals barrier 11 when done
            struct.mul_rms[-1].set_sbarrier([11])

        if struct.load_residual:
            # load_residual waits for rms(12), runs in parallel with mul_rms
            # Use [12] instead of [8] to avoid conflict with mul_rms chain (mul_rms[3] waits [8])
            struct.load_residual[0].set_wbarrier([12])
            # load_residual signals barrier 9 when done
            # NOTE: Use set_sbarrier (NOT set_inter_sbarrier)
            struct.load_residual[-1].set_sbarrier([9])

        if struct.add:
            # add waits for BOTH mul_rms(11) AND load_residual(9)
            struct.add[0].set_wbarrier([9, 11])
            # Use barrier [10] to avoid conflict with mul_rms[0]'s [6]
            struct.add[-1].set_sbarrier([10])

        if struct.store and struct.add:
            for k in struct.store:
                k.set_wbarrier([10])  # Follow add's sbarrier [10]

    def _RMSNormTask__lower_static(self):
        """Override to configure residual DMA (rdma_id=1) and execute two-step pipeline"""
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

            if len(struct.lora) != 0:
                self.job._fn(struct.lora[0])

            for k in struct.mul_rms:
                self.job._fn(k)

            if len(struct.lora) != 0:
                self.job._fn(struct.lora[1])

            for k in struct.load_residual:
                self.job._fn(k)

            for k in struct.add:
                self.job._fn(k)

            for k in struct.store:
                self.job._fn(k)

        lid = Var('lid', SHType.int32)
        sequence_len = self.tensor_in_list[0].shape[2]

        # Configure DMA: input (rdma_id=0), residual (rdma_id=1), output (wdma_id=0)
        self.job.set_addr_generator(self.r_addrgen[0])
        self.job.set_addr_generator(self.r_addrgen[1])
        self.job.set_addr_generator(self.w_addrgen[0])

        if len(self.res_struct.lora) != 0:
            self.job.set_addr_generator(self.w_addrgen[-1])

        self.job._fn(self.res_struct.sync[-1])
        i = Var('i', dtype=SHType.int32)
        with self.job._for(i, 0, i < sequence_len // 16, 1):
            with self.job._if(lid == 0):
                self.job.set_inter_barrier_semaphore(6, self.tensor_in_list[0].shape[0] - 1)
            rms_lower(self.res_struct)
            # restore inter barrier semaphore.
            with self.job._if(lid == 0):
                self.job.scalar_wait(False, [13])
                self.job.set_inter_barrier_semaphore(6, 1)

