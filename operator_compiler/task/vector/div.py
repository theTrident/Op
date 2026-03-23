from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import K16Shape

from AGOPS.utility import L2, ParallelDataMap
from AGOPS.operator_compiler.kernel import (DivKernel)


class DivTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.tile_num = 0

    def is_broadcast(self) -> bool:
        return self.tensor_in_list[0].shape != self.tensor_in_list[1].shape

    def alloc_l2(self):
        """Allocate L2 space for elemwise or broadcast mode

        Elemwise mode: 3 buffers (in0, in1, out)
        Broadcast mode: 4 buffers (in0, trans, in1+div_out, trans_back/store - reuse buffer 0)
        """
        if self.is_broadcast():
            # Broadcast mode: needs DLT transpose buffers
            # Buffer 0 (g0): RDMA Load in0 [c1,m,c16]
            # Buffer 1 (g2): DLT Trans result [m,c1,c16]
            # Buffer 2 (g4): RDMA Load in1 [m,1] (small, ~64B)
            # Buffer 3 (g5): DivKernel output [m,c1*c16] (large, ~2KB)
            # Buffer 4 (reuse g0): DLT Trans back [c1,m,c16] → WDMA Store
            self.buffer_in0 = 0
            self.buffer_trans = 2 * L2.L2_GROUP_SIZE
            self.buffer_in1 = 4 * L2.L2_GROUP_SIZE      # FIX: in1 单独 group
            self.buffer_div_out = 5 * L2.L2_GROUP_SIZE  # FIX: div output 单独 group
            self.buffer_store = 0  # reuse buffer_in0
        else:
            # Elemwise mode: original 3-buffer layout
            self.input_space = [0, 2 * L2.L2_GROUP_SIZE]
            self.output_space = [5 * L2.L2_GROUP_SIZE]

    def shape_norm(self):
        """Normalize shape for in0 and in1, preserving broadcast dimensions in in1

        IMPORTANT: Do NOT force in1 to have the same shape as in0.
        This preserves broadcast information for later processing.
        """
        self.tile_num = self.tensor_in_list[0].shape[0]
        tile_map = self.tensor_in_list[0].tile_map
        split_tile_axis = self.tensor_in_list[0].shape[tile_map.axis] // tile_map.tile_num

        original_shape_0 = self.tensor_in_list[0].shape
        original_shape_1 = self.tensor_in_list[1].shape

        if len(original_shape_0) == 4:
            # 4D shape: (tile_num, k1, M, K16)
            k1 = original_shape_0[1]
            m = original_shape_0[2]  # may be a Var
            k16 = original_shape_0[3]
            self.k1 = k1  # save k1 for lower() method
            target_shape_0 = K16Shape(split_tile_axis, k1, m, k16)

            # in1: preserve broadcast dimensions
            in1_k1 = original_shape_1[1]
            in1_k16 = original_shape_1[3]
            target_shape_1 = K16Shape(split_tile_axis, in1_k1, m, in1_k16)
        else:
            # original 3D processing
            target_shape_0 = K16Shape(split_tile_axis, *original_shape_0[tile_map.axis + 1:])
            target_shape_1 = K16Shape(split_tile_axis, *original_shape_1[tile_map.axis + 1:])
            self.k1 = 1

        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape_0)
        self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=target_shape_1)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape_0)

    def lower(self):
        """Main lowering entry: dispatch to elemwise or broadcast mode"""
        self.alloc_l2()
        self.job.loading_variable(self.search_vars(), self.vars_address)

        is_broadcast_mode = self.is_broadcast()
        tensor_list = self.tile_parallel()

        if is_broadcast_mode:
            return self._lower_broadcast(tensor_list)
        else:
            return self._lower_elemwise(tensor_list)

    def _lower_elemwise(self, tensor_list):
        """Element-wise division: flatten (c1*M, K16) → DivKernel → Store

        Pipeline: Load in0 → [1] → Load in1 → [2] → DivKernel → [3] → Store
        """
        sch = VecSchedule()
        all_core_map = ParallelDataMap(0, 1, [i for i in range(1)])

        # identify dimensions
        if len(tensor_list[0].shape) == 4:
            # 4D shape: (tile_axis, k1, M, K16)
            _, k1, h, w = tensor_list[0].shape
            effective_h = k1 * h  # combine as effective M dimension: k1*M
        else:
            # 3D shape: (tile_axis, M, K16)
            _, h, w = tensor_list[0].shape
            effective_h = h

        # Load in0 and in1
        k_load_in0, t_in0_l2 = sch.load(tensor_list[0], self.input_space[1], 1, 0, dst_strides=None)
        k_load_in1, t_in1_l2 = sch.load(tensor_list[1], self.input_space[0], 1, 0, dst_strides=None)
        k_load_in0.tensor_out_list[0].strides = None
        k_load_in1.tensor_out_list[0].strides = None

        # Element-wise mode: use (k1*M, K16) 2D shape
        t_in0_shape = (effective_h, w)
        t_in1_shape = (effective_h, w)

        k_div, t_div = sch.compute(
            DivKernel,
            [t_in0_l2.clone(shape=t_in0_shape, strides=None, core_map=all_core_map),
             t_in1_l2.clone(shape=t_in1_shape, strides=None, core_map=all_core_map)],
            self.output_space[0],
            dst_dtype=self.tensor_out_list[0].dtype,
            attrs={})
        k_store, _ = sch.store(tensor_list[-1], self.output_space[0], 1, 0)
        k_store.tensor_in_list[0].strides = None

        # Barrier chain
        pip = [k_load_in0, k_load_in1, k_div, k_store]
        for i, k in enumerate(pip):
            k.set_sbarrier([(i + 1) % 14])
            k.set_wbarrier([(i % 14)])

        pip[0].set_wbarrier(self.wbarrier)
        pip[-1].set_sbarrier(self.sbarrier)

        # Register kernels
        for k in pip:
            self.job._fn(k)

        return self.job

    def _lower_broadcast(self, tensor_list):
        """Broadcast division using DLT Transpose strategy

        Strategy:
          Original broadcast: [T, c1, m, c16] / [T, 1, m, 1]  — c1 and c16 need broadcast

          Through DLT transpose:
            [T, c1, m, c16] → trans[0,2,1,3] → [T, m, c1, c16] → reshape → [m, c1*c16]

          Becomes single-axis m_packed broadcast:
            [m, c1*c16] / [m, 1]  — hardware completes in one pass

        Pipeline (6 steps, linear barrier chain):
          RDMA Load in0 → DLT Trans → RDMA Load in1 → DivKernel → DLT Trans back → WDMA Store

        Barrier chain (linear):
          wbarrier → [0] → [1] → [2] → [3] → [4] → sbarrier

        Reference: RMSNorm.__core_single_tile__ (rms_norm.py:1408-1463)
        """
        sch = VecSchedule()

        # Extract dimensions from 4D tensor: (tile_axis, c1, m, c16)
        in0, in1, out = tensor_list
        T, c1, m, c16 = in0.shape

        # Step 1: RDMA Load in0 [T, c1, m, c16] → L2 Buffer 0
        k_load_in0, t_in0_l2 = sch.load(in0, self.buffer_in0, 1, 0)
        k_load_in0.tensor_out_list[0].strides = None  # FIX: prevent RDMA dst_remap leak
        k_load_in0.set_wbarrier(self.wbarrier)
        k_load_in0.set_sbarrier([0])

        # Step 2: DLT Trans [T, c1, m, c16] → [T, m, c1, c16]
        # DLT operates at 16B granularity, c16 × fp32 = 64B → 64 % 16 = 0 ✓
        k_trans, t_trans = sch.trans(t_in0_l2.clone(strides=None), self.buffer_trans, [0, 2, 1, 3])
        k_trans.set_wbarrier([0])
        k_trans.set_sbarrier([1])

        # Step 3: Reshape [T, m, c1, c16] → [m, c1*c16] (logical operation, no data movement)
        t_trans_2d = sch.reshape(t_trans, (m, c1 * c16))

        # Step 4: RDMA Load in1 [T, 1, m, 1] → L2, reshape to [m, 1]
        k_load_in1, t_in1_l2 = sch.load(in1, self.buffer_in1, 1, 0)  # FIX: use separate buffer_in1
        k_load_in1.tensor_out_list[0].strides = None  # FIX: prevent RDMA dst_remap leak
        k_load_in1.set_wbarrier([1])
        k_load_in1.set_sbarrier([2])
        t_in1_2d = t_in1_l2.clone(shape=(m, 1), strides=None)

        # Step 5: DivKernel (m, c1*c16) / (m, 1) with m_packed broadcast
        k_div, t_div = sch.compute(
            DivKernel,
            [t_trans_2d, t_in1_2d],
            self.buffer_div_out,  # FIX: use separate buffer_div_out (avoid conflict with in1)
            dst_dtype=out.dtype,
            attrs={'broadcast': 'm_packed'})
        k_div.set_wbarrier([2])
        k_div.set_sbarrier([3])

        # Step 6: Reshape [m, c1*c16] → [T, m, c1, c16]
        t_div_4d = sch.reshape(t_div, (T, m, c1, c16))

        # Step 7: DLT Trans back [T, m, c1, c16] → [T, c1, m, c16]
        k_trans_back, t_trans_back = sch.trans(t_div_4d, self.buffer_store, [0, 2, 1, 3])
        k_trans_back.set_wbarrier([3])
        k_trans_back.set_sbarrier([4])

        # Step 8: WDMA Store
        k_store, _ = sch.store(out, self.buffer_store, 1, 0)
        k_store.tensor_in_list[0].strides = None  # FIX: prevent WDMA src_remap leak
        k_store.set_wbarrier([4])
        k_store.set_sbarrier(self.sbarrier)

        # Register kernels in order
        pipeline = [k_load_in0, k_trans, k_load_in1, k_div, k_trans_back, k_store]
        for k in pipeline:
            self.job._fn(k)

        return self.job
