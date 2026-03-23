from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.operator_compiler.kernel.vector.cast_kernel import CastKernel
from AGOPS.utility import SHType, L2, Var


class CastTask(VecTask):
    """
    Cast Task: bf16/fp16 → fp32 type conversion.

    Uses CastKernel with condition bypass hardware path.
    Architecture: VecTask + VecSchedule (decoupled from VSV Pipeline).
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def alloc_l2(self):
        """Allocate L2 space: input in group0, output in group4"""
        self.input_space = [0]
        self.output_space = [L2.L2_GROUP_SIZE * 4]

    def shape_norm(self):
        """Flatten to 1D: (tile_num, ...) -> (1, total)"""
        total = self.prod(self.tensor_in_list[0].shape[1:])
        target_shape = (1, total)
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def tilling(self):
        """Calculate max elements per tiling iteration.

        Formula: 4 cores * 4 L2 groups * 32KB / max_element_bytes
        For bf16→fp32: max_width=4, max_sz=131072 elements
        """
        max_width = max(self.tensor_in_list[0].ele_bytes, self.tensor_out_list[0].ele_bytes)
        max_sz = 4 * 4 * 32 * 1024 // max_width
        total = self.prod(self.tensor_in_list[0].shape)
        return max_sz if total > max_sz else total

    def lower(self):
        """
        Tiling-based load → compute → store pipeline with full-loop and tail.

        Barrier chain: wbarrier[14] → Load → [1] → Compute → [2] → Store → [14] (循环复用)
        """
        # Validation
        assert len(self.tensor_in_list) == 1, '[CastTask] Expect single input tensor.'
        assert len(self.tensor_out_list) == 1, '[CastTask] Expect single output tensor.'
        in_dtype = self.tensor_in_list[0].dtype
        out_dtype = self.tensor_out_list[0].dtype
        assert in_dtype in [SHType.bf16, SHType.fp16], f'[CastTask] Unsupported input dtype: {in_dtype}'
        assert out_dtype == SHType.fp32, f'[CastTask] Unsupported output dtype: {out_dtype}'

        # Setup
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()

        # Create schedule
        sch = VecSchedule()
        max_sz = self.tilling()
        res_dtype = self.tensor_out_list[0].dtype

        # kernel_attrs for pp_mode
        kernel_attrs = {}
        if 'pp_mode' in self.attrs:
            kernel_attrs['pp_mode'] = self.attrs['pp_mode']

        # --- Full-loop kernels (with AddrGenerator) ---
        t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 1, max_sz)
        t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 1, max_sz)

        s_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1], addr_gen=t_in_addr_gen)
        o_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1], addr_gen=t_out_addr_gen,
                           tcm_region=self.tensor_out_list[0].tcm_region)

        k_load, t_l2 = sch.load_pattern(t_in, self.input_space[0], s_info)
        k_c, t_c = sch.compute(CastKernel, [t_l2], self.output_space[0],
                                dst_dtype=res_dtype, attrs=kernel_attrs)
        k_store, _ = sch.store_pattern(t_c, 0, o_info)

        # --- Tail kernels (fixed address, remainder processing) ---
        total_shape = self.tensor_in_list[0].shape[-1]
        remainder = total_shape % max_sz
        num_full = total_shape // max_sz
        tcm_addr_offset = max_sz * num_full * t_in.ele_bytes

        s_res_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        o_res_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1],
                               tcm_region=self.tensor_out_list[0].tcm_region)

        t_tail_in = t_in.clone(shape=(1, remainder),
                                addr=self.tensor_in_list[0].addr + tcm_addr_offset)
        k_load_res, t_l2_res = sch.load_pattern(t_tail_in, self.input_space[0], s_res_info)
        k_c_res, t_c_res = sch.compute(CastKernel, [t_l2_res], self.output_space[0],
                                        dst_dtype=res_dtype, attrs=kernel_attrs)
        out_res_addr = self.tensor_out_list[0].addr + tcm_addr_offset // t_in.ele_bytes * t_out.ele_bytes
        k_store_res, _ = sch.store_pattern(t_c_res, out_res_addr, o_res_info)

        # --- Barrier chain (both use same ID) ---
        for i, k in enumerate([k_load, k_c, k_store]):
            k.set_sbarrier([i + 1])
            k.set_wbarrier([i])
        k_load.set_wbarrier([14])
        k_store.set_sbarrier([14])

        for i, k in enumerate([k_load_res, k_c_res, k_store_res]):
            k.set_sbarrier([i + 1])
            k.set_wbarrier([i])
        k_load_res.set_wbarrier([14])
        k_store_res.set_sbarrier([14])

        # --- Emission ---
        total_sz = self.prod(self.tensor_in_list[0].shape)
        i = Var('i', dtype=SHType.int32)
        self.job.scalar_set([14])

        # Register addr generators
        if self.tensor_in_list[0].is_dynamic_shape():
            with self.job._if(total_sz // max_sz > 0):
                self.job.set_addr_generator(t_in_addr_gen)
                self.job.set_addr_generator(t_out_addr_gen)
        else:
            if total_sz // max_sz > 0:
                self.job.set_addr_generator(t_in_addr_gen)
                self.job.set_addr_generator(t_out_addr_gen)

        # Full loop
        with self.job._for(i, 0, i < total_sz // max_sz, 1):
            for k in [k_load, k_c, k_store]:
                self.job._fn(k)

        # Tail (remainder)
        if self.tensor_in_list[0].is_dynamic_shape():
            with self.job._if(total_sz % max_sz != 0):
                for k in [k_load_res, k_c_res, k_store_res]:
                    self.job._fn(k)
        else:
            if total_sz % max_sz != 0:
                for k in [k_load_res, k_c_res, k_store_res]:
                    self.job._fn(k)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)
        return self.job
