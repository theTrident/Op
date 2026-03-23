import numpy as np
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.utility import L2, Var, SHType
from AGOPS.operator_compiler.base import SHKernel


class VSTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.scalar = attrs['scalar']
        self.c_kernel = None

    def alloc_l2(self):
        self.input_space = [0]
        self.output_space = [L2.L2_GROUP_SIZE * 4]

    def shape_norm(self):
        # target_shape = (1, self.prod(self.tensor_in_list[0].shape[1:]))
        data_dtype = self.tensor_in_list[0].ele_bytes
        target_shape = (1, ((self.prod(self.tensor_in_list[0].shape[1:]) * data_dtype // L2.CORE_NUM + L2.DMA_UNITS - 1) // L2.DMA_UNITS *
                            L2.DMA_UNITS * data_dtype))
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def tilling(self):
        max_width = max(self.tensor_in_list[0].ele_bytes, self.tensor_out_list[0].ele_bytes)
        max_sz = 4 * 4 * 32 * 1024 // max_width
        return max_sz if self.prod(self.tensor_in_list[0].shape) > max_sz else self.prod(self.tensor_in_list[0].shape)

    def lower(self, c_kernel: SHKernel):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()
        max_sz = self.tilling()
        res_dtype = self.tensor_out_list[0].dtype
        if max_sz is not None:
            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 1, max_sz)
            t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 1, max_sz)
            split_axis = None if np.prod(self.tensor_in_list[0].shape) < 1024 else [1]
            s_info = SplitInfo(LayoutKind.ELEMENT_WISE, split_axis, addr_gen=t_in_addr_gen)
            o_info = SplitInfo(LayoutKind.ELEMENT_WISE, split_axis, addr_gen=t_out_addr_gen, tcm_region=self.tensor_out_list[0].tcm_region)
        else:
            t_in = self.tensor_in_list[0]
            t_out = self.tensor_out_list[0]
            s_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
            o_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1], tcm_region=self.tensor_out_list[0].tcm_region)

        k_load, t_l2 = sch.load_pattern(t_in, self.input_space[0], s_info)
        scalar = self.tensor_out_list[0].clone(scalar=self.scalar)
        k_c, t_c = sch.compute(c_kernel, [t_l2, scalar], self.output_space[0], dst_dtype=res_dtype)
        k_store, _ = sch.store_pattern(t_c, 0, o_info)

        s_res_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        o_res_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        o_res_info.tcm_region = self.tensor_out_list[0].tcm_region

        tcm_addr_offset = max_sz * (self.tensor_in_list[0].shape[-1] // max_sz) * t_in.ele_bytes
        t_l2_res = t_in.clone(shape=(1, self.tensor_in_list[0].shape[-1] % max_sz), addr=t_in.addr + tcm_addr_offset)
        t_l2_out_res = t_l2_res.clone(addr=t_out.addr + t_in.shape[-1] // max_sz // self.tensor_out_list[0].ele_bytes)
        k_load_res, t_l2_res = sch.load_pattern(t_l2_res, self.input_space[0], s_res_info)
        k_c_res, t_c_res = sch.compute(c_kernel, [t_l2_res, scalar], self.output_space[0], dst_dtype=res_dtype)
        out_res_addr = self.tensor_out_list[0].addr + tcm_addr_offset // t_in.ele_bytes * t_out.ele_bytes
        k_store_res, _ = sch.store_pattern(t_c_res, out_res_addr, o_res_info)

        # sync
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
        # lower
        total_sz = self.prod(self.tensor_in_list[0].shape)
        i = Var('i', dtype=SHType.int32)
        self.job.scalar_set([14])
        if self.tensor_in_list[0].is_dynamic_shape():
            with self.job._if(total_sz // max_sz > 0):
                self.job.set_addr_generator(t_in_addr_gen)
                self.job.set_addr_generator(t_out_addr_gen)
        else:
            if total_sz // max_sz > 0:
                self.job.set_addr_generator(t_in_addr_gen)
                self.job.set_addr_generator(t_out_addr_gen)

        with self.job._for(i, 0, i < total_sz // max_sz, 1):
            for k in [k_load, k_c, k_store]:
                self.job._fn(k)

        if self.tensor_in_list[0].is_dynamic_shape():
            with self.job._if(total_sz % max_sz != 0):
                for k in [k_load_res, k_c_res, k_store_res]:
                    k.set_sbarrier([i + 1])
                    k.set_wbarrier([i])
        else:
            if total_sz % max_sz != 0:
                for k in [k_load_res, k_c_res, k_store_res]:
                    self.job._fn(k)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)
        return self.job
