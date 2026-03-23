import copy
from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import L2, SHJob, SHType, Var, EngineName, Expr, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, GemmKernel, KlWDMA
from AGOPS.operator_compiler.task.tensor.gemm.full_collect_gemm_op import FullCollectGemmTask
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager


class BroadcastGemmTask(FullCollectGemmTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        if "act_fn" in self.attrs:
            lut_tensor = self.each_tile_in_list.pop(-1)
            lut_tensor = lut_tensor.clone(tile_map=None)
            lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
            load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
            load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
            load_lut_kernel.set_sbarrier(self.sbarrier)
        else:
            load_lut_kernel = None
        tile_num, tile_n_num, tile_k_num, tile_n_len, tile_k_len, _, _ = self.tensor_in_list[1].shape
        _, _, m, _ = self.tensor_in_list[0].shape
        tile_m_len = 64
        m_loop_times = m // tile_m_len
        m_odd_len = m % tile_m_len
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.each_tile_in_list[0],
                                                                 EngineName.rdma,
                                                                 0,
                                                                 tile_m_len,
                                                                 tile_k_len,
                                                                 tile_k_num,
                                                                 tile_nh_num=tile_n_num)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.each_tile_out_list[0], EngineName.wdma, 0, tile_m_len, tile_n_len, tile_n_num)
        elem_task = BroadcastGemmElemTask(name=self.name + f"elem_task",
                                          tensor_in_list=[elem_in_tensor] + self.tensor_in_list[1:],
                                          tensor_out_list=[elem_out_tensor],
                                          attrs=self.attrs,
                                          sbarrier=self.sbarrier,
                                          wbarrier=self.sbarrier,
                                          tile_num=tile_num)

        odd_in_tensor = self.gen_odd_tensor(self.each_tile_in_list[0], in_addr_generator, m_odd_len, tile_k_len)
        odd_out_tensor = self.gen_odd_tensor(self.each_tile_out_list[0], out_addr_generator, m_odd_len, tile_n_len)
        odd_task = BroadcastGemmElemTask(name=self.name + "odd_task",
                                         tensor_in_list=[odd_in_tensor] + self.tensor_in_list[1:],
                                         tensor_out_list=[odd_out_tensor],
                                         attrs=self.attrs,
                                         sbarrier=self.sbarrier,
                                         wbarrier=self.sbarrier,
                                         tile_num=tile_num)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if load_lut_kernel:
            job._fn(load_lut_kernel)
        else:
            job.scalar_set(self.sbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if isinstance(m_odd_len, Expr):
            i = Var("i", dtype=SHType.int32)
            with job._for(i, 0, i < m_loop_times, 1):
                job._job(elem_task.lower())
            with job._if(m_odd_len > 0):
                job._job(odd_task.lower())
        elif isinstance(m_odd_len, int):
            for _ in range(m_loop_times):
                job._job(elem_task.lower())
            if m_odd_len > 0:
                job._job(odd_task.lower())
        else:
            assert False
        return job


class BroadcastGemmElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None, tile_num=52):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)
        self.tile_num = tile_num

    def lower(self):
        ## TODO tile k n
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)

        tensor_in_tensor = self.gen_buffer_tensor(self.tensor_in_list[0], 0)
        tile0_tensor = tensor_in_tensor.clone(inter_addr_id=5)
        other_tile_tensor = tensor_in_tensor.clone(inter_addr_id=6, loc=BufferType.NOC_L2)
        tensor_out_tensor = self.tensor_out_list[0].clone(addr=L2.L2_ADDR + L2.L2_SIZE // 2, loc=BufferType.L2, addr_generator=None, strides=None)
        store_tensor = self.gen_buffer_tensor(self.tensor_out_list[0], L2.L2_ADDR + L2.L2_SIZE // 2)

        tile0_load_kernel = KlRDMA("tile0_load_feature_tcm_to_l2")
        tile0_load_kernel.construct([self.tensor_in_list[0]], [tensor_in_tensor])
        tile0_load_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(tile0_load_kernel.name))

        broadcast_kenel = KlWDMA("broadcast_feature_from_tile0_l2")
        broadcast_kenel.construct([tile0_tensor], [other_tile_tensor])
        broadcast_kenel.set_wbarrier(barrier_manager.inquire_inside_barrier(tile0_load_kernel.name))
        broadcast_kenel.set_sbarrier(barrier_manager.aloc_inside_barrier(broadcast_kenel.name))
        broadcast_kenel.set_head_addr_id(6)
        broadcast_kenel.set_inter_sbarrier(barrier_manager.aloc_inter_barrier(broadcast_kenel.name))

        attrs = copy.deepcopy(self.attrs)
        if "act_fn" in self.attrs:
            attrs["lut_cal_en"] = True
        tile0_tensor_kernel = GemmKernel("gemm_compute")
        tile0_tensor_kernel.construct([tensor_in_tensor] + self.tensor_in_list[1:], [tensor_out_tensor], attrs)
        tensor_kernel = copy.deepcopy(tile0_tensor_kernel)
        tile0_tensor_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(broadcast_kenel.name))
        tile0_tensor_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(tile0_tensor_kernel.name))

        tensor_kernel.set_inter_wbarrier(barrier_manager.inquire_inter_barrier(broadcast_kenel.name))
        tensor_kernel.set_sbarrier(barrier_manager.inquire_inside_barrier(tile0_tensor_kernel.name))
        # tensor_kernel.set_head_addr_id(5)
        # tensor_kernel.set_inter_sbarrier(barrier_manager.aloc_inter_barrier(tensor_kernel.name))

        store_kernel = KlWDMA("store_output_from_l2_to_tcm")
        store_kernel.construct([store_tensor], self.tensor_out_list)
        store_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(tile0_tensor_kernel.name))
        store_kernel.set_sbarrier(self.sbarrier)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        lid = Var('lid', SHType.int32)
        with job._if(lid == 0):
            job._fn(tile0_load_kernel)
            job._fn(broadcast_kenel)
            job._fn(tile0_tensor_kernel)
            # job.set_inter_barrier_semaphore(barrier_manager.inquire_inter_barrier(tensor_kernel.name)[0], self.tile_num-1)
            # job.scalar_wait(True, barrier_manager.inquire_inter_barrier(tensor_kernel.name))
            # job.set_inter_barrier_semaphore(barrier_manager.inquire_inter_barrier(tensor_kernel.name)[0], 1)
        with job._else():
            job._fn(tensor_kernel)
        job._fn(store_kernel)
        return job

    def gen_const_tensor(self, consts, n_idx, k_idx):
        tile_n_num, tile_k_num, nh, kh, nl, kl = self.tensor_in_list[1].shape
        con_list = []
        for con in consts:
            offset = n_idx * con.size // tile_n_num + k_idx * con.size // tile_k_num // tile_n_num
            shape = list(con.shape)[2:]
            this_con = con.clone(name=con.name + f"_nidx_{n_idx}_kidx_{n_idx}", addr=con.addr + offset, shape=shape)
            con_list.append(this_con)
        return con_list

    def gen_buffer_tensor(self, tensor, buffer_addr):
        if tensor.core_map.tile_num == L2.CORE_NUM:
            stride = [[L2.CORE_NUM, tensor.size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        elif tensor.core_map.tile_num == 1:
            stride = None
        else:
            assert False
        return tensor.clone(addr=buffer_addr, strides=stride, loc=BufferType.L2, addr_generator=None)
