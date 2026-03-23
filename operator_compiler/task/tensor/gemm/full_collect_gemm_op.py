import copy
from typing import List
from AGOPS.operator_compiler.base import SHTask, SHKernel
from AGOPS.utility import SHTensor, L2, AddrGenerator, SHJob, SHType, Var, EngineName, Expr, ParallelDataMap, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, GemmKernel, KlWDMA, KlTDMA, AddKernel, LutKernel, SigmoidKernel
from AGOPS.operator_compiler.task.tensor.tensor_base import reduce_tile_map


class FullCollectGemmTask(SHTask):

    def __init__(
        self,
        name,
        tensor_in_list,
        tensor_out_list,
        attrs,
        sbarrier,
        wbarrier,
        vars_address=None,
    ):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.preprocess()

    def preprocess(self):
        ## reduce tile map
        self.each_tile_in_list: List[SHTensor] = reduce_tile_map(self.tensor_in_list)
        self.each_tile_out_list: List[SHTensor] = reduce_tile_map(self.tensor_out_list)
        ## gen_core_map
        m = list(self.each_tile_in_list[0].shape)[-2]
        if isinstance(m, Expr):
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        elif m % 16 == 0:
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        else:
            core_map = ParallelDataMap(-2, 1, [0])
        self.each_tile_in_list[0].core_map = core_map
        self.each_tile_out_list[0].core_map = core_map

    def lower(self):
        GLOBAL_BARRIER = 15
        if "act_fn" in self.attrs:
            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                load_lut_kernel = None
            else:
                lut_tensor = self.each_tile_in_list.pop(-1)
                lut_tensor = lut_tensor.clone(tile_map=None)
                lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
                load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
                load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
                load_lut_kernel.set_sbarrier([GLOBAL_BARRIER])
        else:
            load_lut_kernel = None
        tile_num, tile_n_num, tile_k_num, tile_n_len, _, _, _ = self.tensor_in_list[1].shape
        kh, m, kl = self.each_tile_in_list[0].shape
        assert kh % tile_k_num == 0
        each_tile_k_len = kh // tile_k_num
        # TODO from graph attrs?
        tile_m_len = 64
        m_loop_times = m // tile_m_len
        m_odd_len = m % tile_m_len
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.each_tile_in_list[0],
                                                                 EngineName.rdma,
                                                                 0,
                                                                 tile_m_len,
                                                                 each_tile_k_len,
                                                                 tile_k_num,
                                                                 tile_nh_num=tile_n_num)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.each_tile_out_list[0], EngineName.wdma, 0, tile_m_len, tile_n_len, tile_n_num)
        elem_task = FullCollectGemmElemTask(name=self.name + f"elem_task",
                                            tensor_in_list=[elem_in_tensor] + self.each_tile_in_list[1:],
                                            tensor_out_list=[elem_out_tensor],
                                            attrs=self.attrs,
                                            sbarrier=[GLOBAL_BARRIER],
                                            wbarrier=[GLOBAL_BARRIER])

        odd_in_tensor = self.gen_odd_tensor(self.each_tile_in_list[0], in_addr_generator, m_odd_len, each_tile_k_len)
        odd_out_tensor = self.gen_odd_tensor(self.each_tile_out_list[0], out_addr_generator, m_odd_len, tile_n_len)
        odd_task = FullCollectGemmElemTask(name=self.name + "odd_task",
                                           tensor_in_list=[odd_in_tensor] + self.each_tile_in_list[1:],
                                           tensor_out_list=[odd_out_tensor],
                                           attrs=self.attrs,
                                           sbarrier=[GLOBAL_BARRIER],
                                           wbarrier=[GLOBAL_BARRIER])

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if load_lut_kernel:
            job._fn(load_lut_kernel)
        else:
            job.scalar_set([GLOBAL_BARRIER])
        job.set_inter_barrier_semaphore(13, tile_num - 1)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if isinstance(m_odd_len, Expr):
            if "context_pipeline" in self.attrs and self.attrs["context_pipeline"]:
                i = Var("i", dtype=SHType.int32)
                # job._fn("int32_t i = 0;")
                # elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(i)
                # _, _ , elem_last_tail_job = elem_task.double_buffer_lower(i - 1)
                # odd_head_job, odd_mid_job, odd_tail_job = odd_task.double_buffer_lower(m_loop_times)
                job.scalar_wait(False, [GLOBAL_BARRIER])
                job.scalar_set([11, 13])
                with job._if(m_loop_times > 0):
                    elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(0)
                    for j in elem_head_job:
                        job._job(j)
                    job.scalar_wait(False, [11, 12])
                    job.scalar_set([11, 12, 13, 14])
                    job._job(elem_mid_job)
                    with job._for(i, 1, i < m_loop_times, 1):
                        elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(i)
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(i - 1)
                        # elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(1)
                        # _, _ , elem_last_tail_job = elem_task.double_buffer_lower(0)
                        job._job(elem_head_job[0])
                        job._job(elem_last_tail_job[0])
                        job._job(elem_head_job[1])
                        job._job(elem_last_tail_job[1])
                        job._job(elem_mid_job)
                    with job._if(m_odd_len > 0):
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(m_loop_times - 1)
                        odd_head_job, odd_mid_job, odd_tail_job = odd_task.double_buffer_lower(m_loop_times)
                        job._job(odd_head_job[0])
                        job._job(elem_last_tail_job[0])
                        job._job(odd_head_job[1])
                        job._job(elem_last_tail_job[1])
                        job._job(odd_mid_job)
                        job.scalar_wait(False, [11, 12, 13, 14])
                        job.scalar_set([12, 14])
                        job._job(odd_tail_job[0])
                        job._job(odd_tail_job[1])
                    with job._else():
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(m_loop_times - 1)
                        job.scalar_wait(False, [11, 12, 13, 14])
                        job.scalar_set([12, 14])
                        for j in elem_last_tail_job:
                            job._job(j)
                with job._else():
                    odd_head_job, odd_mid_job, odd_tail_job = odd_task.double_buffer_lower(0)
                    job._job(odd_head_job[0])
                    job._job(odd_head_job[1])
                    job.scalar_wait(False, [11, 12])
                    job.scalar_set([11, 12, 13, 14])
                    job._job(odd_mid_job)
                    job.scalar_wait(False, [11, 12, 13, 14])
                    job.scalar_set([12, 14])
                    job._job(odd_tail_job[0])
                    job._job(odd_tail_job[1])
                job.scalar_wait(False, [13, 14])
                job.scalar_set([GLOBAL_BARRIER])
            else:
                i = Var("i", dtype=SHType.int32)
                with job._if(m_loop_times > 0):
                    with job._for(i, 0, i < m_loop_times, 1, gen_modify=False):
                        job._job(elem_task.lower())
                with job._if(m_odd_len > 0):
                    job._job(odd_task.lower())

        elif isinstance(m_odd_len, int):
            if "context_pipeline" in self.attrs and self.attrs["context_pipeline"]:
                job.scalar_wait(False, [GLOBAL_BARRIER])
                job.scalar_set([11, 13])
                if m_loop_times > 0:
                    elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(0)
                    for j in elem_head_job:
                        job._job(j)
                    job.scalar_wait(False, [11, 12])
                    job.scalar_set([11, 12, 13, 14])
                    job._job(elem_mid_job)
                    for idx in range(1, m_loop_times):
                        elem_head_job, elem_mid_job, _ = elem_task.double_buffer_lower(idx)
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(idx - 1)
                        job._job(elem_head_job[0])
                        job._job(elem_last_tail_job[0])
                        job._job(elem_head_job[1])
                        job._job(elem_last_tail_job[1])
                        job._job(elem_mid_job)
                    if m_odd_len > 0:
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(m_loop_times - 1)
                        odd_head_job, odd_mid_job, odd_tail_job = odd_task.double_buffer_lower(m_loop_times)
                        job._job(odd_head_job[0])
                        job._job(elem_last_tail_job[0])
                        job._job(odd_head_job[1])
                        job._job(elem_last_tail_job[1])
                        job._job(odd_mid_job)
                        job.scalar_wait(False, [11, 12, 13, 14])
                        job.scalar_set([12, 14])
                        job._job(odd_tail_job[0])
                        job._job(odd_tail_job[1])
                    else:
                        _, _ , elem_last_tail_job = elem_task.double_buffer_lower(m_loop_times - 1)
                        job.scalar_wait(False, [11, 12, 13, 14])
                        job.scalar_set([12, 14])
                        for j in elem_last_tail_job:
                            job._job(j)
                else:
                    odd_head_job, odd_mid_job, odd_tail_job = odd_task.double_buffer_lower(m_loop_times)
                    job._job(odd_head_job[0])
                    job._job(odd_head_job[1])
                    job.scalar_wait(False, [11, 12])
                    job.scalar_set([11, 12, 13, 14])
                    job._job(odd_mid_job)
                    job.scalar_wait(False, [11, 12, 13, 14])
                    job.scalar_set([12, 14])
                    job._job(odd_tail_job[0])
                    job._job(odd_tail_job[1])
                job.scalar_wait(False, [13, 14])
                job.scalar_set([GLOBAL_BARRIER])
            else:
                for _ in range(m_loop_times):
                    job._job(elem_task.lower())
                if m_odd_len > 0:
                    job._job(odd_task.lower())
        else:
            assert False
        job.scalar_wait(False, [GLOBAL_BARRIER])
        job.set_inter_barrier_semaphore(13, 1)
        job.scalar_set(self.sbarrier)
        return job

    def gen_elem_tensor(self, tensor: SHTensor, addr_generator_engine, addr_generator_id, elem_len=16, tile_kh_len=0, tile_kh_num=1, tile_nh_num=1):
        kh, m, k16 = tensor.shape
        if tile_kh_num > 1:
            addr_length = [tile_kh_num, tile_nh_num, 65535]
            addr_stride = [tile_kh_len * m * k16 * tensor.ele_bytes, 0, elem_len * k16 * tensor.ele_bytes]
        else:
            addr_length = [65535]
            addr_stride = [elem_len * k16 * tensor.ele_bytes]
            assert tile_kh_len == kh
        addr_generator = AddrGenerator(addr_generator_engine, addr_generator_id, tensor.addr, first_flag=1, length=addr_length, stride=addr_stride)
        elem_tensor = tensor.clone(name=tensor.name + '_elem',
                                   shape=(tile_kh_len, elem_len, k16),
                                   addr=0,
                                   addr_generator=addr_generator,
                                   strides=[[elem_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1],
                                            [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0]])
        return elem_tensor, addr_generator

    def gen_odd_tensor(self, tensor, addr_generator, m_odd_len, tile_kh_len=0):
        kh, m, k16 = tensor.shape
        if tensor.core_map.tile_num == L2.CORE_NUM:
            stride = [[m_odd_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1], [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0]]
        elif tensor.core_map.tile_num == 1:
            stride = None
        else:
            assert False
        odd_tensor = tensor.clone(name=tensor.name + '_elem',
                                  shape=(tile_kh_len, m_odd_len, k16),
                                  addr=0,
                                  addr_generator=addr_generator,
                                  strides=stride)
        return odd_tensor


class FullCollectGemmElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        assert self.sbarrier == self.wbarrier

    def preprocess(self):
        ## gen_core_map
        m = list(self.tensor_in_list[0].shape)[-2]
        if isinstance(m, Expr):
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        elif m % 16 == 0:
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        else:
            core_map = ParallelDataMap(-2, 1, [0])
        self.tensor_in_list[0].core_map = core_map
        self.tensor_out_list[0].core_map = core_map

    def lower(self):
        tile_n_num, tile_k_num, nh, kh, nl, kl = self.tensor_in_list[1].shape
        pingpong = tile_k_num > 1
        l2_manager = L2BufferManager(pingpong)
        lid = Var("lid", SHType.int32)
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        for n_idx in range(tile_n_num):
            load_kernels = []
            broadcast_kernels = []
            copy_kernels = []
            tensor_kernels = []
            add_kernels = []
            store_kernels = []
            for k_idx in range(tile_k_num):
                in_buffer_tensor = self.tensor_in_list[0].clone(
                    name="in_buffer_tensor",
                    addr=l2_manager.get_tensor_out_addr(k_idx) if pingpong else l2_manager.get_sotre_addr(k_idx),
                    loc=BufferType.L2,
                    strides=self.gen_buffer_stride(self.tensor_in_list[0]),
                    addr_generator=None)
                load_kernel = KlRDMA("load_kernel")
                load_kernel.construct([self.tensor_in_list[0]], [in_buffer_tensor])
                # load_kernel.set_wbarrier(self.wbarrier)
                # load_kernel.set_sbarrier([8])
                load_kernels.append(load_kernel)

                broadcast_dst_tensor = in_buffer_tensor.clone(name="broadcast_dst_tensor",
                                                              loc=BufferType.NOC_L2,
                                                              inter_addr_id=6,
                                                              addr=l2_manager.get_tensor_in_addr(k_idx) +
                                                              lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
                broadcast_kernel = KlWDMA("broadcast_tdma_kernel")
                broadcast_kernel.construct([in_buffer_tensor], [broadcast_dst_tensor])
                # broadcast_kernel.set_wbarrier([8])
                # broadcast_kernel.set_sbarrier([5])
                # broadcast_kernel.set_head_addr_id(6)
                # broadcast_kernel.set_inter_sbarrier([15])
                broadcast_kernels.append(broadcast_kernel)

                copy_buffer_tensor = in_buffer_tensor.clone(addr=l2_manager.get_tensor_in_addr(k_idx) +
                                                            lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
                copy_kernel = KlTDMA("copy_dlt_kernel")
                copy_kernel.construct([in_buffer_tensor], [copy_buffer_tensor])
                # copy_kernel.set_wbarrier([5])
                # copy_kernel.set_inter_wbarrier([15])
                # copy_kernel.set_sbarrier([4])
                copy_kernels.append(copy_kernel)

                _, m, k16 = self.tensor_in_list[0].shape
                l2_in_tensor = self.tensor_in_list[0].clone(name="l2_in_tensor",
                                                            shape=(kh, m, k16),
                                                            addr=l2_manager.get_tensor_in_addr(k_idx),
                                                            loc=BufferType.L2,
                                                            addr_generator=None)
                out_buffer_addr = l2_manager.get_sotre_addr(k_idx) if k_idx == 0 else l2_manager.get_tensor_out_addr(k_idx)
                l2_out_tensor = self.tensor_out_list[0].clone(name="l2_out_tensor",
                                                              loc=BufferType.L2,
                                                              addr=out_buffer_addr,
                                                              addr_generator=None,
                                                              strides=None)
                tensor_kernel = GemmKernel("gemm_compute")
                attrs = copy.deepcopy(self.attrs)
                if "bias" in attrs and attrs["bias"] and k_idx > 0:
                    del attrs["bias"]
                if tile_k_num == 1 and "act_fn" in self.attrs:
                    if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                        attrs['lut_cal_en'] = False
                    else:
                        attrs["lut_cal_en"] = True
                tensor_kernel.construct([l2_in_tensor] + self.gen_const_tensor(self.tensor_in_list[1:], n_idx, k_idx), [l2_out_tensor], attrs)
                # tensor_kernel.set_wbarrier([4] if tile_k_num > 2 or n_idx == 0 else self.wbarrier)
                # tensor_kernel.set_sbarrier(self.sbarrier if tile_k_num > 1 and k_idx == 0 else [9])
                tensor_kernels.append(tensor_kernel)

                if k_idx > 0:
                    last_result_ten = l2_out_tensor.clone(name="last_result", addr=l2_manager.get_sotre_addr(k_idx - 1))
                    current_result_ten = l2_out_tensor.clone(name="current_result", addr=l2_manager.get_sotre_addr(k_idx))
                    add_kernel = AddKernel("add_compute")
                    add_kernel.construct([last_result_ten, l2_out_tensor], [current_result_ten])
                    # add_kernel.set_wbarrier([9])
                    # add_kernel.set_sbarrier([10])
                    add_kernels.append(add_kernel)
                else:
                    add_kernels.append(None)
                if k_idx == tile_k_num - 1:
                    if k_idx == 0:
                        if "act_fn" in self.attrs and 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                            lut_in_tensor = l2_out_tensor.clone(strides=None)
                            lut_out_tensor = l2_out_tensor.clone(addr=0, strides=None)
                            k1_lut_kernel = SigmoidKernel("sigmoid")
                            attrs = copy.deepcopy(self.attrs)
                            scalar = l2_in_tensor.clone(scalar=-1, strides=None)
                            k1_lut_kernel.construct([lut_in_tensor, scalar], [lut_out_tensor.clone(addr=0)], attrs)
                            store_l2_tensor = lut_out_tensor.clone(strides=self.gen_buffer_stride(l2_out_tensor))
                        else:
                            store_l2_tensor = l2_out_tensor.clone(strides=self.gen_buffer_stride(l2_out_tensor))
                    else:
                        if "act_fn" in self.attrs:
                            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                                lut_out_tensor = current_result_ten.clone(name="current_result",
                                                                          addr=l2_manager.get_sotre_addr(k_idx + 1),
                                                                          strides=None)
                                lut_kernel = SigmoidKernel("sigmoid")
                                attrs = copy.deepcopy(self.attrs)
                                scalar = l2_in_tensor.clone(scalar=-1, strides=None)
                                lut_kernel.construct([current_result_ten, scalar], [lut_out_tensor], attrs)
                            else:
                                lut_out_tensor = current_result_ten.clone(name="current_result", addr=l2_manager.get_sotre_addr(k_idx + 1))
                                lut_kernel = LutKernel("Lut_Kernel")
                                lut_kernel.construct([current_result_ten], [lut_out_tensor], {})
                            store_l2_tensor = lut_out_tensor.clone(strides=self.gen_buffer_stride(current_result_ten))
                        else:
                            lut_kernel = None
                            store_l2_tensor = current_result_ten.clone(strides=self.gen_buffer_stride(current_result_ten))
                    store_kernel = KlWDMA("store")
                    store_kernel.construct([store_l2_tensor], self.tensor_out_list)
                    # store_kernel.set_wbarrier([9] if tile_k_num == 1 else [10])
                    # store_kernel.set_sbarrier(self.sbarrier)
                    store_kernels.append(store_kernel)
                else:
                    store_kernels.append(None)
            if pingpong:
                job._fn(self.set_kernel_barrier(load_kernels[0], wbarrier=self.wbarrier, sbarrier=[0], head_id=6, inter_sbarrier=[13]))
                job._fn(self.set_kernel_barrier(broadcast_kernels[0], wbarrier=[0], sbarrier=[2], head_id=6, inter_sbarrier=[15],
                                                inter_wbarrier=[13]))
                job._fn(self.set_kernel_barrier(copy_kernels[0], wbarrier=[2], inter_wbarrier=[15], sbarrier=[6, 4]))
                job._fn(self.set_kernel_barrier(load_kernels[1], wbarrier=[4], sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                job._fn(self.set_kernel_barrier(tensor_kernels[0], wbarrier=[6], sbarrier=[8]))
                job._fn(self.set_kernel_barrier(broadcast_kernels[1], wbarrier=[1], sbarrier=[3], head_id=6, inter_sbarrier=[15],
                                                inter_wbarrier=[13]))
                job._fn(self.set_kernel_barrier(copy_kernels[1], wbarrier=[3], inter_wbarrier=[15], sbarrier=[7, 5]))
                for idx in range(1, tile_k_num - 1):
                    job._fn(
                        self.set_kernel_barrier(load_kernels[idx + 1],
                                                wbarrier=[4 + idx % 2, 8 + (idx + 1) % 2],
                                                sbarrier=[0 + (idx + 1) % 2],
                                                head_id=6,
                                                inter_sbarrier=[13]))
                    job._fn(self.set_kernel_barrier(tensor_kernels[idx], wbarrier=[6 + idx % 2], sbarrier=[10 + idx % 2]))
                    job._fn(
                        self.set_kernel_barrier(broadcast_kernels[idx + 1],
                                                wbarrier=[0 + (idx + 1) % 2],
                                                sbarrier=[2 + (idx + 1) % 2],
                                                head_id=6,
                                                inter_sbarrier=[15],
                                                inter_wbarrier=[13]))
                    job._fn(
                        self.set_kernel_barrier(copy_kernels[idx + 1],
                                                wbarrier=[2 + (idx + 1) % 2],
                                                inter_wbarrier=[15],
                                                sbarrier=[4 + (idx + 1) % 2, 6 + (idx + 1) % 2]))
                    job._fn(self.set_kernel_barrier(add_kernels[idx], wbarrier=[10 + idx % 2], sbarrier=[8 + idx % 2]))
                job._fn(self.set_kernel_barrier(tensor_kernels[-1], wbarrier=[6 + (tile_k_num - 1) % 2], sbarrier=[10 + (tile_k_num - 1) % 2]))
                job._fn(self.set_kernel_barrier(add_kernels[-1], wbarrier=[10 + (tile_k_num - 1) % 2], sbarrier=[8 + (tile_k_num - 1) % 2]))
                if lut_kernel:
                    job._fn(self.set_kernel_barrier(lut_kernel, wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=[12]))
                    job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[12], sbarrier=self.sbarrier))
                else:
                    job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=self.sbarrier))
            else:
                if n_idx == 0:
                    job._fn(self.set_kernel_barrier(load_kernel, wbarrier=self.wbarrier, sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                    job._fn(self.set_kernel_barrier(broadcast_kernel, wbarrier=[1], sbarrier=[2], inter_wbarrier=[13], head_id=6,
                                                    inter_sbarrier=[15]))
                    job._fn(self.set_kernel_barrier(copy_kernel, wbarrier=[2], inter_wbarrier=[15], sbarrier=[3]))
                job._fn(self.set_kernel_barrier(tensor_kernel, wbarrier=[3] if n_idx == 0 else self.wbarrier, sbarrier=[4]))
                if "act_fn" in self.attrs and 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                    job._fn(self.set_kernel_barrier(k1_lut_kernel, wbarrier=[4], sbarrier=[5]))
                    job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[5], sbarrier=self.sbarrier))
                else:
                    job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[4], sbarrier=self.sbarrier))

        return job


    def double_buffer_lower(self, m_idx):
        tile_n_num, tile_k_num, nh, kh, nl, kl = self.tensor_in_list[1].shape
        pingpong = tile_k_num > 1
        l2_manager = L2BufferManager(True)
        lid = Var("lid", SHType.int32)
        head_job = SHJob()
        head_job2 = SHJob()
        mid_job = SHJob()
        tail_job = SHJob()
        tail_job2 = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            head_job.loading_variable(vars_list, self.vars_address)
        

        all_load_kernels = []
        all_broadcast_kernels = []
        all_copy_kernels = []
        all_tensor_kernels = []
        all_add_kernels = []
        all_store_kernels = []
        all_lut_kernels = []
        for n_idx in range(tile_n_num):
            load_kernels = []
            broadcast_kernels = []
            copy_kernels = []
            tensor_kernels = []
            add_kernels = []
            store_kernels = []
            for k_idx in range(tile_k_num):
                in_buffer_tensor = self.tensor_in_list[0].clone(
                    name="in_buffer_tensor",
                    addr=l2_manager.get_tensor_out_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num) if pingpong else l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num),
                    loc=BufferType.L2,
                    strides=self.gen_buffer_stride(self.tensor_in_list[0]),
                    addr_generator=None)
                load_kernel = KlRDMA("load_kernel")
                load_kernel.construct([self.tensor_in_list[0]], [in_buffer_tensor])
                load_kernels.append(load_kernel)

                broadcast_dst_tensor = in_buffer_tensor.clone(name="broadcast_dst_tensor",
                                                              loc=BufferType.NOC_L2,
                                                              inter_addr_id=6,
                                                              addr=l2_manager.get_tensor_in_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num) +
                                                              lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
                broadcast_kernel = KlWDMA("broadcast_tdma_kernel")
                broadcast_kernel.construct([in_buffer_tensor], [broadcast_dst_tensor])
                broadcast_kernels.append(broadcast_kernel)

                copy_buffer_tensor = in_buffer_tensor.clone(addr=l2_manager.get_tensor_in_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num) +
                                                            lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
                copy_kernel = KlTDMA("copy_dlt_kernel")
                copy_kernel.construct([in_buffer_tensor], [copy_buffer_tensor])
                copy_kernels.append(copy_kernel)

                _, m, k16 = self.tensor_in_list[0].shape
                l2_in_tensor = self.tensor_in_list[0].clone(name="l2_in_tensor",
                                                            shape=(kh, m, k16),
                                                            addr=l2_manager.get_tensor_in_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num),
                                                            loc=BufferType.L2,
                                                            addr_generator=None)
                out_buffer_addr = l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num) if k_idx == 0 else l2_manager.get_tensor_out_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num)
                l2_out_tensor = self.tensor_out_list[0].clone(name="l2_out_tensor",
                                                              loc=BufferType.L2,
                                                              addr=out_buffer_addr,
                                                              addr_generator=None,
                                                              strides=None)
                tensor_kernel = GemmKernel("gemm_compute")
                attrs = copy.deepcopy(self.attrs)
                if "bias" in attrs and attrs["bias"] and k_idx > 0:
                    del attrs["bias"]
                if tile_k_num == 1 and "act_fn" in self.attrs:
                    if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                        attrs['lut_cal_en'] = False
                    else:
                        attrs["lut_cal_en"] = True
                tensor_kernel.construct([l2_in_tensor] + self.gen_const_tensor(self.tensor_in_list[1:], n_idx, k_idx), [l2_out_tensor], attrs)
                tensor_kernels.append(tensor_kernel)

                if k_idx > 0:
                    last_result_ten = l2_out_tensor.clone(name="last_result", addr=l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num - 1))
                    current_result_ten = l2_out_tensor.clone(name="current_result", addr=l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num))
                    add_kernel = AddKernel("add_compute")
                    add_kernel.construct([last_result_ten, l2_out_tensor], [current_result_ten])
                    add_kernels.append(add_kernel)
                else:
                    add_kernels.append(None)
                if k_idx == tile_k_num - 1:
                    if k_idx == 0:
                        if "act_fn" in self.attrs and 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                            lut_in_tensor = l2_out_tensor.clone(strides=None)
                            lut_out_tensor = l2_out_tensor.clone(addr=0, strides=None)
                            k1_lut_kernel = SigmoidKernel("sigmoid")
                            attrs = copy.deepcopy(self.attrs)
                            scalar = l2_in_tensor.clone(scalar=-1, strides=None)
                            k1_lut_kernel.construct([lut_in_tensor, scalar], [lut_out_tensor.clone(addr=0)], attrs)
                            store_l2_tensor = lut_out_tensor.clone(strides=self.gen_buffer_stride(l2_out_tensor))
                        else:
                            store_l2_tensor = l2_out_tensor.clone(strides=self.gen_buffer_stride(l2_out_tensor))
                    else:
                        if "act_fn" in self.attrs:
                            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                                lut_out_tensor = current_result_ten.clone(name="current_result",
                                                                          addr=l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num + 1),
                                                                          strides=None)
                                lut_kernel = SigmoidKernel("sigmoid")
                                attrs = copy.deepcopy(self.attrs)
                                scalar = l2_in_tensor.clone(scalar=-1, strides=None)
                                lut_kernel.construct([current_result_ten, scalar], [lut_out_tensor], attrs)
                            else:
                                lut_out_tensor = current_result_ten.clone(name="current_result", addr=l2_manager.get_sotre_addr(k_idx + n_idx * tile_k_num + m_idx * tile_k_num * tile_n_num + 1))
                                lut_kernel = LutKernel("Lut_Kernel")
                                lut_kernel.construct([current_result_ten], [lut_out_tensor], {})
                            store_l2_tensor = lut_out_tensor.clone(strides=self.gen_buffer_stride(current_result_ten))
                        else:
                            lut_kernel = None
                            store_l2_tensor = current_result_ten.clone(strides=self.gen_buffer_stride(current_result_ten))
                        all_lut_kernels.append(lut_kernel)
                    store_kernel = KlWDMA("store")
                    store_kernel.construct([store_l2_tensor], self.tensor_out_list)
                    store_kernels.append(store_kernel)
                else:
                    store_kernels.append(None)
            
            all_load_kernels.append(load_kernels)
            all_broadcast_kernels.append(broadcast_kernels)
            all_copy_kernels.append(copy_kernels)
            all_tensor_kernels.append(tensor_kernels)
            all_add_kernels.append(add_kernels)
            all_store_kernels.append(store_kernels)
            
            if pingpong:
                pass
                # if n_idx == 0:
                #     head_job._fn(self.set_kernel_barrier(load_kernels[0], wbarrier=[11, 13], sbarrier=[0], head_id=6, inter_sbarrier=[13]))
                #     head_job._fn(self.set_kernel_barrier(broadcast_kernels[0], wbarrier=[0], sbarrier=[2], inter_wbarrier=[13], head_id=6, inter_sbarrier=[15]))
                #     head_job2._fn(self.set_kernel_barrier(copy_kernels[0], wbarrier=[2], inter_wbarrier=[15], sbarrier=[11, 12]))
                # else:
                #     mid_job._fn(self.set_kernel_barrier(load_kernels[0], wbarrier=[11, 13], sbarrier=[0], head_id=6, inter_sbarrier=[13]))
                #     mid_job._fn(self.set_kernel_barrier(broadcast_kernels[0], wbarrier=[0], sbarrier=[2], inter_wbarrier=[13], head_id=6, inter_sbarrier=[15]))
                #     mid_job._fn(self.set_kernel_barrier(copy_kernels[0], wbarrier=[2], inter_wbarrier=[15], sbarrier=[11, 12]))
                
                # mid_job._fn(self.set_kernel_barrier(load_kernels[1], wbarrier=[4, 15], sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                # mid_job._fn(self.set_kernel_barrier(tensor_kernels[0], wbarrier=[6], sbarrier=[8]))
                # mid_job._fn(self.set_kernel_barrier(broadcast_kernels[1], wbarrier=[1], sbarrier=[3], head_id=6, inter_sbarrier=[15],
                #                                 inter_wbarrier=[13]))
                # mid_job._fn(self.set_kernel_barrier(copy_kernels[1], wbarrier=[3], inter_wbarrier=[15], sbarrier=[7, 5, 13]))
                # for idx in range(1, tile_k_num - 1):
                #     mid_job._fn(
                #         self.set_kernel_barrier(load_kernels[idx + 1],
                #                                 wbarrier=[4 + idx % 2, 8 + (idx + 1) % 2],
                #                                 sbarrier=[0 + (idx + 1) % 2],
                #                                 head_id=6,
                #                                 inter_sbarrier=[13]))
                #     mid_job._fn(self.set_kernel_barrier(tensor_kernels[idx], wbarrier=[6 + idx % 2], sbarrier=[10 + idx % 2]))
                #     mid_job._fn(
                #         self.set_kernel_barrier(broadcast_kernels[idx + 1],
                #                                 wbarrier=[0 + (idx + 1) % 2],
                #                                 sbarrier=[2 + (idx + 1) % 2],
                #                                 head_id=6,
                #                                 inter_sbarrier=[15],
                #                                 inter_wbarrier=[13]))
                #     mid_job._fn(
                #         self.set_kernel_barrier(copy_kernels[idx + 1],
                #                                 wbarrier=[2 + (idx + 1) % 2],
                #                                 inter_wbarrier=[15],
                #                                 sbarrier=[4 + (idx + 1) % 2, 6 + (idx + 1) % 2]))
                #     mid_job._fn(self.set_kernel_barrier(add_kernels[idx], wbarrier=[10 + idx % 2], sbarrier=[8 + idx % 2]))
                # if n_idx == tile_n_num - 1:
                #     tail_job._fn(self.set_kernel_barrier(tensor_kernels[-1], wbarrier=[6 + (tile_k_num - 1) % 2], sbarrier=[10 + (tile_k_num - 1) % 2]))
                #     tail_job._fn(self.set_kernel_barrier(add_kernels[-1], wbarrier=[10 + (tile_k_num - 1) % 2], sbarrier=[8 + (tile_k_num - 1) % 2, 15]))
                #     if lut_kernel:
                #         tail_job._fn(self.set_kernel_barrier(lut_kernel, wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=[10]))
                #         tail_job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[10], sbarrier=[14]))
                #     else:
                #         tail_job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=[14]))
                # else:
                #     mid_job._fn(self.set_kernel_barrier(tensor_kernels[-1], wbarrier=[6 + (tile_k_num - 1) % 2], sbarrier=[10 + (tile_k_num - 1) % 2]))
                #     mid_job._fn(self.set_kernel_barrier(add_kernels[-1], wbarrier=[10 + (tile_k_num - 1) % 2], sbarrier=[8 + (tile_k_num - 1) % 2, 15]))
                #     if lut_kernel:
                #         mid_job._fn(self.set_kernel_barrier(lut_kernel, wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=[10]))
                #         mid_job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[10], sbarrier=self.sbarrier))
                #     else:
                #         mid_job._fn(self.set_kernel_barrier(store_kernels[-1], wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=self.sbarrier))
            else:
                if n_idx == 0:
                    head_job._fn(self.set_kernel_barrier(load_kernel, wbarrier=[11, 13], sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                    head_job._fn(self.set_kernel_barrier(broadcast_kernel, wbarrier=[1], sbarrier=[2], inter_wbarrier=[13], head_id=6,
                                                    inter_sbarrier=[15]))
                    head_job2._fn(self.set_kernel_barrier(copy_kernel, wbarrier=[2], inter_wbarrier=[15], sbarrier=[11, 12]))
                if n_idx == tile_n_num - 1:
                    tail_job._fn(self.set_kernel_barrier(tensor_kernel, wbarrier=[12, 14], sbarrier=[4]))
                    if "act_fn" in self.attrs and 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                        tail_job2._fn(self.set_kernel_barrier(k1_lut_kernel, wbarrier=[4], sbarrier=[5]))
                        tail_job2._fn(self.set_kernel_barrier(store_kernel, wbarrier=[5], sbarrier=[13, 14]))
                    else:
                        tail_job2._fn(self.set_kernel_barrier(store_kernel, wbarrier=[4], sbarrier=[13, 14]))
                    if n_idx == 0:
                        mid_job.scalar_wait(False, [11, 12, 13, 14])
                        mid_job.scalar_set([11, 12, 13, 14])
                else:
                    mid_job._fn(self.set_kernel_barrier(tensor_kernel, wbarrier=[12, 14], sbarrier=[4]))
                    mid_job.scalar_wait(False, [11, 13])
                    if "act_fn" in self.attrs and 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                        mid_job._fn(self.set_kernel_barrier(k1_lut_kernel, wbarrier=[4], sbarrier=[5]))
                        mid_job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[5], sbarrier=[13, 14]))
                    else:
                        mid_job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[4], sbarrier=[13, 14]))
                    mid_job.scalar_wait(False, [13, 14])
                    mid_job.scalar_set([11, 12, 13, 14])
        

        if pingpong:
            head_job._fn(self.set_kernel_barrier(all_load_kernels[0][0], wbarrier=[11, 13], sbarrier=[0], head_id=6, inter_sbarrier=[13]))
            head_job._fn(self.set_kernel_barrier(all_broadcast_kernels[0][0], wbarrier=[0], sbarrier=[2], inter_wbarrier=[13], head_id=6, inter_sbarrier=[15]))
            head_job2._fn(self.set_kernel_barrier(all_copy_kernels[0][0], wbarrier=[2], inter_wbarrier=[15], sbarrier=[11, 12]))
        
            for idx in range(tile_k_num * tile_n_num - 1):
                n_idx = idx // tile_k_num
                k_idx = idx % tile_k_num
                next_n_idx = (idx + 1) // tile_k_num
                next_k_idx = (idx + 1) % tile_k_num
                mid_job._fn(self.set_kernel_barrier(all_load_kernels[next_n_idx][next_k_idx], wbarrier=[11, 13], sbarrier=[0], head_id=6, inter_sbarrier=[13]))
                mid_job._fn(self.set_kernel_barrier(all_broadcast_kernels[next_n_idx][next_k_idx], wbarrier=[0], sbarrier=[2], inter_wbarrier=[13], head_id=6, inter_sbarrier=[15]))
                mid_job._fn(self.set_kernel_barrier(all_tensor_kernels[n_idx][k_idx], wbarrier=[12, 14], sbarrier=[8]))
                mid_job._fn(self.set_kernel_barrier(all_copy_kernels[next_n_idx][next_k_idx], wbarrier=[2], inter_wbarrier=[15], sbarrier=[11, 12]))
                if k_idx == 0:
                    mid_job.scalar_wait(False, [8])
                    mid_job.scalar_set([13, 14])
                elif k_idx == tile_k_num - 1:
                    mid_job._fn(self.set_kernel_barrier(all_add_kernels[n_idx][k_idx], wbarrier=[8], sbarrier=[9]))
                    if all_lut_kernels[n_idx]:
                        mid_job._fn(self.set_kernel_barrier(all_lut_kernels[n_idx], wbarrier=[9], sbarrier=[10]))
                        mid_job._fn(self.set_kernel_barrier(all_store_kernels[n_idx][k_idx], wbarrier=[10], sbarrier=[13, 14]))
                    else:
                        mid_job._fn(self.set_kernel_barrier(all_store_kernels[n_idx][k_idx], wbarrier=[9], sbarrier=[13, 14]))
                else:
                    mid_job._fn(self.set_kernel_barrier(all_add_kernels[n_idx][k_idx], wbarrier=[8], sbarrier=[13, 14]))

            tail_job._fn(self.set_kernel_barrier(all_tensor_kernels[-1][-1], wbarrier=[12, 14], sbarrier=[8]))
            tail_job2._fn(self.set_kernel_barrier(all_add_kernels[-1][-1], wbarrier=[8], sbarrier=[9]))
            if all_lut_kernels[-1]:
                tail_job2._fn(self.set_kernel_barrier(all_lut_kernels[-1], wbarrier=[9], sbarrier=[10]))
                tail_job2._fn(self.set_kernel_barrier(all_store_kernels[-1][-1], wbarrier=[10], sbarrier=[13, 14]))
            else:
                tail_job2._fn(self.set_kernel_barrier(all_store_kernels[-1][-1], wbarrier=[9], sbarrier=[13, 14]))
        return [head_job, head_job2], mid_job, [tail_job, tail_job2]

    def gen_const_tensor(self, consts, n_idx, k_idx):
        tile_n_num, tile_k_num, nh, kh, nl, kl = self.tensor_in_list[1].shape
        con_list = []
        for con in consts:
            offset = n_idx * con.size // tile_n_num + k_idx * con.size // tile_k_num // tile_n_num
            shape = list(con.shape)[2:]
            this_con = con.clone(name=con.name + f"_nidx_{n_idx}_kidx_{n_idx}", addr=con.addr + offset, shape=shape)
            con_list.append(this_con)
        return con_list

    def set_kernel_barrier(self, kernel: SHKernel, sbarrier=None, wbarrier=None, inter_sbarrier=None, inter_wbarrier=None, head_id=None):
        if sbarrier:
            kernel.set_sbarrier(sbarrier)
        if wbarrier:
            kernel.set_wbarrier(wbarrier)
        if head_id:
            kernel.set_head_addr_id(head_id)
        if inter_sbarrier:
            kernel.set_inter_sbarrier(inter_sbarrier)
            assert head_id is not None
        if inter_wbarrier:
            kernel.set_inter_wbarrier(inter_wbarrier)
        return kernel

    def gen_buffer_stride(self, tensor: SHTensor):
        if tensor.core_map.tile_num == L2.CORE_NUM:
            stride = [[L2.CORE_NUM, tensor.size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        elif tensor.core_map.tile_num == 1:
            stride = None
        else:
            assert False
        return stride


class L2BufferManager():

    def __init__(self, pingpong=False) -> None:
        self.tensor_in_addr = [L2.L2_ADDR]
        self.store_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 1)]
        if pingpong:
            self.tensor_in_addr.append(L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2))
            self.store_addr.append(L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2 - 1))
            self.tensor_out_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2 - 2), L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 2)]

    def get_tensor_in_addr(self, pingpong):
        pingpong = pingpong % 2
        if isinstance(pingpong, Expr):
            return self.tensor_in_addr[0] + pingpong * L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2)
        else:
            return self.tensor_in_addr[pingpong]

    def get_tensor_out_addr(self, pingpong):
        pingpong = pingpong % 2
        if isinstance(pingpong, Expr):
            return self.tensor_out_addr[0] + pingpong * L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2)
        else:
            return self.tensor_out_addr[pingpong]

    def get_sotre_addr(self, pingpong):
        pingpong = pingpong % 2
        if isinstance(pingpong, Expr):
            return self.store_addr[0] - pingpong * L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2)
        else:
            return self.store_addr[pingpong]
