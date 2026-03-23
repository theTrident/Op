import copy
from AGOPS.utility import bracket_expr, L2, SHJob, SHType, Var, EngineName, Expr, ParallelDataMap, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, GemmKernel, KlWDMA, KlTDMA, AddKernel, LutKernel, MulKernel, KlWDMA, SigmoidKernel
from AGOPS.operator_compiler.task.tensor.gemm.full_collect_gemm_op import FullCollectGemmTask, FullCollectGemmElemTask, L2BufferManager


class FullCollectMlpFusedGemmTask(FullCollectGemmTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        if "use_lut" in self.attrs and not self.attrs["use_lut"]: 
            #lut_tensor = self.each_tile_in_list[-1]
            load_lut_kernel = None
        else:
            lut_tensor = self.each_tile_in_list.pop(-1)
        # lut_tensor = self.each_tile_in_list.pop(-1)
            lut_tensor = lut_tensor.clone(tile_map=None)
            lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
            load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
            load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
            ## TODO code gen add saclar wait barrier
            load_lut_kernel.set_sbarrier([14])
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
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.each_tile_out_list[0], EngineName.wdma, 0, tile_m_len, tile_n_len // 2,
                                                                   tile_n_num)
        elem_task = FullCollectMlpFusedGemmElemTask(name=self.name + f"elem_task",
                                                    tensor_in_list=[elem_in_tensor] + self.each_tile_in_list[1:],
                                                    tensor_out_list=[elem_out_tensor],
                                                    attrs=self.attrs,
                                                    sbarrier=[14],
                                                    wbarrier=[14])

        odd_in_tensor = self.gen_odd_tensor(self.each_tile_in_list[0], in_addr_generator, m_odd_len, each_tile_k_len)
        odd_out_tensor = self.gen_odd_tensor(self.each_tile_out_list[0], out_addr_generator, m_odd_len, tile_n_len // 2)
        odd_task = FullCollectMlpFusedGemmElemTask(name=self.name + "odd_task",
                                                   tensor_in_list=[odd_in_tensor] + self.each_tile_in_list[1:],
                                                   tensor_out_list=[odd_out_tensor],
                                                   attrs=self.attrs,
                                                   sbarrier=[14],
                                                   wbarrier=[14])
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if load_lut_kernel:
            job._fn(load_lut_kernel)
        else:
            job.scalar_set([14])
        job.set_inter_barrier_semaphore(13, tile_num - 1)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if isinstance(m_odd_len, Expr):
            i = Var("i", dtype=SHType.int32)
            with job._if(m_loop_times > 0):
                with job._for(i, 0, i < m_loop_times, 1, gen_modify=False):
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
        job.scalar_wait(False, [14])
        job.set_inter_barrier_semaphore(13, 1)
        job.scalar_set(self.sbarrier)
        return job


class FullCollectMlpFusedGemmElemTask(FullCollectGemmElemTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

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
            for k_idx in range(tile_k_num):
                in_buffer_tensor = self.tensor_in_list[0].clone(
                    name="in_buffer_tensor",
                    addr=l2_manager.get_tensor_out_addr(k_idx) if pingpong else l2_manager.get_sotre_addr(k_idx),
                    loc=BufferType.L2,
                    strides=[[L2.CORE_NUM, self.tensor_in_list[0].size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1],
                             [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]],
                    addr_generator=None)
                load_kernel = KlRDMA("load_kernel")
                load_kernel.construct([self.tensor_in_list[0]], [in_buffer_tensor])
                load_kernels.append(load_kernel)

                broadcast_dst_tensor = in_buffer_tensor.clone(name="broadcast_dst_tensor",
                                                              loc=BufferType.NOC_L2,
                                                              inter_addr_id=6,
                                                              addr=l2_manager.get_tensor_in_addr(k_idx) + lid * in_buffer_tensor.size // L2.CORE_NUM)
                broadcast_kernel = KlWDMA("broadcast_tdma_kernel")
                broadcast_kernel.construct([in_buffer_tensor], [broadcast_dst_tensor])
                broadcast_kernels.append(broadcast_kernel)

                copy_buffer_tensor = in_buffer_tensor.clone(addr=l2_manager.get_tensor_in_addr(k_idx) + lid * in_buffer_tensor.size // L2.CORE_NUM)
                copy_kernel = KlTDMA("copy_dlt_kernel")
                copy_kernel.construct([in_buffer_tensor], [copy_buffer_tensor])
                copy_kernels.append(copy_kernel)

                _, m, k16 = self.tensor_in_list[0].shape
                l2_in_tensor = self.tensor_in_list[0].clone(name="l2_in_tensor",
                                                            shape=(kh, m, k16),
                                                            addr=l2_manager.get_tensor_in_addr(k_idx),
                                                            loc=BufferType.L2,
                                                            core_map=ParallelDataMap(-2, 4, [i for i in range(4)]),
                                                            addr_generator=None)
                out_buffer_addr = l2_manager.get_sotre_addr(k_idx) if k_idx == 0 else l2_manager.get_tensor_out_addr(k_idx)
                l2_out_tensor = self.tensor_out_list[0].clone(shape=(nh, m, nl),
                                                              name="l2_out_tensor",
                                                              loc=BufferType.L2,
                                                              addr=out_buffer_addr,
                                                              core_map=ParallelDataMap(-2, 4, [i for i in range(4)]),
                                                              addr_generator=None,
                                                              strides=None)
                tensor_kernel = GemmKernel("gemm_compute")
                # if "bias" in self.attrs and self.attrs['bias'] and k_idx > 0:
                #     del self.attrs['bias']
                tensor_kernel.construct([l2_in_tensor] + self.gen_const_tensor(self.tensor_in_list[1:], n_idx, k_idx), [l2_out_tensor], self.attrs)
                tensor_kernels.append(tensor_kernel)
                if "bias" in self.attrs and self.attrs["bias"]:
                    self.attrs = copy.deepcopy(self.attrs) 
                    self.attrs["bias"] = False

                if k_idx > 0:
                    last_result_ten = l2_out_tensor.clone(name="last_result", addr=l2_manager.get_sotre_addr(k_idx - 1))
                    current_result_ten = l2_out_tensor.clone(name="current_result", addr=l2_manager.get_sotre_addr(k_idx))
                    add_kernel = AddKernel("add_compute")
                    add_kernel.construct([last_result_ten, l2_out_tensor], [current_result_ten])
                    add_kernels.append(add_kernel)
                else:
                    current_result_ten = l2_out_tensor
                    add_kernels.append(None)

            lut_in_tensor = current_result_ten.clone(shape=self.tensor_out_list[0].shape)
            lut_out_tensor = lut_in_tensor.clone(addr=l2_manager.get_tensor_in_addr(0) if pingpong else l2_manager.get_lut_out_addr(0))
            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                scalar = current_result_ten.clone(scalar=-1)
                lut_kernel = SigmoidKernel('Swish_Kernel')
                lut_kernel.construct([lut_in_tensor, scalar], [lut_out_tensor], {'act_fn': 'swish'})
            else:
                lut_kernel = LutKernel("Swish_Kernel")
                lut_kernel.construct([lut_in_tensor], [lut_out_tensor], {})

            mul_in_tensor1 = current_result_ten.clone(shape=self.tensor_out_list[0].shape,
                                                      addr=bracket_expr(current_result_ten.addr +
                                                                        self.tensor_out_list[0].size // self.tensor_out_list[0].core_map.tile_num),
                                                      strides=None)
            mul_out_tensor = lut_out_tensor.clone(addr=l2_manager.get_tensor_in_addr(1) if pingpong else l2_manager.get_vector_out_addr(0),
                                                  strides=None)
            mul_kernel = MulKernel("Mul_Kernel")
            mul_kernel.construct([mul_in_tensor1, lut_out_tensor], [mul_out_tensor], {})

            store_buffer_tensor = mul_out_tensor.clone(strides=[[L2.CORE_NUM, lut_out_tensor.size // L2.DMA_UNITS //
                                                                 L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]])
            store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
            store_kernel.construct([store_buffer_tensor], self.tensor_out_list)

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
                job._fn(self.set_kernel_barrier(lut_kernel, wbarrier=[8, 9, 4 + (tile_k_num - 1) % 2], sbarrier=[12]))
                job._fn(self.set_kernel_barrier(mul_kernel, wbarrier=[12], sbarrier=[13]))
                job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[13], sbarrier=self.sbarrier))

            else:
                if n_idx == 0:
                    job._fn(self.set_kernel_barrier(load_kernel, wbarrier=self.wbarrier, sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                    job._fn(self.set_kernel_barrier(broadcast_kernel, wbarrier=[1], sbarrier=[2], inter_wbarrier=[13], head_id=6,
                                                    inter_sbarrier=[15]))
                    job._fn(self.set_kernel_barrier(copy_kernel, wbarrier=[2], inter_wbarrier=[15], sbarrier=[3]))
                job._fn(self.set_kernel_barrier(tensor_kernel, wbarrier=[3] if n_idx == 0 else self.wbarrier, sbarrier=[4]))
                job._fn(self.set_kernel_barrier(lut_kernel, wbarrier=[4], sbarrier=[12]))
                job._fn(self.set_kernel_barrier(mul_kernel, wbarrier=[12], sbarrier=[13]))
                job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[13], sbarrier=self.sbarrier))

        return job


class L2BufferManager():

    def __init__(self, pingpong=False) -> None:
        self.tensor_in_addr = [L2.L2_ADDR]
        self.store_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 1)]
        if pingpong:
            self.tensor_in_addr.append(L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2))
            self.store_addr.append(L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2 - 1))
            self.tensor_out_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM // 2 - 2), L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 2)]
        else:
            self.vector_out_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 3)]
            self.lut_out_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 2)]

    def get_tensor_in_addr(self, pingpong):
        pingpong = pingpong % 2
        return self.tensor_in_addr[pingpong]

    def get_tensor_out_addr(self, pingpong):
        pingpong = pingpong % 2
        return self.tensor_out_addr[pingpong]

    def get_sotre_addr(self, pingpong):
        pingpong = pingpong % 2
        return self.store_addr[pingpong]

    def get_lut_out_addr(self, pingpong):
        assert pingpong == 0
        return self.lut_out_addr[pingpong]

    def get_vector_out_addr(self, pingpong):
        assert pingpong == 0
        return self.vector_out_addr[pingpong]
