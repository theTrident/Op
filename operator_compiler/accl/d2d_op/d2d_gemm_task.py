import copy
from AGOPS.operator_compiler.base import SHTask, SHKernel
from AGOPS.utility import SHTensor, L2, AddrGenerator, SHJob, SHType, Var, EngineName, Expr, ParallelDataMap, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, GemmKernel, KlWDMA, KlTDMA, AddKernel
from typing import List


def reduce_tile_map(tensors):
    each_tile_tensors = []
    for ten in tensors:
        shape = list(ten.shape)
        tile_num = shape.pop(0)
        each_ten = ten.clone(name=ten.name + '_each_tile', shape=tuple(shape), tile_map=None)
        each_tile_tensors.append(each_ten)
    return each_tile_tensors


class DieToDieGemmTask(SHTask):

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

        if "act_fn" in self.attrs:
            lut_tensor = self.each_tile_in_list.pop(-1)
            lut_tensor = lut_tensor.clone(tile_map=None)
            lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
            load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
            load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
            load_lut_kernel.set_sbarrier([14])
        else:
            load_lut_kernel = None

        tile_num, tile_n_num, tile_k_num, tile_n_len, _, _, _ = self.tensor_in_list[1].shape
        assert tile_k_num == 1  ## TODO tile k

        kh, m, kl = self.each_tile_in_list[0].shape
        tile_m_len = 64
        m_loop_times = m // tile_m_len
        m_odd_len = m % tile_m_len
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.each_tile_in_list[0],
                                                                 EngineName.rdma,
                                                                 0,
                                                                 tile_m_len,
                                                                 kh,
                                                                 tile_k_num,
                                                                 tile_nh_num=tile_n_num)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.each_tile_out_list[0], EngineName.wdma, 0, tile_m_len, tile_n_len, tile_n_num)
        elem_task = DieToDieGemmElemTask(name=self.name + f"elem_task",
                                         tensor_in_list=[elem_in_tensor] + self.each_tile_in_list[1:],
                                         tensor_out_list=[elem_out_tensor],
                                         attrs=self.attrs,
                                         sbarrier=[14],
                                         wbarrier=[14],
                                         tile_num=tile_num)

        odd_in_tensor = self.gen_odd_tensor(self.each_tile_in_list[0], in_addr_generator, m_odd_len, kh)
        odd_out_tensor = self.gen_odd_tensor(self.each_tile_out_list[0], out_addr_generator, m_odd_len, tile_n_len)
        odd_task = DieToDieGemmElemTask(name=self.name + "odd_task",
                                        tensor_in_list=[odd_in_tensor] + self.each_tile_in_list[1:],
                                        tensor_out_list=[odd_out_tensor],
                                        attrs=self.attrs,
                                        sbarrier=[14],
                                        wbarrier=[14],
                                        tile_num=tile_num)

        lid = Var("lid", SHType.int32)
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        communication_cfg_task = self.gen_communication_cfg(self.attrs["server_chip_die_info"], tile_num)
        job._job(communication_cfg_task)
        d2d_start_lock_task = self.d2d_fetch_en(lid, tile_num, 9)
        job._job(d2d_start_lock_task)
        if load_lut_kernel:
            job._fn(load_lut_kernel)
        else:
            job.scalar_set([14, 10, 11])
        with job._if(lid < tile_num):
            job.set_inter_barrier_semaphore(13, tile_num - 1)
        with job._if(lid == tile_num):
            job.set_inter_barrier_semaphore(13, tile_num)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if isinstance(m_odd_len, Expr):
            i = Var("i", dtype=SHType.int32)
            with job._if(m_loop_times > 0):
                with job._for(i, 0, i < m_loop_times, 1, gen_modify=False):
                    pre_elem_job, elem_job, last_elem_job = elem_task.lower()
                    job._job(pre_elem_job)
                    with job._if(i > 0):
                        job._job(last_elem_job)
                    job._job(elem_job)
            with job._if(m_odd_len > 0):
                pre_odd_job, odd_job, last_odd_job = odd_task.lower()
                job._job(pre_odd_job)
                with job._if(m_loop_times > 0):
                    job._job(last_elem_job)
                job._job(odd_job)
                job._job(last_odd_job)
            with job._else():
                job._job(last_elem_job)
        elif isinstance(m_odd_len, int):
            for i in range(m_loop_times):
                pre_elem_job, elem_job, last_elem_job = elem_task.lower()
                job._job(pre_elem_job)
                if (i > 0):
                    job._job(last_elem_job)
                job._job(elem_job)
            if m_odd_len > 0:
                pre_odd_job, odd_job, last_odd_job = odd_task.lower()
                job._job(pre_odd_job)
                if (m_loop_times > 0):
                    job._job(last_elem_job)
                job._job(odd_job)
                job._job(last_odd_job)
            else:
                job._job(last_elem_job)
        else:
            assert False
        job.scalar_wait(False, [14, 10, 11])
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

    def gen_communication_cfg(self, chip_die_info, tile_num):
        sever_num, chip_num, die_num = chip_die_info
        assert sever_num == 1
        job = SHJob()
        if chip_num > 1:
            assert die_num == 1
            assert chip_num == 2, "unsupport chip num > 2"
            job._fn(f"SET_ADDR_ID(9, 0xf1);\n")
            job._fn(f"SET_ADDR_ID(10, ring_map[{tile_num}]);\n")
            job.set_cross_die([9])
            job.set_broad_info([tile_num], tile_num)
        if die_num > 1:
            assert chip_num == 1
            assert die_num == 2, "unsupport die num > 2"
            job._fn(f"SET_ADDR_ID(9, 0x38);\n")
            job._fn(f"SET_ADDR_ID(10, ring_map[{tile_num}]);\n")
            job.set_cross_die([9])
            job.set_broad_info([tile_num, tile_num + 1], tile_num)
        return job

    def d2d_fetch_en(self, lid, center_tile, communication_id):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(communication_id)
            job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(1, 0);\n")
        return job


class DieToDieGemmElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, tile_num):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier)
        self.tile_num = tile_num
        assert self.sbarrier == self.wbarrier
        sever_num, chip_num, die_num = self.attrs["server_chip_die_info"]
        if chip_num > 1:
            assert die_num == 1
            self.mode = "c2c"
        elif die_num > 1:
            self.mode = "d2d"
        else:
            assert False

    def lower(self):
        tile_n_num, tile_k_num, nh, kh, nl, kl = self.tensor_in_list[1].shape
        assert tile_k_num == 1
        l2_manager = L2BufferManager()
        lid = Var("lid", SHType.int32)
        job = SHJob()
        for n_idx in range(tile_n_num):
            in_buffer_tensor = self.tensor_in_list[0].clone(name="in_buffer_tensor",
                                                            addr=l2_manager.get_tensor_out_addr(),
                                                            loc=BufferType.L2,
                                                            strides=self.gen_buffer_stride(self.tensor_in_list[0]),
                                                            addr_generator=None)
            load_kernel = KlRDMA("load_kernel")
            load_kernel.construct([self.tensor_in_list[0]], [in_buffer_tensor])

            broadcast_dst_tensor = in_buffer_tensor.clone(name="broadcast_dst_tensor",
                                                          loc=BufferType.NOC_L2,
                                                          inter_addr_id=6,
                                                          addr=l2_manager.get_tensor_in_addr() +
                                                          lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
            broadcast_kernel = KlWDMA("broadcast_tdma_kernel")
            broadcast_kernel.construct([in_buffer_tensor], [broadcast_dst_tensor])

            copy_buffer_tensor = in_buffer_tensor.clone(addr=l2_manager.get_tensor_in_addr() +
                                                        lid * in_buffer_tensor.size // in_buffer_tensor.core_map.tile_num)
            copy_kernel = KlTDMA("copy_dlt_kernel")
            copy_kernel.construct([in_buffer_tensor], [copy_buffer_tensor])

            _, m, k16 = self.tensor_in_list[0].shape
            l2_in_tensor = self.tensor_in_list[0].clone(name="l2_in_tensor",
                                                        shape=(kh, m, k16),
                                                        addr=l2_manager.get_tensor_in_addr(),
                                                        loc=BufferType.L2,
                                                        addr_generator=None)
            l2_out_tensor = self.tensor_out_list[0].clone(name="l2_out_tensor",
                                                          loc=BufferType.L2,
                                                          addr=l2_manager.get_tensor_out_addr(),
                                                          addr_generator=None,
                                                          strides=None)
            tensor_kernel = GemmKernel("gemm_compute")
            attrs = copy.deepcopy(self.attrs)
            if tile_k_num == 1 and "act_fn" in self.attrs:
                attrs["lut_cal_en"] = True
            tensor_kernel.construct([l2_in_tensor] + self.gen_const_tensor(self.tensor_in_list[1:], n_idx, 0), [l2_out_tensor], attrs)

            send_l2_tensor = l2_out_tensor.clone(strides=self.gen_buffer_stride(l2_out_tensor))
            d2d_tile_tensor = send_l2_tensor.clone(name="d2d_tile_tensor",
                                                   loc=BufferType.NOC_L2,
                                                   inter_addr_id=10,
                                                   addr=0 + lid * send_l2_tensor.size // send_l2_tensor.core_map.tile_num)
            send_wdma_kernel = KlWDMA("send_wdma_kernel")
            send_wdma_kernel.construct([send_l2_tensor], [d2d_tile_tensor])

            _, m, _ = d2d_tile_tensor.shape
            cur_die_tensor = send_l2_tensor.clone(
                name="cur_die_tensor",
                shape=(self.tile_num * nh, m, nl),
                addr=0,
                strides=None,
            )
            cur_die_tensor.strides = self.gen_buffer_stride(cur_die_tensor)
            to_next_die_tensor = cur_die_tensor.clone(name="to_next_die_tensor",
                                                      addr=0 + L2.L2_GROUP_SIZE * 2,
                                                      inter_addr_id=9,
                                                      loc=BufferType.NOC_L2)
            d2d_wdma_kernel = KlWDMA('write_data_to_other_die')
            d2d_wdma_kernel.construct([cur_die_tensor], [to_next_die_tensor], {})
            if self.mode == "c2c":
                d2d_wdma_kernel.set_axi_burst_mode(1)

            last_die_tensor = to_next_die_tensor.clone(name="last_die_tensor", inter_addr_id=0, loc=BufferType.L2)
            dies_result_tensor = last_die_tensor.clone(name="dies_result_tensor", addr=0 + L2.L2_GROUP_SIZE * 4)
            two_die_add_kernel = AddKernel("two_die_add_kernel")
            two_die_add_kernel.construct([cur_die_tensor.clone(strides=None), last_die_tensor.clone(strides=None)],
                                         [dies_result_tensor.clone(strides=None)], {})

            d2d_tile_result_tensor = d2d_tile_tensor.clone(name="d2d_tile_result_tensor",
                                                           loc=BufferType.NOC_L2,
                                                           inter_addr_id=10,
                                                           addr=0 + L2.L2_GROUP_SIZE * 4 +
                                                           lid * d2d_tile_tensor.size // d2d_tile_tensor.core_map.tile_num)

            cur_tile_result_tensor = d2d_tile_result_tensor.clone(name="cur_tile_result_tensor",
                                                                  loc=BufferType.L2,
                                                                  inter_addr_id=0,
                                                                  addr=l2_manager.get_sotre_addr())
            receive_rdma_kernel1 = KlRDMA("receive_rdma_kernel")
            receive_rdma_kernel1.construct([d2d_tile_result_tensor], [cur_tile_result_tensor], {})
            receive_rdma_kernel2 = KlRDMA("receive_rdma_kernel")
            receive_rdma_kernel2.construct([d2d_tile_result_tensor], [cur_tile_result_tensor], {})

            store_kernel = KlWDMA("store")
            store_kernel.construct([cur_tile_result_tensor], self.tensor_out_list)

            if n_idx == 0:
                pre_job = SHJob()
                with pre_job._if(lid < self.tile_num):
                    pre_job._fn(self.set_kernel_barrier(load_kernel, wbarrier=[10], sbarrier=[1], head_id=6, inter_sbarrier=[13]))
                    pre_job._fn(
                        self.set_kernel_barrier(broadcast_kernel, wbarrier=[1], sbarrier=[2], inter_wbarrier=[13], head_id=6, inter_sbarrier=[15]))
                    pre_job._fn(self.set_kernel_barrier(copy_kernel, wbarrier=[2], inter_wbarrier=[15], sbarrier=[3]))

            with job._if(lid < self.tile_num):
                if n_idx > 0:
                    with job._if(lid == self.tile_num - 1):
                        job._fn(
                            self.set_kernel_barrier(receive_rdma_kernel1,
                                                    wbarrier=self.sbarrier,
                                                    inter_wbarrier=[12],
                                                    sbarrier=[6, 11],
                                                    head_id=6,
                                                    inter_sbarrier=[11]))
                    with job._else():
                        job._fn(self.set_kernel_barrier(receive_rdma_kernel2, wbarrier=self.sbarrier, inter_wbarrier=[11], sbarrier=[6, 11]))
                    job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[6], sbarrier=self.sbarrier))
                job._fn(self.set_kernel_barrier(tensor_kernel, wbarrier=[3] if n_idx == 0 else [10], sbarrier=[4]))
                job._fn(self.set_kernel_barrier(send_wdma_kernel, wbarrier=[4, 11], sbarrier=[10], head_id=10, inter_sbarrier=[13]))

            with job._elif(lid == self.tile_num):
                job.scalar_wait(True, [13])
                if self.mode == "d2d":
                    job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
                    job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
                job.set_scalar_addr_id(9)
                job.scalar_set_dnoc_inter_barrier([7])
                job._fn(
                    self.set_kernel_barrier(d2d_wdma_kernel,
                                            wbarrier=self.wbarrier,
                                            sbarrier=[5, 13],
                                            inter_wbarrier=[7],
                                            head_id=9,
                                            inter_sbarrier=[9]))
                job.scalar_wait(False, [13])
                if self.mode == "d2d":
                    job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
                job._fn(
                    self.set_kernel_barrier(two_die_add_kernel,
                                            wbarrier=[5],
                                            sbarrier=self.sbarrier,
                                            inter_wbarrier=[9],
                                            head_id=15,
                                            inter_sbarrier=[12]))

            if n_idx == tile_n_num - 1:
                last_job = SHJob()
                with last_job._if(lid < self.tile_num):
                    with last_job._if(lid == self.tile_num - 1):
                        last_job._fn(
                            self.set_kernel_barrier(receive_rdma_kernel1,
                                                    wbarrier=self.sbarrier,
                                                    inter_wbarrier=[12],
                                                    sbarrier=[6, 11],
                                                    head_id=6,
                                                    inter_sbarrier=[11]))
                    with last_job._else():
                        last_job._fn(self.set_kernel_barrier(receive_rdma_kernel2, wbarrier=self.sbarrier, inter_wbarrier=[11], sbarrier=[6, 11]))
                    last_job._fn(self.set_kernel_barrier(store_kernel, wbarrier=[6], sbarrier=self.sbarrier))

        return pre_job, job, last_job

    def gen_buffer_stride(self, tensor: SHTensor):
        if tensor.core_map.tile_num == L2.CORE_NUM:
            stride = [[L2.CORE_NUM, tensor.size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        elif tensor.core_map.tile_num == 1:
            stride = None
        else:
            assert False
        return stride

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
        return copy.deepcopy(kernel)


class L2BufferManager():

    def __init__(self, pingpong=False) -> None:
        self.tensor_in_addr = [L2.L2_ADDR]
        self.tensor_out_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 2)]
        self.store_addr = [L2.L2_ADDR + L2.L2_GROUP_SIZE * (L2.L2_GROUP_NUM - 1)]
        assert pingpong == False

    def get_tensor_in_addr(self, pingpong=0):
        pingpong = pingpong % 2
        return self.tensor_in_addr[pingpong]

    def get_tensor_out_addr(self, pingpong=0):
        pingpong = pingpong % 2
        return self.tensor_out_addr[pingpong]

    def get_sotre_addr(self, pingpong=0):
        pingpong = pingpong % 2
        return self.store_addr[pingpong]
