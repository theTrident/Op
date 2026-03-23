from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import ParallelDataMap, SHTensor, L2, AddrGenerator, SHJob, SHType, Var, EngineName, Expr, BufferType
from AGOPS.operator_compiler.kernel import SyncKernel, KlRDMA, KlWDMA, GemmKernel, AddKernel
from typing import List
from AGOPS.operator_compiler.task.tensor.backward_op.schedule import L2BufferManager
import copy


def reduce_tile_map(tensors):
    each_tile_tensors = []
    for ten in tensors:
        shape = list(ten.shape)
        tile_num = shape.pop(0)
        each_ten = ten.clone(name=ten.name + '_each_tile', shape=tuple(shape), tile_map=None)
        each_tile_tensors.append(each_ten)
    return each_tile_tensors


class DGemmTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.preprocess()

    def preprocess(self):
        ## reduce tile map
        self.each_tile_in_list = reduce_tile_map(self.tensor_in_list)
        self.each_tile_out_list = reduce_tile_map(self.tensor_out_list)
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
        self.attrs["tmp_addr"] = self.each_tile_out_list[1].addr

    def lower(self):
        l2_manager = L2BufferManager()
        tile_tk_len, tk_loop_times = self.gen_tile_tk_len(l2_manager.const_buffer_size())
        tile_m_len, m_loop_times, odd_m_len = self.gen_tile_m_len(l2_manager.tensor_buffer_size(), tile_tk_len)
        elem_feature, in_addr_generator = self.gen_feature_slice_tensor(tile_m_len, m_loop_times=m_loop_times + 1 if odd_m_len > 0 else m_loop_times)
        if odd_m_len > 0:
            odd_feature, _ = self.gen_feature_slice_tensor(odd_m_len, in_addr_generator)
        elem_mid_out, out_addr_generator = self.gen_out_slice_tensor(tile_m_len,
                                                                     tile_tk_len,
                                                                     m_loop_times=m_loop_times + 1 if odd_m_len > 0 else m_loop_times,
                                                                     out_addr=self.attrs["tmp_addr"])
        if odd_m_len > 0:
            odd_mid_out, _ = self.gen_out_slice_tensor(odd_m_len, tile_tk_len, out_addr_generator)
        weight_slice, wt_addr_generator = self.gen_weight_slice_tensor(tile_tk_len)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(wt_addr_generator)
        job.set_addr_generator(out_addr_generator)
        i = Var("i", dtype=SHType.int32)
        j = Var("j", dtype=SHType.int32)
        with job._for(i, 0, i < tk_loop_times, 1):
            weight_buffer_tensor = self.gen_weight_buffer_tensor(weight_slice, l2_manager.const_buffer_addr())
            load_wt_kernel = KlRDMA("load_weight_tcm_to_l2")
            load_wt_kernel.construct([weight_slice], [weight_buffer_tensor])
            load_wt_kernel.set_sbarrier([3])
            job._fn(load_wt_kernel)
            with job._for(j, 0, j < m_loop_times, 1):
                elem_in_buffer_tensor = self.gen_buffer_tensor(elem_feature, l2_manager.tensor_in_buffer_addr())
                load_kernel = KlRDMA("load_input_tcm_to_l2")
                load_kernel.construct([elem_feature], [elem_in_buffer_tensor])
                load_kernel.set_wbarrier([3])
                load_kernel.set_sbarrier([1])
                job._fn(load_kernel)

                elem_out_buffer_tensor = self.gen_buffer_tensor(elem_mid_out, l2_manager.tensor_out_buffer_addr())
                gemm_attrs = copy.deepcopy(self.attrs)
                gemm_attrs["swap_weight_mode"] = 1
                gemm_kernel = GemmKernel("gemm_compute")
                gemm_kernel.construct([elem_in_buffer_tensor, weight_buffer_tensor.clone(addr_generator=None)],
                                      [elem_out_buffer_tensor.clone(strides=None)], gemm_attrs)
                gemm_kernel.set_wbarrier([1])
                gemm_kernel.set_sbarrier([2])
                job._fn(gemm_kernel)

                store_kernel = KlWDMA("store_mid_out_l2_to_tcm")
                store_kernel.construct([elem_out_buffer_tensor], [elem_mid_out])
                store_kernel.set_wbarrier([2])
                store_kernel.set_sbarrier([3])
                job._fn(store_kernel)
            if odd_m_len > 0:
                odd_in_buffer_tensor = self.gen_buffer_tensor(odd_feature, l2_manager.tensor_in_buffer_addr())
                odd_load_kernel = KlRDMA("load_odd_input_tcm_to_l2")
                odd_load_kernel.construct([odd_feature], [odd_in_buffer_tensor])
                odd_load_kernel.set_wbarrier([3])
                odd_load_kernel.set_sbarrier([1])
                job._fn(odd_load_kernel)

                odd_out_buffer_tensor = self.gen_buffer_tensor(odd_mid_out, l2_manager.tensor_out_buffer_addr())
                odd_gemm_kernel = GemmKernel("odd_gemm_compute")
                odd_gemm_kernel.construct([odd_in_buffer_tensor, weight_buffer_tensor.clone(addr_generator=None)],
                                          [odd_out_buffer_tensor.clone(strides=None)], gemm_attrs)
                odd_gemm_kernel.set_wbarrier([1])
                odd_gemm_kernel.set_sbarrier([2])
                job._fn(odd_gemm_kernel)

                odd_store_kernel = KlWDMA("store_odd_mid_out_l2_to_tcm")
                odd_store_kernel.construct([odd_out_buffer_tensor], [odd_mid_out])
                odd_store_kernel.set_wbarrier([2])
                odd_store_kernel.set_sbarrier([3])
                job._fn(odd_store_kernel)
            job.scalar_wait(False, [3])

        mid_out_tensor = self.gen_mid_out_tcm_tensor(self.attrs["tmp_addr"])
        tile_reduce_sum_and_broadcast = TileReduceSumAndBroadcast("tile_reduce_sum_and_broadcast", [mid_out_tensor], self.tensor_out_list, None,
                                                                  self.sbarrier, [])
        job._job(tile_reduce_sum_and_broadcast.lower())
        return job

    def gen_tile_tk_len(self, l2_size):
        tn, tk, nh, kh, n16, k16 = self.tensor_in_list[1].shape
        max_tile_tk = l2_size // (nh * kh * n16 * k16 * self.tensor_in_list[1].ele_bytes)
        while (tk % max_tile_tk) != 0:
            max_tile_tk -= 1
        tk_loop_times = tk // max_tile_tk
        return max_tile_tk, tk_loop_times

    def gen_tile_m_len(self, l2_size, tile_tk_len):
        t, nh, m, n16 = self.tensor_in_list[0].shape
        _, kh, _, k16 = self.tensor_out_list[0].shape
        tile_m_len = min(l2_size // (nh * n16 * 2), l2_size // (kh * k16 * tile_tk_len * 4))
        tile_m_len = tile_m_len // 16 * 16
        m_loop_times = m // tile_m_len
        odd_m_len = m % tile_m_len
        return tile_m_len, m_loop_times, odd_m_len

    def gen_feature_slice_tensor(self, tile_m_len, addr_generator=None, m_loop_times=0):
        nh, m, n16 = self.each_tile_in_list[0].shape
        ele_bytes = self.each_tile_in_list[0].ele_bytes
        if addr_generator is None:
            addr_length = [m_loop_times, 65535]
            addr_stride = [tile_m_len * n16 * ele_bytes, 0]
            addr_generator = AddrGenerator(EngineName.rdma, 0, self.each_tile_in_list[0].addr, first_flag=1, length=addr_length, stride=addr_stride)
        ten_in_tensor = self.each_tile_in_list[0].clone(name=self.each_tile_in_list[0].name + '_slice',
                                                        shape=(nh, tile_m_len, n16),
                                                        addr=0,
                                                        addr_generator=addr_generator,
                                                        strides=[[tile_m_len * n16 * ele_bytes // L2.DMA_UNITS, nh, 1, 1],
                                                                 [1, m * n16 * ele_bytes // L2.DMA_UNITS, 0, 0]])
        return ten_in_tensor, addr_generator

    def gen_weight_slice_tensor(self, tile_tk_len):
        weight = self.each_tile_in_list[1]
        tk, nh, kh, n16, k16 = weight.shape
        addr_length = [65535]
        addr_stride = [tile_tk_len * nh * kh * n16 * k16 * self.each_tile_in_list[1].ele_bytes]
        addr_generator = AddrGenerator(EngineName.rdma, 1, self.each_tile_in_list[1].addr, first_flag=1, length=addr_length, stride=addr_stride)
        weight_slice = self.each_tile_in_list[1].clone(name=weight.name + '_slice',
                                                       shape=(tile_tk_len, nh, kh, n16, k16),
                                                       addr=0,
                                                       addr_generator=addr_generator)
        return weight_slice, addr_generator

    def gen_out_slice_tensor(self, tile_m_len, tile_tk_len, addr_generator=None, m_loop_times=0, out_addr=0):
        out = self.each_tile_out_list[0]
        kh, m, k16, = out.shape
        if addr_generator is None:
            addr_length = [m_loop_times, 65535]
            addr_stride = [tile_m_len * k16 * 4, tile_tk_len * kh * m * k16 * 4]
            addr_generator = AddrGenerator(EngineName.wdma, 0, out_addr, first_flag=1, length=addr_length, stride=addr_stride)
        out_slice_tensor = self.each_tile_out_list[0].clone(name=out.name + '_slice_mid_result',
                                                            dtype=SHType.fp32,
                                                            shape=(tile_tk_len * kh, tile_m_len, k16),
                                                            addr=0,
                                                            addr_generator=addr_generator,
                                                            strides=[[tile_m_len * k16 * 4 // L2.DMA_UNITS, tile_tk_len * kh, 1, 1],
                                                                     [1, m * k16 * 4 // L2.DMA_UNITS, 0, 0]])
        return out_slice_tensor, addr_generator

    def gen_weight_buffer_tensor(self, slice_weight: SHTensor, buffer_addr):
        tile_k, nh, kh, n16, k16 = slice_weight.shape
        assert slice_weight.ele_bytes == 2 and n16 == k16 == 16
        strides = [[4, kh, nh, tile_k], [L2.CORE_STRIDE // L2.DMA_UNITS, nh, 1, nh * kh]]
        weight_buffer_tensor = slice_weight.clone(name=slice_weight.name + '_buffer',
                                                  addr=buffer_addr,
                                                  loc=BufferType.L2,
                                                  strides=strides,
                                                  shape=(tile_k * kh, nh, n16, k16))
        return weight_buffer_tensor

    def gen_buffer_tensor(self, tensor: SHTensor, buffer_addr):
        strides = [[L2.CORE_NUM, tensor.size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        return tensor.clone(name=tensor.name + '_buffer', addr=buffer_addr, loc=BufferType.L2, strides=strides)

    def gen_mid_out_tcm_tensor(self, addr):
        t, kh, m, k16 = self.tensor_out_list[0].shape
        mid_out_tensor = self.tensor_out_list[0].clone(name=self.tensor_out_list[0].name + '_mid_res',
                                                       shape=(t, t, kh, m, k16),
                                                       addr=addr,
                                                       dtype=SHType.fp32)
        return mid_out_tensor

    def param_check(self):
        tn, tk, nh, kh, n16, k16 = self.tensor_in_list[1].shape
        assert tn == tk, "fine tuning do not support group k !"


class TileReduceSumAndBroadcast(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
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
        # buffer_info
        self.buffer_size = L2.L2_GROUP_NUM // 3 * L2.L2_GROUP_SIZE * L2.CORE_NUM
        self.pretile_data_addr = 0
        self.curtile_data_addr = self.buffer_size // L2.CORE_NUM
        self.mid_res_data_addr = self.buffer_size // L2.CORE_NUM * 2

    def lower(self):
        tile_m_len, loop_times, odd_m_len = self.gen_tile_m_len()
        tile_num = list(self.tensor_in_list[0].shape)[0]
        lid = Var('lid', dtype=SHType.int32)
        k = Var("k", dtype=SHType.int32)
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        sync_kernel = SyncKernel(f'sync_kernel_from_{self.wbarrier}_to_{self.sbarrier}')
        sync_kernel.construct([], [], {})
        sync_kernel.set_sbarrier(self.sbarrier)
        job._fn(sync_kernel)
        for i in range(loop_times):
            init_in_slice_tensor = self.gen_input_slice_tensor(tile_m_len, i * tile_m_len, (1) % tile_num)
            mid_res_tensor = self.gen_buffer_tensor(init_in_slice_tensor, self.mid_res_data_addr)
            init_load_kernel = KlRDMA("init_load_first_data_to_mid_result_buffer")
            init_load_kernel.construct([init_in_slice_tensor], [mid_res_tensor])
            init_load_kernel.set_wbarrier(self.sbarrier)
            init_load_kernel.set_sbarrier([4, 7])
            init_load_kernel.set_head_addr_id(1)
            init_load_kernel.set_inter_sbarrier([4])
            job._fn(init_load_kernel)
            with job._for(k, 0, k < tile_num - 2, 1):
                pre_tile_tensor = self.gen_buffer_tensor(init_in_slice_tensor, self.pretile_data_addr)
                noc_kernel = KlWDMA("write_mid_result_to_pretile")
                noc_kernel.construct([mid_res_tensor], [pre_tile_tensor.clone(inter_addr_id=-1, loc=BufferType.NOC_L2)])
                noc_kernel.set_wbarrier([7])
                noc_kernel.set_inter_wbarrier([4])
                noc_kernel.set_sbarrier([8])
                noc_kernel.set_head_addr_id(-1)
                noc_kernel.set_inter_sbarrier([5])
                job._fn(noc_kernel)
                in_slice_tensor = self.gen_input_slice_tensor(tile_m_len, i * tile_m_len, (2 + k) % tile_num)
                curtile_in_tensor = self.gen_buffer_tensor(in_slice_tensor, self.curtile_data_addr)
                load_kernel = KlRDMA("load_data_to_curtile_buffer")
                load_kernel.construct([in_slice_tensor], [curtile_in_tensor])
                load_kernel.set_wbarrier([4])
                load_kernel.set_sbarrier([5])
                job._fn(load_kernel)
                add_kernel = AddKernel("add_compute")
                add_kernel.construct([pre_tile_tensor.clone(strides=None), curtile_in_tensor.clone(strides=None)],
                                     [mid_res_tensor.clone(strides=None)])
                add_kernel.set_wbarrier([5, 8])
                add_kernel.set_inter_wbarrier([5])
                add_kernel.set_sbarrier([4, 7])
                add_kernel.set_head_addr_id(1)
                add_kernel.set_inter_sbarrier([4])
                job._fn(add_kernel)

            pre_tile_tensor = self.gen_buffer_tensor(in_slice_tensor, self.pretile_data_addr)
            noc_kernel = KlWDMA("write_mid_result_to_pretile")
            noc_kernel.construct([mid_res_tensor], [pre_tile_tensor.clone(inter_addr_id=-1, loc=BufferType.NOC_L2)])
            noc_kernel.set_wbarrier([7])
            noc_kernel.set_inter_wbarrier([4])
            noc_kernel.set_sbarrier([8])
            noc_kernel.set_head_addr_id(-1)
            noc_kernel.set_inter_sbarrier([5])
            job._fn(noc_kernel)
            in_slice_tensor = self.gen_input_slice_tensor(tile_m_len, i * tile_m_len, 0)
            curtile_in_tensor = self.gen_buffer_tensor(in_slice_tensor, self.curtile_data_addr)
            load_kernel = KlRDMA("load_data_to_curtile_buffer")
            load_kernel.construct([in_slice_tensor], [curtile_in_tensor])
            load_kernel.set_wbarrier([4])
            load_kernel.set_sbarrier([5])
            job._fn(load_kernel)
            last_mid_res_tensor = mid_res_tensor.clone(dtype=self.tensor_out_list[0].dtype)
            last_add_kernel = AddKernel("add_compute")
            last_add_kernel.construct(
                [pre_tile_tensor.clone(strides=None), curtile_in_tensor.clone(strides=None)], [last_mid_res_tensor.clone(strides=None)])
            last_add_kernel.set_wbarrier([5, 8])
            last_add_kernel.set_inter_wbarrier([5])
            last_add_kernel.set_sbarrier([6])
            job._fn(last_add_kernel)
            out_slice_tensor = self.gen_output_slcie_tensor(tile_m_len, i * tile_m_len)
            store_kernel = KlWDMA("store_result_l2_to_tcm")
            store_kernel.construct([last_mid_res_tensor], [out_slice_tensor])
            store_kernel.set_wbarrier([6])
            store_kernel.set_sbarrier(self.sbarrier)
            job._fn(store_kernel)
        if odd_m_len > 0:
            init_in_slice_tensor = self.gen_input_slice_tensor(odd_m_len, loop_times * tile_m_len, (1) % tile_num)
            mid_res_tensor = self.gen_buffer_tensor(init_in_slice_tensor, self.mid_res_data_addr)
            init_load_kernel = KlRDMA("init_load_first_data_to_mid_result_buffer")
            init_load_kernel.construct([init_in_slice_tensor], [mid_res_tensor])
            init_load_kernel.set_wbarrier(self.sbarrier)
            init_load_kernel.set_sbarrier([4, 7])
            init_load_kernel.set_head_addr_id(1)
            init_load_kernel.set_inter_sbarrier([4])
            job._fn(init_load_kernel)
            with job._for(k, 0, k < tile_num - 2, 1):
                pre_tile_tensor = self.gen_buffer_tensor(init_in_slice_tensor, self.pretile_data_addr)
                noc_kernel = KlWDMA("write_mid_result_to_pretile")
                noc_kernel.construct([mid_res_tensor], [pre_tile_tensor.clone(inter_addr_id=-1, loc=BufferType.NOC_L2)])
                noc_kernel.set_wbarrier([7])
                noc_kernel.set_inter_wbarrier([4])
                noc_kernel.set_sbarrier([8])
                noc_kernel.set_head_addr_id(-1)
                noc_kernel.set_inter_sbarrier([5])
                job._fn(noc_kernel)
                in_slice_tensor = self.gen_input_slice_tensor(odd_m_len, loop_times * tile_m_len, (2 + k) % tile_num)
                curtile_in_tensor = self.gen_buffer_tensor(in_slice_tensor, self.curtile_data_addr)
                load_kernel = KlRDMA("load_data_to_curtile_buffer")
                load_kernel.construct([in_slice_tensor], [curtile_in_tensor])
                load_kernel.set_wbarrier([4])
                load_kernel.set_sbarrier([5])
                job._fn(load_kernel)
                add_kernel = AddKernel("add_compute")
                add_kernel.construct([pre_tile_tensor.clone(strides=None), curtile_in_tensor.clone(strides=None)],
                                     [mid_res_tensor.clone(strides=None)])
                add_kernel.set_wbarrier([5, 8])
                add_kernel.set_inter_wbarrier([5])
                add_kernel.set_sbarrier([4, 7])
                add_kernel.set_head_addr_id(1)
                add_kernel.set_inter_sbarrier([4])
                job._fn(add_kernel)

            noc_kernel = KlWDMA("write_mid_result_to_pretile")
            noc_kernel.construct([mid_res_tensor], [pre_tile_tensor.clone(inter_addr_id=-1, loc=BufferType.NOC_L2)])
            noc_kernel.set_wbarrier([7])
            noc_kernel.set_inter_wbarrier([4])
            noc_kernel.set_sbarrier([8])
            noc_kernel.set_head_addr_id(-1)
            noc_kernel.set_inter_sbarrier([5])
            job._fn(noc_kernel)
            in_slice_tensor = self.gen_input_slice_tensor(odd_m_len, loop_times * tile_m_len, 0)
            load_kernel = KlRDMA("load_data_to_curtile_buffer")
            load_kernel.construct([in_slice_tensor], [curtile_in_tensor])
            load_kernel.set_wbarrier([4])
            load_kernel.set_sbarrier([5])
            job._fn(load_kernel)
            out_slice_tensor = self.gen_output_slcie_tensor(odd_m_len, loop_times * tile_m_len)
            last_mid_res_tensor = self.gen_buffer_tensor(out_slice_tensor, self.mid_res_data_addr)
            last_add_kernel = AddKernel("add_compute")
            last_add_kernel.construct(
                [pre_tile_tensor.clone(strides=None), curtile_in_tensor.clone(strides=None)], [last_mid_res_tensor.clone(strides=None)])
            last_add_kernel.set_wbarrier([5, 8])
            last_add_kernel.set_inter_wbarrier([5])
            last_add_kernel.set_sbarrier([6])
            job._fn(last_add_kernel)
            store_kernel = KlWDMA("store_result_l2_to_tcm")
            store_kernel.construct([last_mid_res_tensor], [out_slice_tensor])
            store_kernel.set_wbarrier([6])
            store_kernel.set_sbarrier(self.sbarrier)
            job._fn(store_kernel)

        return job

    def gen_tile_m_len(self):
        tile_k, kh, m, k16 = self.each_tile_in_list[0].shape
        tile_m_len = self.buffer_size // (kh * k16 * self.each_tile_in_list[0].ele_bytes)
        tile_m_len = tile_m_len // 16 * 16
        assert tile_m_len > 0
        loop_times = m // tile_m_len
        odd_m_len = m % tile_m_len
        return tile_m_len, loop_times, odd_m_len

    def gen_input_slice_tensor(self, tile_m_len, m_idx, tk_idx):
        tile_k, kh, m, k16 = self.each_tile_in_list[0].shape
        addr = self.each_tile_in_list[0].addr + m_idx * k16 * self.each_tile_in_list[0].ele_bytes + self.each_tile_in_list[0].size // tile_k * tk_idx
        return self.each_tile_in_list[0].clone(name=self.each_tile_in_list[0].name + '_slcie',
                                               shape=(kh, tile_m_len, k16),
                                               addr=addr,
                                               strides=[[tile_m_len * k16 * self.each_tile_in_list[0].ele_bytes // L2.DMA_UNITS, kh, 1, 1],
                                                        [1, m * k16 * self.each_tile_in_list[0].ele_bytes // L2.DMA_UNITS, 0, 0]])

    def gen_output_slcie_tensor(self, tile_m_len, m_idx):
        kh, m, k16 = self.each_tile_out_list[0].shape
        addr = self.each_tile_out_list[0].addr + m_idx * k16 * self.each_tile_out_list[0].ele_bytes
        return self.each_tile_out_list[0].clone(name=self.each_tile_out_list[0].name + '_slcie',
                                                shape=(kh, tile_m_len, k16),
                                                addr=addr,
                                                strides=[[tile_m_len * k16 * self.each_tile_out_list[0].ele_bytes // L2.DMA_UNITS, kh, 1, 1],
                                                         [1, m * k16 * self.each_tile_out_list[0].ele_bytes // L2.DMA_UNITS, 0, 0]])

    def gen_buffer_tensor(self, tensor: SHTensor, buffer_addr):
        strides = [[L2.CORE_NUM, tensor.size // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        return tensor.clone(name=tensor.name + '_buffer', addr=buffer_addr, loc=BufferType.L2, strides=strides)
