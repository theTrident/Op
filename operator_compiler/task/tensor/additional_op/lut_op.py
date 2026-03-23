from AGOPS.operator_compiler.base import SHTask, SHKernel
from typing import List
from AGOPS.utility import SHTensor, L2, Expr, ParallelDataMap, AddrGenerator, SHJob, SHType, Var, EngineName, BufferType
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, LutKernel
from AGOPS.operator_compiler.task.tensor.tensor_base import reduce_tile_map


class LutTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.param_check()
        self.preprocess()

    def preprocess(self):
        ## reduce tile map
        self.each_tile_in_list: List[SHTensor] = reduce_tile_map(self.tensor_in_list)
        self.each_tile_out_list: List[SHTensor] = reduce_tile_map(self.tensor_out_list)
        ## flatten
        self.each_tile_in_list[0].shape = (self.each_tile_in_list[0].num,)
        self.each_tile_out_list[0].shape = (self.each_tile_out_list[0].num,)

    def lower(self):
        lut_tensor = self.each_tile_in_list.pop(-1)
        lut_tensor = lut_tensor.clone(tile_map=None)
        lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
        load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
        load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
        load_lut_kernel.set_sbarrier(self.sbarrier)

        buffer_size = L2.L2_GROUP_SIZE * L2.CORE_NUM * L2.L2_GROUP_NUM // 4
        loop_times = self.each_tile_in_list[0].size // buffer_size
        odd_size = self.each_tile_in_list[0].size % buffer_size
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.each_tile_in_list[0], EngineName.rdma, 0, buffer_size)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.each_tile_out_list[0], EngineName.wdma, 0, buffer_size)
        odd_in_tensor = self.gen_odd_tensor(self.each_tile_in_list[0], in_addr_generator, odd_size)
        odd_out_tensor = self.gen_odd_tensor(self.each_tile_out_list[0], out_addr_generator, odd_size)
        odd_in_buffer_tensor = self.gen_buffer_tensor(odd_in_tensor, addr=L2.L2_ADDR)
        odd_out_buffer_tensor = self.gen_buffer_tensor(odd_out_tensor, addr=L2.L2_ADDR + 2 * L2.L2_GROUP_SIZE)

        elem_in_buffer_tensor = self.gen_buffer_tensor(elem_in_tensor, addr=L2.L2_ADDR)
        elem_out_buffer_tensor = self.gen_buffer_tensor(elem_out_tensor, addr=L2.L2_ADDR + 2 * L2.L2_GROUP_SIZE)
        elem_load_kernel = KlRDMA("load_feature_tcm_to_l2")
        elem_load_kernel.construct([elem_in_tensor], [elem_in_buffer_tensor])

        elem_lut_kernel = LutKernel("lut_compute")
        elem_lut_kernel.construct([elem_in_buffer_tensor], [elem_out_buffer_tensor], self.attrs)

        elem_store_kenel = KlWDMA("store_output_from_l2_to_tcm")
        elem_store_kenel.construct([elem_out_buffer_tensor], [elem_out_tensor])

        odd_load_kernel = KlRDMA("load_feature_tcm_to_l2")
        odd_load_kernel.construct([odd_in_tensor], [odd_in_buffer_tensor])

        odd_lut_kernel = LutKernel("lut_compute")
        odd_lut_kernel.construct([odd_in_buffer_tensor], [odd_out_buffer_tensor], self.attrs)

        odd_store_kenel = KlWDMA("store_output_from_l2_to_tcm")
        odd_store_kenel.construct([odd_out_buffer_tensor], [odd_out_tensor])

        # TODO double buffer
        job = SHJob()
        if self.vars_address is not None:
            var_dict = self.search_vars()
            job.loading_variable(var_dict, self.vars_address)

        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        job._fn(load_lut_kernel)
        i = Var("i", dtype=SHType.int32)
        with job._for(i, 0, i < loop_times, 1):
            job._fn(self.set_kernel_barrier(elem_load_kernel, wbarrier=self.sbarrier, sbarrier=[1]))
            job._fn(self.set_kernel_barrier(elem_lut_kernel, wbarrier=[1], sbarrier=[2]))
            job._fn(self.set_kernel_barrier(elem_store_kenel, wbarrier=[2], sbarrier=self.sbarrier))
        if odd_size != 0 and (not isinstance(odd_size, Expr)):
            job._fn(self.set_kernel_barrier(odd_load_kernel, wbarrier=self.sbarrier, sbarrier=[1]))
            job._fn(self.set_kernel_barrier(odd_lut_kernel, wbarrier=[1], sbarrier=[2]))
            job._fn(self.set_kernel_barrier(odd_store_kenel, wbarrier=[2], sbarrier=self.sbarrier))
        if isinstance(odd_size, Expr):
            with job._if(odd_size > 0):
                job._fn(self.set_kernel_barrier(odd_load_kernel, wbarrier=self.sbarrier, sbarrier=[1]))
                job._fn(self.set_kernel_barrier(odd_lut_kernel, wbarrier=[1], sbarrier=[2]))
                job._fn(self.set_kernel_barrier(odd_store_kenel, wbarrier=[2], sbarrier=self.sbarrier))
        return job

    def gen_elem_tensor(self, tensor: SHTensor, addr_generator_engine, addr_generator_id, tensor_size):
        addr_length = [65535]
        addr_stride = [tensor_size]
        addr_generator = AddrGenerator(addr_generator_engine, addr_generator_id, tensor.addr, first_flag=1, length=addr_length, stride=addr_stride)
        core_map = ParallelDataMap(0, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        elem_tensor = tensor.clone(name=tensor.name + '_elem',
                                   shape=(tensor_size // L2.DLT_UNITS // L2.DLT_UNITS // tensor.ele_bytes, L2.DLT_UNITS, L2.DLT_UNITS),
                                   addr=0,
                                   addr_generator=addr_generator,
                                   strides=None,
                                   core_map=core_map)
        return elem_tensor, addr_generator

    def gen_odd_tensor(self, tensor, addr_generator, odd_size):
        kh = odd_size // L2.DLT_UNITS // L2.DLT_UNITS // tensor.ele_bytes
        if isinstance(kh, int) and kh == 0:
            kh = 1
        core_map = ParallelDataMap(0, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        odd_tensor = tensor.clone(name=tensor.name + '_odd',
                                  shape=(kh, L2.DLT_UNITS, L2.DLT_UNITS),
                                  addr=0,
                                  addr_generator=addr_generator,
                                  strides=None,
                                  core_map=core_map)
        return odd_tensor

    def gen_buffer_tensor(self, tensor: SHTensor, addr):
        ## TODO single core ...
        stride = [[L2.CORE_NUM, tensor.size//L2.DMA_UNITS//L2.CORE_NUM, 1, 1], \
                [L2.CORE_STRIDE//L2.DMA_UNITS, 1, 0 ,0]]
        return tensor.clone(name=tensor.name + "_buffer", addr=addr, strides=stride, loc=BufferType.L2, addr_generator=None)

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

    def param_check(self):
        self.tensor_in_list[0].shape == self.tensor_out_list[0].shape
