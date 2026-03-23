from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import L2, AddrGenerator, EngineName, SHJob, BufferType, ParallelDataMap, Var, SHType
from AGOPS.utility.data import floor
from AGOPS.operator_compiler.kernel import KlRDMA, KlTDMA, KlWDMA, MulKernel, MulsKernel
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import L2BufferManager
import copy


class DropoutTask1(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def lower(self):
        self.tile_split()
        job = SHJob()
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            job.loading_variable(original_vars_list, self.vars_address)
        job.scalar_wait(False, self.wbarrier)

        t1_l2 = self.tensor_in_list[0].clone(name='t1_tile', loc=BufferType.L2, addr=0)
        size = t1_l2.size
        strides = [[L2.CORE_NUM, size // 4 // L2.DMA_UNITS, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        t2_l2 = self.tensor_in_list[0].clone(name='t1_tile', loc=BufferType.L2, addr=0, strides=strides)

        mask_kernel = KlTDMA('generate_mask')
        mask_kernel.construct([t1_l2], [copy.deepcopy(t2_l2)], {'dropout': self.attrs['dropout_prob']})
        mask_kernel.set_core_id([i for i in range(L2.CORE_NUM)])
        mask_kernel.set_sbarrier([0])
        mask_kernel.set_wbarrier([])
        job._fn(mask_kernel)

        out_ten = self.tensor_out_list[0].clone()
        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t2_l2)], [out_ten], {})
        k_store_data.set_wbarrier([0])
        k_store_data.set_sbarrier([1])
        job._fn(k_store_data)

        job.scalar_wait(False, [1])

        job.scalar_set(self.sbarrier)

        return job


class DropoutTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.job = SHJob()

    def alloc_l2(self):
        self.l2_space = [i * 2 * L2.L2_GROUP_SIZE for i in range(4)]

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def gen_tiling(self):
        in_shape = self.tensor_in_list[0].shape[1:]
        lenth = 1
        for s in in_shape:
            lenth *= s
        shape = tuple([lenth])
        self.tiling_shape = shape
        group_num = L2.L2_GROUP_NUM // 3
        mem_for_use = group_num * L2.L2_GROUP_SIZE
        unit = mem_for_use // self.tensor_in_list[0].ele_bytes
        print(f"dropout mem_for_use: {mem_for_use} ele_bytes: {self.tensor_in_list[0].ele_bytes} unit: {unit}", flush=True)
        tiling_unit = floor(unit, 16, align_enable=True)
        var = shape[-1]
        return tiling_unit, var

    def gen_addr_generator(self, var, base_num, in_or_out: bool = True):
        length = [(var + base_num - 1) // base_num, 1]
        if in_or_out:
            stride = [base_num * self.tensor_in_list[0].ele_bytes, 0]
            addr_generator = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, length, stride)
        else:
            stride = [base_num * self.tensor_out_list[0].ele_bytes, 0]
            addr_generator = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, length, stride)
        return addr_generator

    def gen_dropout_kernel(self, tiling_shape, rdma_addr_generator, wdma_addr_generator):
        # load
        load_i_tcm = L2BufferManager().gen_tcm_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=0, addr_generator=rdma_addr_generator, strides=None)
        core_map = ParallelDataMap(0, 1, [0])
        load_o_l2 = L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=self.l2_space[0], strides=None, core_map=core_map)
        load = KlRDMA('load_input')
        load.construct([load_i_tcm], [load_o_l2], {})
        load.set_sbarrier([1])
        load.set_wbarrier([0])
        self.job._fn(load)
        # compute  out = mask * in * (1 / (1 - dropout_prob))
        # gen mask
        mask_i_l2 = L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=self.l2_space[1], strides=None, core_map=core_map)
        mask_o_l2 = L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=self.l2_space[2], strides=None, core_map=core_map)
        mask_kernel = KlTDMA('generate_mask')
        mask_kernel.construct([mask_i_l2], [copy.deepcopy(mask_o_l2)], {'dropout': (1.0 - self.attrs['dropout_prob'])})
        mask_kernel.set_core_id([i for i in range(L2.CORE_NUM)])
        mask_kernel.set_sbarrier([2])
        mask_kernel.set_wbarrier([1])
        self.job._fn(mask_kernel)
        # mul
        mul_o_l2 =  L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=self.l2_space[1], strides=None, core_map=core_map)
        mul_kernel = MulKernel("Mul_Kernel")
        mul_kernel.construct([copy.deepcopy(load_o_l2), copy.deepcopy(mask_o_l2)], [copy.deepcopy(mul_o_l2)], {})
        mul_kernel.set_sbarrier([3])
        mul_kernel.set_wbarrier([2])
        self.job._fn(mul_kernel)
        # muls
        scale_i_l2 = L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=tiling_shape, addr=self.l2_space[0], strides=None, core_map=core_map)
        muls_o_l2 =  L2BufferManager().gen_l2_tensor(self.tensor_out_list[0], '', shape=tiling_shape, addr=self.l2_space[2], strides=None, core_map=core_map)
        scale = scale_i_l2.clone(scalar=1.0 / (1.0 - self.attrs['dropout_prob']))
        muls_kernel = MulsKernel('grad_l2_scale')
        muls_kernel.construct([copy.deepcopy(mul_o_l2), scale], [copy.deepcopy(muls_o_l2)], {})
        muls_kernel.set_wbarrier([3])
        muls_kernel.set_sbarrier([4])
        self.job._fn(muls_kernel)
        # store
        store_o_tcm = L2BufferManager().gen_tcm_tensor(self.tensor_out_list[0], '', shape=tiling_shape, addr=0, addr_generator=wdma_addr_generator, strides=None)
        store_kernel = KlWDMA('store')
        store_kernel.construct([copy.deepcopy(muls_o_l2)], [store_o_tcm], {})
        store_kernel.set_sbarrier([0])
        store_kernel.set_wbarrier([4])
        self.job._fn(store_kernel)

    def lower(self):
        self.tile_split()
        self.alloc_l2()
        
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            self.job.loading_variable(original_vars_list, self.vars_address)
        self.job.scalar_wait(False, self.wbarrier)
        tiling_unit, var = self.gen_tiling()
        i = Var('i', dtype=SHType.int32)
        self.job.scalar_set([0])

        rdma_addr_generator = self.gen_addr_generator(var, tiling_unit)
        wdma_addr_generator = self.gen_addr_generator(var, tiling_unit, False)
        self.job.set_addr_generator(rdma_addr_generator)
        self.job.set_addr_generator(wdma_addr_generator)

        print(f"dropout var: {var}, tiling_unit: {tiling_unit}", flush=True)

        with self.job._for(i, 0, i < var // tiling_unit, 1):
            tiling_shape = (1, tiling_unit)
            self.gen_dropout_kernel(tiling_shape, rdma_addr_generator, wdma_addr_generator)
        with self.job._if(var % tiling_unit != 0):
            remain_shape = (1, var % tiling_unit)
            self.gen_dropout_kernel(remain_shape, rdma_addr_generator, wdma_addr_generator)

        self.job.scalar_wait(False, [0])

        self.job.scalar_set(self.sbarrier)

        return self.job