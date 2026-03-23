from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import L2, SHJob, BufferType, AddrGenerator, EngineName, SHType, Var
from AGOPS.operator_compiler.kernel import KlTDMA, KlWDMA
import copy


class FillTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def get_addr_generator(self, input_or_output):
        len0 = 65535
        len1 = 1
        str0 = L2.CORE_NUM * 65536
        str1 = 0
        if input_or_output:
            engine_name = EngineName.rdma
            addr = self.tensor_in_list[0].addr
        else:
            engine_name = EngineName.wdma
            addr = self.tensor_out_list[0].addr
        res = AddrGenerator(engine_name, 0, addr, 1, [len0, len1], [str0, str1])
        return res

    def core_lower(self, tiling_unit, job: SHJob):
        m = L2.CORE_NUM
        n = tiling_unit // 2 // L2.CORE_NUM
        t1_l2 = self.tensor_in_list[0].clone(name='t1_tile', loc=BufferType.L2, addr=0, shape=(m, n))
        tdma_strides = [[L2.CORE_NUM, tiling_unit // L2.CORE_NUM // L2.DMA_UNITS, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        t2_l2 = self.tensor_in_list[0].clone(name='t1_tile', loc=BufferType.L2, addr=0, shape=(m, n), strides=tdma_strides)

        wdma_strides = [[L2.CORE_NUM, tiling_unit // L2.CORE_NUM // L2.DMA_UNITS, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        t3_l2 = self.tensor_in_list[0].clone(name='t1_tile', loc=BufferType.L2, addr=0, shape=(m, n), strides=wdma_strides)

        mask_kernel = KlTDMA('empty')
        mask_kernel.construct([t1_l2], [copy.deepcopy(t2_l2)], {
            'valid_length': 16,
            'left_index': 0,
            'right_index': n,
            'imm_value': self.attrs['imm_value']
        })
        mask_kernel.set_core_id([i for i in range(L2.CORE_NUM)])
        mask_kernel.set_sbarrier([1])
        mask_kernel.set_wbarrier([0])
        job._fn(mask_kernel)

        out_ten = self.tensor_out_list[0].clone(shape=(m, n), addr=0, addr_generator=self.get_addr_generator(1))
        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t3_l2)], [out_ten], {})
        k_store_data.set_wbarrier([1])
        k_store_data.set_sbarrier([0])
        job._fn(k_store_data)

    def lower(self):
        self.tile_split()
        job = SHJob()
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            unique_vars_list = []
            '''remove redundant variable'''
            [unique_vars_list.append(item) for item in original_vars_list if item not in unique_vars_list]
            job.loading_variable(unique_vars_list, self.vars_address)
        job.scalar_wait(False, self.wbarrier)

        tcm_in = self.tensor_in_list[0].clone()
        total_size = tcm_in.size
        tiling_unit = L2.CORE_NUM * 65536
        i = Var('i', dtype=SHType.int32)

        job.set_addr_generator(self.get_addr_generator(0))
        job.set_addr_generator(self.get_addr_generator(1))
        if isinstance(total_size, Var):
            with job._for(i, 0, i < (total_size // tiling_unit), 1):
                self.core_lower(tiling_unit, job)

            with job._if(total_size % tiling_unit != 0):
                self.core_lower((total_size % tiling_unit), job)
        else:
            job.scalar_set([0])
            if total_size >= tiling_unit:
                with job._for(i, 0, i < (total_size // tiling_unit), 1):
                    self.core_lower(tiling_unit, job)

            if (total_size % tiling_unit) != 0:
                self.core_lower((total_size % tiling_unit), job)

        job.scalar_wait(False, [0])
        job.scalar_set(self.sbarrier)

        return job
