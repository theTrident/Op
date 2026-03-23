from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import L2BufferManager
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA
from AGOPS.utility import SHJob, L2, AddrGenerator, EngineName, ParallelDataMap, Var, SHType


class EmbeddingMaskTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def gen_tiling(self, var):
        base_sz = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2
        base_num = base_sz // self.tensor_in_list[0].ele_bytes
        return base_num

    def gen_addr_generator(self, var, base_num, in_or_out: bool = True):
        length = [(var + base_num - 1) // base_num, 1]
        if in_or_out:
            stride = [base_num * self.tensor_in_list[0].ele_bytes, 0]
            addr_generator = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, length, stride)
        else:
            stride = [base_num * self.tensor_out_list[0].ele_bytes, 0]
            addr_generator = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, length, stride)
        return addr_generator

    def gen_rdma_kernel(self, var, base_num, addr_generator, is_normal: bool = True):
        if is_normal:
            shape = (1, base_num)
        else:
            shape = (1, var % base_num)
        i_list = [L2BufferManager().gen_tcm_tensor(self.tensor_in_list[0], '', shape=shape, addr=0, addr_generator=addr_generator, strides=None)]
        core_map = ParallelDataMap(0, 1, [0])
        o_list = [L2BufferManager().gen_l2_tensor(self.tensor_in_list[0], '', shape=shape, addr=0, strides=None, core_map=core_map)]
        kernel = KlRDMA('load_input_idx')
        kernel.construct(i_list, o_list, {})
        kernel.set_sbarrier([1])
        kernel.set_wbarrier([0])
        return kernel

    def gen_wdma_kernel(self, var, base_num, addr_generator, is_normal: bool = True):
        if is_normal:
            shape = (1, base_num)
        else:
            shape = (1, var % base_num)
        o_list = [L2BufferManager().gen_tcm_tensor(self.tensor_out_list[0], '', shape=shape, addr=0, addr_generator=addr_generator, strides=None)]
        core_map = ParallelDataMap(0, 1, [0])
        i_list = [
            L2BufferManager().gen_l2_tensor(self.tensor_out_list[0], '', shape=shape, addr=4 * L2.L2_GROUP_SIZE, strides=None, core_map=core_map)
        ]
        kernel = KlWDMA('store_mask')
        kernel.construct(i_list, o_list, {})
        kernel.set_sbarrier([0])
        kernel.set_wbarrier([2])
        return kernel

    def generate_core_part(self, job: SHJob, times, left: Var, right: Var):
        i = Var('i', dtype=SHType.int32)
        in_element = Var('in_element', SHType.int32)
        one = 0x3f80 if self.tensor_out_list[0].dtype == SHType.bf16 else 0x3c00
        ele_sz = self.tensor_in_list[0].ele_bytes
        with job._for(i, 0, i < times, 1):
            head_code = f'int in_element = reg32(in_addr + (i * {ele_sz}));\n'
            job._fn(head_code)
            code = f"reg16(out_addr + i * 2) = 0;\n"
            with job._if(in_element < left):
                job._fn(code)
            with job._elif(in_element >= right):
                job._fn(code)
            with job._else():
                code = f"reg16(out_addr + i * 2) = {one};\n"
                job._fn(code)
        job.scalar_set([2])

    def generate_first_part(self, job: SHJob, var, base_num, addr_generator, is_normal: bool = True):
        rdma_kn = self.gen_rdma_kernel(var, base_num, addr_generator, is_normal)
        job._fn(rdma_kn)
        job.scalar_wait(False, [1])

    def generate_last_part(self, job: SHJob, var, base_num, addr_generator, is_normal: bool = True):
        wdma_kn = self.gen_wdma_kernel(var, base_num, addr_generator, is_normal)
        job._fn(wdma_kn)

    def lower(self):
        self.tile_split()
        job = SHJob()
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            job.loading_variable(original_vars_list, self.vars_address)
        job.scalar_wait(False, self.wbarrier)
        var = self.tensor_in_list[0].shape[-1]
        base_num = self.gen_tiling(var)
        i = Var('i', dtype=SHType.int32)
        job.scalar_set([0])
        rdma_addr_generator = self.gen_addr_generator(var, base_num)
        wdma_addr_generator = self.gen_addr_generator(var, base_num, False)
        job.set_addr_generator(rdma_addr_generator)
        job.set_addr_generator(wdma_addr_generator)
        job._var_init('in_addr', SHType.int32, 0xf0400000)
        job._var_init('out_addr', SHType.int32, 0xf0420000)

        stage_flag = self.tensor_in_list[-1].var
        prefill_start_idx = self.tensor_in_list[2].var
        prefill_end_idx = self.tensor_in_list[3].var
        with job._if(stage_flag == 0):
            with job._for(i, 0, i < var // base_num, 1):
                self.generate_first_part(job, var, base_num, rdma_addr_generator, True)
                self.generate_core_part(job, base_num, prefill_start_idx, prefill_end_idx)
                self.generate_last_part(job, var, base_num, wdma_addr_generator, True)
            with job._if(var % base_num != 0):
                self.generate_first_part(job, var, base_num, rdma_addr_generator, False)
                self.generate_core_part(job, (var % base_num), prefill_start_idx, prefill_end_idx)
                self.generate_last_part(job, var, base_num, wdma_addr_generator, False)
        with job._else():
            base_valid_len_addr = self.tensor_in_list[1].var
            batch = self.tensor_in_list[-2].var
            b = Var('b', dtype=SHType.int32)
            job._var_init('in_count', SHType.int32, 0)
            with job._for(b, 0, b < batch, 1):
                per_valid_len = Var('per_valid_len', dtype=SHType.int32)
                job._gen_ptr_assign(per_valid_len, base_valid_len_addr, b)
                in_count = Var('in_count', dtype=SHType.int32)
                one = 0x3f80 if self.tensor_out_list[0].dtype == SHType.bf16 else 0x3c00
                with job._for(i, 0, i < per_valid_len, 1):
                    in_element = Var('in_element', dtype=SHType.int32)
                    job._addr_init(in_element, self.tensor_in_list[0].addr, (in_count + i))
                    with job._if(in_element < prefill_start_idx):
                        job._addr_write(0, self.tensor_out_list[0].addr, (in_count + i), 2)
                    with job._elif(in_element >= prefill_end_idx):
                        job._addr_write(0, self.tensor_out_list[0].addr, (in_count + i), 2)
                    with job._else():
                        job._addr_write(one, self.tensor_out_list[0].addr, (in_count + i), 2)
                code = f'in_count += per_valid_len;\n'
                job._fn(code)
        job.scalar_wait(False, [0])
        job.scalar_set(self.sbarrier)
        return job
