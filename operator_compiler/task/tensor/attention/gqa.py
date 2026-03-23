from AGOPS.utility import SHJob, Var, SHType, Condition
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import PrefillGQAMultiScheduler, DecodeGenerator, DecodeGQAMultiBatchScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule import GQAPrefillMemoryInfo, GQADecodeMemoryInfo, GQARemapCells, GQAMultiTensorGenerator, DMAParameterConfig


class GQAStratgy(AttentionStrategy):

    def tiny_prefill_lower(self, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = GQAPrefillMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(use_all_collect=False)
        tiny_var_limit = sch_info.gen_var_limit(sch_info.gen_tiling_mode(), self.attrs['page_prefill_enable'])
        rc = GQARemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = [None] * 6
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], False)
        tensor_gen = GQAMultiTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillGQAMultiScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, None, self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=tiny_var_limit, is_static=False)
        return cur_job

    def set_addr_genrator(self, stage_flag: int = 0):
        if stage_flag == 1:
            addr_gen = DecodeGenerator(self.tensor_in_list, self.tensor_out_list, self.attrs['head_dim'])
            q_addr_gen = addr_gen.get_io_addr_generator(True, self.qkv_tile_head[0])
            o_addr_gen = addr_gen.get_io_addr_generator(False, self.qkv_tile_head[0])
            return [q_addr_gen, o_addr_gen]

    def batch_decode_lower(self, head_dim):
        '''Get the L2 Buffer Allocation Info and Tiling Strategy'''
        sch_info = GQADecodeMemoryInfo(1, [16] * 3, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        L_list = sch_info.run(use_all_collect=False)
        rc = GQARemapCells([16] * 3, head_dim, L_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = self.set_addr_genrator(stage_flag=1)
        dma_config = DMAParameterConfig(addr_gens, 1, False, self.attrs['page_prefill_enable'], False)
        tensor_gen = GQAMultiTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = DecodeGQAMultiBatchScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, None)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=L_list[1], is_static=False)
        return cur_job

    def compute(self):
        job = SHJob()
        head_dim = self.attrs['head_dim']
        job.scalar_wait(False, self.wbarrier)
        with job._if(Condition(self.tensor_in_list[-1].var == 0) | Condition(self.tensor_in_list[-1].var == 2)):
            if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
                self.k_idx = self.tensor_in_list[4].addr
                self.v_idx = self.tensor_in_list[5].addr
            head_no = Var('head_no', dtype=SHType.int32)
            with job._for(head_no, 0, head_no < int(self.qkv_tile_head[0]), 1):
                job._job(self.tiny_prefill_lower(head_dim))
        with job._else():
            head_no = Var('head_no', dtype=SHType.int32)
            q_addr_gen, o_addr_gen = self.set_addr_genrator(stage_flag=1)
            job.set_addr_generator(q_addr_gen)
            job.set_addr_generator(o_addr_gen)
            with job._for(head_no, 0, head_no < int(self.qkv_tile_head[0]), 1):
                job._job(self.batch_decode_lower(head_dim))
        job.scalar_set(self.sbarrier)
        return job
