from AGOPS.utility import SHJob, Var, SHType, Condition
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import PrefillGQAAllRoundScheduler, GQAAllRoundPrefillMemoryInfo, GQAAllRoundCells, DecodeGQAAllRoundBatchScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule import DMAParameterConfig, GQAAllRoundTensorGenerator, DecodeGenerator, GQAAllRoundDecodeMemoryInfo, GQAAllRoundGenerator
from AGOPS.operator_compiler.task.tensor.attention.schedule import FlashMaskRemapCells, GQAAllRoundFlashScheduler


class GQAAllRoundStratgy(AttentionStrategy):

    def prefill_lower(self, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        job = SHJob()
        with job._if(kv_var <= 512):
            sch_info = GQAAllRoundPrefillMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
            norm_m_list = sch_info.run(use_all_collect=False)
            tiny_var_limit = sch_info.gen_var_limit(sch_info.gen_tiling_mode(), self.attrs['page_prefill_enable'])
            rc = GQAAllRoundCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
            generator = GQAAllRoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            addr_gens = generator.get_addr_generators(self.qkv_tile_head[0])
            round_list, round_times = self.gen_round_list(self.qkv_tile_head, is_stand=False)
            dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], False, round_list)
            tensor_gen = GQAAllRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
            scheduler = PrefillGQAAllRoundScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, round_times, self.k_idx,
                                                    self.v_idx)
            cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=tiny_var_limit, is_static=False)
            job._job(cur_job)
        with job._else():
            sch_info = GQAAllRoundPrefillMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
            norm_m_list = sch_info.run(mode=True)
            rc = FlashMaskRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head, 1)
            generator = GQAAllRoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            addr_gens = generator.get_addr_generators(self.qkv_tile_head[0])
            scheduler = GQAAllRoundFlashScheduler(self.tensor_in_list[:-1], self.tensor_out_list, self.attrs, self.k_idx, self.v_idx)
            rc.set_addr_gens(addr_gens)
            cur_job = scheduler.forward(rc, sch_info)
            job._job(cur_job)
        return job

    def set_addr_genrator(self, stage_flag: int = 0):
        if stage_flag == 1:
            addr_gen = DecodeGenerator(self.tensor_in_list, self.tensor_out_list, self.attrs['head_dim'])
            q_addr_gen = addr_gen.get_io_addr_generator(True, self.qkv_tile_head[0])
            o_addr_gen = addr_gen.get_io_addr_generator(False, self.qkv_tile_head[0])
            return [q_addr_gen, None, None, None, o_addr_gen]

    def batch_decode_lower(self, head_dim):
        '''Get the L2 Buffer Allocation Info and Tiling Strategy'''
        sch_info = GQAAllRoundDecodeMemoryInfo(1, [16] * 3, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        L_list = sch_info.run(use_all_collect=False)
        rc = GQAAllRoundCells([16] * 3, head_dim, L_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = self.set_addr_genrator(stage_flag=1)
        round_list, round_times = self.gen_round_list(self.qkv_tile_head, is_stand=False)
        dma_config = DMAParameterConfig(addr_gens, 1, False, self.attrs['page_prefill_enable'], False, round_list)
        tensor_gen = GQAAllRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = DecodeGQAAllRoundBatchScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, round_times)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=L_list[1], is_static=False)
        return cur_job

    def compute(self):
        job = SHJob()
        head_dim = self.attrs['head_dim']
        job.scalar_wait(False, self.wbarrier)
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            with job._if(Condition(self.tensor_in_list[-1].var == 0) | Condition(self.tensor_in_list[-1].var == 2)):
                if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
                    self.k_idx = self.tensor_in_list[4].addr
                    self.v_idx = self.tensor_in_list[5].addr
                job._job(self.prefill_lower(head_dim))
        with job._if(self.tensor_in_list[-1].var == 1):
            q_addr_gen, _, _, _, o_addr_gen = self.set_addr_genrator(stage_flag=1)
            job.set_addr_generator(q_addr_gen)
            job.set_addr_generator(o_addr_gen)
            job._job(self.batch_decode_lower(head_dim))
        job.scalar_set(self.sbarrier)
        return job
