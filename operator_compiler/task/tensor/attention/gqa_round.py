from AGOPS.utility import SHJob, Var, SHType
from AGOPS.operator_compiler.task.tensor.attention.schedule import DMAParameterConfig, GQARoundGenerator, GQARoundCells, GQARoundKnGenerator, PrefillGQARoundScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule import DecodeGenerator, GQARoundDecodeMemoryInfo, DecodeGQARoundBatchScheduler
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import FlashMaskRemapCells, GQARoundFlashScheduler, GQARoundPrefillMemoryInfo


class GQARoundStratgy(AttentionStrategy):

    def prefill_lower(self, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        if 'no_kv_cache' in self.attrs:
            kv_var = self.tensor_in_list[1].shape[-2]
        else:
            kv_var = self.tensor_in_list[1].shape[1] * 16
        mask_var = self.tensor_in_list[3].shape[-1]
        sch_info = GQARoundPrefillMemoryInfo(1, [q_var, kv_var, mask_var], self.qkv_tile_head, head_dim, 2)
        big_sch_info = GQARoundPrefillMemoryInfo(1, [q_var, kv_var, mask_var], self.qkv_tile_head, head_dim, 2)
        job = SHJob()
        with job._if(kv_var <= 256):
            M_64 = self.tensor_in_list[3].shape[-1]
            var_list = [q_var, kv_var, M_64]
            sch_info = GQARoundPrefillMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
            norm_m_list = sch_info.run(mode=False, use_all_collect=False)
            rc = GQARoundCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
            mha_round_generator = GQARoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            addr_gens = mha_round_generator.get_addr_generators(self.qkv_tile_head[0])
            dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [False, True, True])
            tensor_gen = GQARoundKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
            scheduler = PrefillGQARoundScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(),
                                                 self.k_idx, self.v_idx)
            cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
            job._job(cur_job)
        with job._else():
            norm_m_list = big_sch_info.run(mode=True)
            rc = FlashMaskRemapCells([q_var, kv_var, mask_var], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head, 1)
            generator = GQARoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            addr_gens = generator.get_addr_generators(self.qkv_tile_head[0])
            scheduler = GQARoundFlashScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs, self.k_idx, self.v_idx)
            rc.set_addr_gens(addr_gens)
            cur_job = scheduler.forward(rc, big_sch_info)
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
        sch_info = GQARoundDecodeMemoryInfo(1, [16] * 3, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        L_list = sch_info.run(use_all_collect=False)
        rc = GQARoundCells([16] * 3, head_dim, L_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = self.set_addr_genrator(stage_flag=1)
        round_list, round_times = self.gen_round_list(self.qkv_tile_head, is_stand=False)
        dma_config = DMAParameterConfig(addr_gens, 1, False, self.attrs['page_prefill_enable'], False, round_list)
        tensor_gen = GQARoundKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = DecodeGQARoundBatchScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, round_times)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=L_list[1], is_static=False)
        return cur_job

    def compute(self):
        job = SHJob()
        head_dim = self.attrs['head_dim']
        job.scalar_wait(False, self.wbarrier)
        job._group_init(int(1 // self.qkv_tile_head[1]))
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            if 'no_kv_cache' in self.attrs and self.attrs['no_kv_cache'] == True:
                self.k_idx = None
                self.v_idx = None
                job._job(self.prefill_lower(head_dim))
            else:
                stage_flag = self.tensor_in_list[-1].var
                with job._if(stage_flag == 0):
                    if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
                        self.k_idx = self.tensor_in_list[4].addr
                        self.v_idx = self.tensor_in_list[5].addr
                        self.tensor_in_list = self.tensor_in_list[:-1]
                        job._job(self.prefill_lower(head_dim))
                with job._else():
                    q_addr_gen, _, _, _, o_addr_gen = self.set_addr_genrator(stage_flag=1)
                    job.set_addr_generator(q_addr_gen)
                    job.set_addr_generator(o_addr_gen)
                    job._job(self.batch_decode_lower(head_dim))
        job.scalar_set(self.sbarrier)
        return job
