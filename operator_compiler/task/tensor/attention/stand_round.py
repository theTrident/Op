from AGOPS.operator_compiler.task.tensor.attention.schedule.scheduler import PrefillStandRoundMHAScheduler, DecodeRoundBatchMHAScheduler
from AGOPS.utility import SHJob, Condition
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import StandRoundMemoryInfo, RoundRemapCells, StandRoundTensorGenerator, DMAParameterConfig, DecodeGenerator, MHARoundGenerator, FAMaskGenerator
from AGOPS.operator_compiler.task.tensor.attention.schedule.memory import Tiling, RoundDecodeMemoryInfo, FlashAttentionMaskInfo
from AGOPS.operator_compiler.task.tensor.attention.schedule.remap_cells import FlashMaskRemapCells
from AGOPS.operator_compiler.task.tensor.attention.schedule.fa_scheduler import MaskFAScheduler


class StandRoundStrategy(AttentionStrategy):

    def prefill_huge_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = StandRoundMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(mode=Tiling.HUGE)
        rc = RoundRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        mha_round_generator = MHARoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = mha_round_generator.get_addr_generators(self.qkv_tile_head[0])
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [True, True, False])
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillStandRoundMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(),
                                                  self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
        job._job(cur_job)

    def prefill_large_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = StandRoundMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(mode=Tiling.LARGE)
        rc = RoundRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        mha_round_generator = MHARoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = mha_round_generator.get_addr_generators(self.qkv_tile_head[0])
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [True, True, False])
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillStandRoundMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(),
                                                  self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
        job._job(cur_job)

    def prefill_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = StandRoundMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(mode=Tiling.TINY)
        rc = RoundRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = [None] * 6
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [True, True, False])
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillStandRoundMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(),
                                                  self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
        with job._if(q_var <= 176):
            job._job(cur_job)

        with job._elif(q_var <= 1024):
            self.prefill_large_lower(job, head_dim)

        with job._elif(q_var <= 2048):
            self.prefill_huge_lower(job, head_dim)

    def set_addr_genrator(self, stage_flag: int = 0):
        if stage_flag == 1:
            addr_gen = DecodeGenerator(self.tensor_in_list, self.tensor_out_list, self.attrs['head_dim'])
            q_addr_gen = addr_gen.get_io_addr_generator(True, self.qkv_tile_head[0])
            o_addr_gen = addr_gen.get_io_addr_generator(False, self.qkv_tile_head[0])
            return [q_addr_gen, None, None, None, o_addr_gen]

    def batch_decode_lower(self, head_dim):
        '''Get the L2 Buffer Allocation Info and Tiling Strategy'''
        sch_info = RoundDecodeMemoryInfo(1, 16, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        L_list = sch_info.run(use_all_collect=False)
        rc = RoundRemapCells([16, 16], head_dim, L_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        addr_gens = self.set_addr_genrator(stage_flag=1)
        dma_config = DMAParameterConfig(addr_gens, 1, False, self.attrs['page_prefill_enable'], True, [True, True, False])
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = DecodeRoundBatchMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times())
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=L_list[1], is_static=False)
        return cur_job

    def mask_lower(self, job, head_dim, B, M, need_noc):
        mask_var = self.tensor_in_list[3].shape[-1]
        _, hk, _, lk = self.tensor_in_list[0].shape
        qkv_heads = [(hk * lk) / head_dim for i in range(3)]
        # MemoryInfo
        sch_info = FlashAttentionMaskInfo([M, M, mask_var], head_dim, max(self.in_ele_bytes), qkv_heads)
        norm_m_list = sch_info.run()
        job.scalar_wait(False, self.wbarrier)
        #remapcells
        rc = FlashMaskRemapCells([M, M, mask_var], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
        #addfGenerator
        fa_generator = FAMaskGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = fa_generator.get_addr_generators(B)
        rc.set_addr_gens(addr_gens)
        #scheduler
        scheduler = MaskFAScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs)
        cur_job = scheduler.forward(rc, sch_info)
        job._job(cur_job)
        # job.scalar_set(self.sbarrier)

    def compute(self):
        shape = self.tensor_in_list[0].shape
        if len(shape) == 5:
            self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(shape[0], shape[1], shape[2]*shape[3], shape[4]))

        shape = self.tensor_in_list[1].shape
        if isinstance(shape, int) and shape[2] == 1:
            self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=(shape[0], shape[1], shape[2]*shape[3], shape[4]))

        shape = self.tensor_in_list[2].shape
        if isinstance(shape, int) and shape[2] == 1:
            self.tensor_in_list[2] = self.tensor_in_list[2].clone(shape=(shape[0], shape[1], shape[2]*shape[3], shape[4]))

        job = SHJob()
        head_dim = self.attrs['head_dim']
        job.scalar_wait(False, self.wbarrier)
        job._group_init(int(1 // self.qkv_tile_head[1]))
        job.set_scalar_addr_id(8)
        if self.tensor_in_list[-1].__class__.__name__ == 'VarTensor':
            stage_flag = self.tensor_in_list[-1].var
            with job._if(Condition(stage_flag == 0) | Condition(stage_flag == 2)):
                self.k_idx = self.tensor_in_list[4].addr
                self.v_idx = self.tensor_in_list[5].addr
                self.prefill_lower(job, head_dim)
            with job._else():
                q_addr_gen, _, _, _, o_addr_gen = self.set_addr_genrator(stage_flag=1)
                job.set_addr_generator(q_addr_gen)
                job.set_addr_generator(o_addr_gen)
                job._job(self.batch_decode_lower(head_dim))
        else:
            B = 1
            q_seq = self.tensor_in_list[0].shape[-2] // B
            need_noc = True
            self.mask_lower(job, head_dim, B, q_seq, need_noc)

        job.scalar_set(self.sbarrier)
        return job
