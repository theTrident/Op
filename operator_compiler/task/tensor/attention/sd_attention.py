from AGOPS.operator_compiler.task.tensor.attention.schedule.scheduler import PrefillStandRoundMHAScheduler
from AGOPS.utility import SHJob, Var, SHType
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import MHAMemoryInfo, PrefillFMHAScheduler, BaseTensorGenerator, MHAKVTransRemapCells, CrossRoundScheduler, FlashMaskRemapCells
from AGOPS.operator_compiler.task.tensor.attention.schedule import StandRoundMemoryInfo, KVTransRemapCells, StandRoundTensorGenerator, DMAParameterConfig, CrossRoundMemoryInfo, CrossGenerator
from AGOPS.operator_compiler.task.tensor.attention.schedule import FAMemoryInfo, FARemapCells, FlashAttentionScheduler, FAKnGenerator, FAGenerator, FAMaskMemoryInfo, FAAll2AllMemoryInfo, MaskFlashScheduler


class StableDifusionStratgy(AttentionStrategy):

    def little_round_lower(self, job, head_dim, B, M):
        _, hk, _, lk = self.tensor_in_list[0].shape
        qkv_heads = [(hk * lk) / head_dim for i in range(3)]
        var_list = [M, M, self.tensor_in_list[3].shape[-1]]
        sch_info = StandRoundMemoryInfo(B, var_list, qkv_heads, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run()
        rc = KVTransRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
        addr_gens = [None] * 6
        dma_config = DMAParameterConfig(addr_gens, 0, False, False, True, [True, True, False])
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillStandRoundMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(), None,
                                                  None)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=True)
        job.scalar_wait(False, self.wbarrier)
        # 使用 tile_used 限制计算范围，避免未使用的 tile 产生越界访问和 barrier 冲突
        group_size = int(1 // qkv_heads[1])
        tile_used = self.attrs.get('tile_used', self.attrs['tile_num'])
        if group_size > 0 and tile_used < self.attrs['tile_num']:
            # 只有参与计算的 tile 执行 group_init 和计算流程
            lid = Var('lid', dtype=SHType.int32)
            with job._if(lid < tile_used):
                job._group_init(group_size)
                job.set_scalar_addr_id(8)
                job._job(cur_job)
        else:
            job._group_init(group_size)
            job.set_scalar_addr_id(8)
            job._job(cur_job)
        job.scalar_set(self.sbarrier)

    def no_noc_lower(self, job: SHJob, head_dim: int, B: int, M: int):
        _, hk, _, lk = self.tensor_in_list[0].shape
        qkv_heads = [(hk * lk) / head_dim for i in range(3)]
        var_list = [M, M, self.tensor_in_list[3].shape[-1]]
        sch_info = MHAMemoryInfo(B, var_list, qkv_heads, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(need_mask=True)
        norm_m_list[0] = 16
        rc = MHAKVTransRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
        addr_gens = [None] * 6
        dma_config = DMAParameterConfig(addr_gens, 0, False, False, True)
        tensor_gen = BaseTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillFMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, None, None, None)
        job.scalar_wait(False, self.wbarrier)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=norm_m_list, is_static=True)
        job._job(cur_job)
        job.scalar_set(self.sbarrier)

    def ring_lower(self, job: SHJob, head_dim: int, B: int, M: int):
        if M <= 256:
            self.little_round_lower(job, head_dim, B, M)
        else:
            _, hk, _, lk = self.tensor_in_list[0].shape
            qkv_heads = [(hk * lk) / head_dim for i in range(3)]
            sch_info = FAMemoryInfo([M] * 3, head_dim, max(self.in_ele_bytes), qkv_heads)
            norm_m_list = sch_info.run()
            rc = FARemapCells([M] * 3, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
            fa_generator = FAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            even_gens, odd_gens = fa_generator.get_even_odd_generators(B)
            dma_config = DMAParameterConfig(even_gens, 0, False, False, True, [True, True, False])
            tensor_gen = FAKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
            scheduler = FlashAttentionScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, 1, None, None)
            cur_job = scheduler.ring_forward(tensor_gen, sch_info, even_gens, odd_gens)
            job._job(cur_job)

    def mask_lower(self, job: SHJob, head_dim: int, B: int, M: int, need_noc: bool):
        if not need_noc and self.attrs['valid_length'] <= 512:
            self.no_noc_lower(job, head_dim, B, M)
        else:
            if self.attrs['valid_length'] <= 256:
                self.little_round_lower(job, head_dim, B, M)
            else:
                _, hk, _, lk = self.tensor_in_list[0].shape
                mask_var = self.tensor_in_list[3].shape[-1]
                qkv_heads = [(hk * lk) / head_dim for i in range(3)]
                if_broadcast = (self.tensor_in_list[3].shape[-2] == 1)
                sch_info = FAMaskMemoryInfo([M, M, mask_var], head_dim, max(self.in_ele_bytes), qkv_heads)
                norm_m_list = sch_info.run()
                mask_dimension = self.tensor_in_list[3].shape[-2]
                job.scalar_wait(False, self.wbarrier)
                if mask_dimension != 1:
                    rc = FlashMaskRemapCells([M, M, mask_var], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
                    fa_generator = FAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
                    addr_gens = fa_generator.get_addr_generators(B)
                    scheduler = MaskFlashScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs)
                    mask_addr_gen = fa_generator.get_mask_addr_generator(B, if_broadcast)
                    addr_gens.append(mask_addr_gen)
                    rc.set_addr_gens(addr_gens)
                    cur_job = scheduler.forward(rc, sch_info)
                    job._job(cur_job)
                else:
                    rc = FARemapCells([M, M, mask_var], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
                    fa_generator = FAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
                    addr_gens = fa_generator.get_addr_generators(B)
                    dma_config = DMAParameterConfig(addr_gens, 0, False, False, True, [True, True, False])
                    tensor_gen = FAKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
                    scheduler = FlashAttentionScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, 1, None, None)
                    mask_addr_gen = fa_generator.get_mask_addr_generator(B, if_broadcast)
                    addr_gens.append(mask_addr_gen)
                    cur_job = scheduler.mask_forward(tensor_gen, sch_info)
                    job._job(cur_job)
                job.scalar_set(self.sbarrier)

    def all2all_lower(self, job: SHJob, head_dim, B, M):
        _, hk, _, lk = self.tensor_in_list[0].shape
        mask_var = self.tensor_in_list[3].shape[-1]
        qkv_heads = [(hk * lk) / head_dim for i in range(3)]
        sch_info = FAAll2AllMemoryInfo([M, M, mask_var], head_dim, max(self.in_ele_bytes), qkv_heads)
        norm_m_list = sch_info.run()
        rc = FARemapCells([M, M, mask_var], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
        fa_generator = FAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = fa_generator.get_addr_generators(B)
        dma_config = DMAParameterConfig(addr_gens, 0, False, False, True, [True, True, False])
        tensor_gen = FAKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = FlashAttentionScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, 1, None, None)
        cur_job = scheduler.all2all_forward(tensor_gen, sch_info)
        job._job(cur_job)

    def cross_round_lower(self, job: SHJob, head_dim: int, B: int, q_seq: int, kv_seq: int, need_noc: bool):
        _, hk, _, lk = self.tensor_in_list[0].shape
        qkv_heads = [(hk * lk) / head_dim for i in range(3)]
        sch_info = CrossRoundMemoryInfo(B, [q_seq, kv_seq, kv_seq], qkv_heads, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(need_mask=False)
        rc = KVTransRemapCells([q_seq, kv_seq, kv_seq], head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, qkv_heads, B)
        cross_generator = CrossGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = cross_generator.get_addr_generators(B)
        dma_config = DMAParameterConfig(addr_gens, 0, False, False, True, self.intro_list)
        tensor_gen = StandRoundTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = CrossRoundScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, sch_info.gen_round_times(), None, None)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=norm_m_list, is_static=True)
        job._job(cur_job)

    def compute(self):
        job = SHJob()
        head_dim = self.attrs['head_dim']
        self.intro_list = [1, 1, 0]
        B = self.attrs['batch']
        q_seq = self.tensor_in_list[0].shape[-2] // B
        kv_seq = self.tensor_in_list[1].shape[-2] // B
        need_noc = True if (self.attrs['tile_num'] > self.attrs['num_heads']) else False
        if q_seq != kv_seq:
            self.cross_round_lower(job, head_dim, B, q_seq, kv_seq, need_noc)
        elif ('need_mask' in self.attrs and self.attrs['need_mask'] == True):
            self.mask_lower(job, head_dim, B, q_seq, need_noc)
        elif self.attrs['num_heads'] == 1:
            self.all2all_lower(job, head_dim, B, q_seq)
        else:
            self.ring_lower(job, head_dim, B, q_seq)
        return job
