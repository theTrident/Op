from AGOPS.utility import SHJob, Condition, Var, SHType
from AGOPS.operator_compiler.task.tensor.attention.schedule import DynamicScheduler, DynamicScheduleInfo, DynamicRemapCells, MHAMemoryInfo, DMAParameterConfig
from AGOPS.operator_compiler.task.tensor.attention.attention_strategy import AttentionStrategy
from AGOPS.operator_compiler.task.tensor.attention.schedule import DynamicKernelManger, PrefillFMHAScheduler, MHARemapCells, MHAGenerator, BaseTensorGenerator
from AGOPS.operator_compiler.task.tensor.attention.schedule.memory import Tiling, FANoRoundMemoryInfo, FAStepMemoryInfo
from AGOPS.operator_compiler.task.tensor.attention.schedule.remap_cells import FlashMaskRemapCells
from AGOPS.operator_compiler.task.tensor.attention.schedule import FANoRoundScheduler, FANoRoundGenerator, FAStepScheduler, FAStepGenerator


class MultiHeadStandStratgy(AttentionStrategy):

    def batch_decode_lower(self, head_dims, ele_bytes):
        '''Get the L2 Buffer Allocation Info and Tiling Strategy'''
        sch_info = DynamicScheduleInfo(1, head_dims, ele_bytes)
        sch_info.run()
        batch = self.tensor_in_list[0].shape[2]
        head_dim_list = [head_dims] * 3
        remap_cell = DynamicRemapCells(head_dim_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head, batch)
        kn_manager = DynamicKernelManger(self.tensor_in_list, self.tensor_out_list, self.attrs, sch_info.l2_attr['l2_alloc'], remap_cell)
        scheduler = DynamicScheduler(self.wbarrier, self.sbarrier)
        job = scheduler.batch_decode_scheduling(self.qkv_tile_head, kn_manager, self.attrs)
        return job

    def prefill_huge_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = MHAMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(mode=Tiling.HUGE)
        rc = MHARemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        mha_generator = MHAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = mha_generator.get_addr_generators(self.qkv_tile_head[0])
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [False] * 3)
        tensor_gen = BaseTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillFMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, 0, self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
        job._job(cur_job)

    def prefill_large_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[3].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        mask_var = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, mask_var]
        sch_info = FANoRoundMemoryInfo(var_list, head_dim, max(self.in_ele_bytes), self.qkv_tile_head)
        norm_m_list = sch_info.run()
        rc = FlashMaskRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head, 1)
        generator = FANoRoundGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens =  generator.get_addr_generators(1)
        scheduler = FANoRoundScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs, self.k_idx, self.v_idx)
        rc.set_addr_gens(addr_gens)
        cur_job = scheduler.forward(rc, sch_info)
        job._job(cur_job)

    def prefill_step_lower(self, job: SHJob, head_dim):
        q_var = self.tensor_in_list[0].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = FAStepMemoryInfo(var_list, head_dim, max(self.in_ele_bytes), self.qkv_tile_head)
        norm_m_list = sch_info.run()
        rc = FlashMaskRemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head, 1)
        generator = FAStepGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = generator. get_addr_generators(1)
        scheduler = FAStepScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs, self.k_idx, self.v_idx, self.kv_len)
        rc.set_addr_gens(addr_gens)
        cur_job = scheduler.forward(rc, sch_info)
        job._job(cur_job)


    def prefill_lower(self, job, head_dim):
        q_var = self.tensor_in_list[0].shape[-2]
        kv_var = self.tensor_in_list[1].shape[1] * 16
        M_64 = self.tensor_in_list[3].shape[-1]
        var_list = [q_var, kv_var, M_64]
        sch_info = MHAMemoryInfo(1, var_list, self.qkv_tile_head, head_dim, max(self.in_ele_bytes))
        norm_m_list = sch_info.run(mode=Tiling.LARGE)
        rc = MHARemapCells(var_list, head_dim, norm_m_list, self.in_ele_bytes, self.out_ele_bytes, self.qkv_tile_head)
        mha_generator = MHAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
        addr_gens = mha_generator.get_addr_generators(self.qkv_tile_head[0])
        dma_config = DMAParameterConfig(addr_gens, 0, False, self.attrs['page_prefill_enable'], True, [False] * 3)
        tensor_gen = BaseTensorGenerator(self.tensor_in_list, self.tensor_out_list, rc, dma_config)
        scheduler = PrefillFMHAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs, 0, self.k_idx, self.v_idx)
        cur_job = scheduler.forward(tensor_gen, sch_info, var_limit=None, is_static=False)
   
        with job._if(q_var <= 1024):
            job._job(cur_job)

        # with job._elif(q_var <= 2048):
        #     self.prefill_huge_lower(job, head_dim)
        
        with job._else():
            self.tensor_in_list = self.tensor_in_list[:-1]
            if 'step' in self.attrs and self.attrs['step']:
                cur_valid_len = Var("cur_valid_len", dtype=SHType.int32)
                job._load_from_tensor(cur_valid_len, self.tensor_in_list[6], 0, reg_region=self.tensor_in_list[6].tcm_region)
                self.kv_len = cur_valid_len - q_var
                self.prefill_step_lower(job, head_dim)
            else:
                self.prefill_large_lower(job, head_dim)

    def compute(self):
        job = SHJob()
        head_dim = self.attrs['head_dim']
        ele_bytes = self.tensor_in_list[0].ele_bytes
        stage_flag = self.tensor_in_list[-1].var
        self.intro_list = [not (head == int(head)) for head in self.qkv_tile_head]
        job.scalar_wait(False, self.wbarrier)
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            with job._if(Condition(stage_flag == 0) | Condition(stage_flag == 2)):
                if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
                    self.k_idx = self.tensor_in_list[4].addr
                    self.v_idx = self.tensor_in_list[5].addr
                    self.prefill_lower(job, head_dim)
            with job._else():
                job._job(self.batch_decode_lower(head_dim, ele_bytes))
        job.scalar_set(self.sbarrier)
        return job
