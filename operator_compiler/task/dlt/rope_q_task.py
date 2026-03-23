from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, Var, SHType
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, RopeQPrefKernels, RopeQPrefTiler, RopeQPrefBarriers, RopeQDcodKernels, RopeQDcodBarriers

class RopeQTask(DLTTask):
    """ ROPE Q llama

    Support:
        x: (64, K', M, K16)  → mul & add/sub →  (64, K', M, K16).
        cos & sin: (64, MAX, K', K8) -> (64, M, K', K8).
        Prefill: take cos & sin from offset m=0.
        Decoder: take cos & sin from offset m=valid_len.

        M > limit: Tiling M, tile * loops + rest. 
        K'=1 2 8*N.
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.RopeQ
        self.init_context()

    def prefill(self):
        # TODO: not support multi batch now
        self.ctx.loops_i = Var("i", dtype=SHType.int32)
        K_ = self.tensor_in_list[0].shape[1]
        if 'rope_batch' in self.attrs:
            if self.attrs['rope_batch'] == 5 and K_ >= 8:
                self.ctx.prefill_mode = 'M5'
            elif self.attrs['rope_batch'] == 5 and K_ < 8:
                self.ctx.prefill_mode = 'M6'
            elif self.attrs['rope_batch'] == 13:
                self.ctx.prefill_mode = 'M7'
                self.ctx.past_valid_len = 0
                if K_ == 1:
                    self.ctx.core_num = 2
        else:
            self.ctx.prefill_mode = 'M5'
        if K_ <= 64:
            limit = (64 * 16) // K_
            limit = limit // 16 * 16
        else:
            limit = 16
        job = self.prefill_pipeline(limit, RopeQPrefTiler, RopeQPrefKernels, RopeQPrefBarriers)
        return job

    def chunk_prefill(self):
        # TODO: not support multi batch now
        # self.attrs['rope_batch'] != 13   # cos sin offline, not support online now
        job = SHJob()
        self.ctx.loops_i = Var("i", dtype=SHType.int32)
        K_ = self.tensor_in_list[0].shape[1]
        if K_ >= 8:
            self.ctx.prefill_mode = 'M7'
        elif K_ < 8:
            self.ctx.prefill_mode = 'M8'
        if K_ <= 64:
            limit = (64 * 16) // K_
            limit = limit // 16 * 16
        else:
            limit = 16
        past_valid_len = Var('op_past_valid', SHType.int32)
        job._addr_init(past_valid_len, self.tensor_in_list[-2].addr, 0, self.tensor_in_list[-2].tcm_region)
        self.ctx.past_valid_len = past_valid_len
        job_ = self.prefill_pipeline(limit, RopeQPrefTiler, RopeQPrefKernels, RopeQPrefBarriers)
        job._job(job_)
        return job

    def decoder(self):
        K_ = self.tensor_in_list[0].shape[1]
        if 'rope_batch' in self.attrs:
            if self.attrs['rope_batch'] == 5 and K_ >= 8:
                self.ctx.decode_mode = 'M5'
            elif self.attrs['rope_batch'] == 5 and K_ < 8:
                self.ctx.decode_mode = 'M6'
            elif self.attrs['rope_batch'] == 13:
                self.ctx.decode_mode = 'M13'
                if K_ == 1:
                    self.ctx.core_num = 1
        else:
            self.ctx.decode_mode = 'M5'

        kblock, vars = self.gen_kernels(self.ctx, RopeQDcodKernels, RopeQDcodBarriers)
        if self.sbarrier is not None:
            kblock.kernels[list(kblock.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        for gen in self.ctx.addr_gens:
            job.set_addr_generator(gen)
        job._job(self.gen_job(kblock, vars))
        return job

    def shape_norm(self):
        if len(self.tensor_in_list[0].shape) == 5 and len(self.tensor_out_list[0].shape) == 5:
            # (tile_num, k', B, M, k16) -> (tile_num, k', B*M, k16)
            shape = self.tensor_in_list[0].shape
            self.tensor_in_list[0].reshape([*shape[:2], shape[2]*shape[3], shape[4]])
            self.ctx.in_list[0] = self.tensor_in_list[0]
            self.tensor_out_list[0].reshape([*shape[:2], shape[2]*shape[3], shape[4]])
            self.ctx.out_list[0] = self.tensor_out_list[0]
        else:
            # (tile_num, k', B*M, k16)
            assert len(self.tensor_in_list[0].shape) == 4
            assert len(self.tensor_out_list[0].shape) == 4
        

    def lower(self):
        
        """ single tile lowering """
        self.shape_norm()
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager().alloc_space_seq(8)
        """ gen job """
        stage_flag = self.tensor_in_list[-1].var
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            self.ctx.var_dict = job.loading_variable(vars_list, self.vars_address)
        lid = Var("lid", SHType.int32)
        if 'single_tile' in self.attrs:
            if 'execute_tile_id' in self.attrs:
                tile_id = self.attrs['execute_tile_id']
            else:
                tile_id = 0
            with job._if(lid == tile_id):
                with job._if(stage_flag == 0):
                    job._job(self.prefill())
                with job._if(stage_flag == 1):
                    job._job(self.decoder())
                with job._if(stage_flag == 2):
                    job._job(self.chunk_prefill())
            if self.sbarrier is not None:
                with job._else():
                    job.scalar_set(self.sbarrier)
        else:
            with job._if(stage_flag == 0):
                job._job(self.prefill())
            with job._if(stage_flag == 1):
                job._job(self.decoder())
            with job._if(stage_flag == 2):
                job._job(self.chunk_prefill())
        return job
