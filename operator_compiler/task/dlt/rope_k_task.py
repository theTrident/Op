from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, Var, SHType
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, RopeKBatchDcodKernels, RopeKBatchDcodBarriers, RopeKDcodTiler, RopeKTokenPrefKernels, RopeKTokenPrefBarriers, RopeKTokenPrefTiler
from AGOPS.utility import KernelName as KN


class RopeKTask(DLTTask):
    """ ROPE K llama

    Support:
        x: (64, K', M, K16)  → mul & add/sub →  (64, K', M, K16) → (64, M', K', M16, K16)
        cos & sin: (64, MAX, K', K8) -> (64, M, K', K8).
        Prefill: take cos & sin from offset m=0.
        Decoder: take cos & sin from offset m=valid_len.

        M > limit: Tiling M, tile * loops + rest. 
        K'= 1 2 8*N.
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.RopeK
        self.init_context()

    def prefill(self, static=False):
        # TODO: not support multi batch
        job = SHJob()
        K_ = self.tensor_in_list[0].shape[1]
        self.tensor_out_list[0].shape = [
            self.tensor_in_list[0].shape[0], self.tensor_in_list[0].shape[2] // 16, self.tensor_in_list[0].shape[1], 16, 16
        ]
        self.ctx.out_list[0].shape = self.tensor_out_list[0].shape
        self.ctx.prefill_mode = 'M7'
        if 'rope_batch' in self.attrs:
            if self.attrs['rope_batch'] in [7, 11] and K_ >= 8:
                self.ctx.prefill_mode = 'M7'
            elif self.attrs['rope_batch'] in [7, 11] and K_ < 8:
                self.ctx.prefill_mode = 'M8'
            elif self.attrs['rope_batch'] == 13:
                self.ctx.prefill_mode = 'M7'
                self.ctx.past_valid_len = 0
        self.tensor_out_list[0].addr = 0
        self.ctx.out_list[0].addr = 0
        # self.ctx.core_num = 1
        limit = 64
        job_ = self.prefill_page(limit)
        job._job(job_)
        return job

    def prefill_chunk(self):
        # TODO: not support multi batch
        job = SHJob()
        K_ = self.tensor_in_list[0].shape[1]
        self.tensor_out_list[0].shape = [
            self.tensor_in_list[0].shape[0], self.tensor_in_list[0].shape[2] // 16, self.tensor_in_list[0].shape[1], 16, 16
        ]
        self.ctx.out_list[0].shape = self.tensor_out_list[0].shape
        if K_ >= 8:
            self.ctx.prefill_mode = 'M9'
        elif K_ < 8:
            self.ctx.prefill_mode = 'M10'
        self.tensor_out_list[0].addr = 0
        self.ctx.out_list[0].addr = 0
        past_valid_len = Var('op_past_valid', SHType.int32)
        job._addr_init(past_valid_len, self.tensor_in_list[-2].addr, 0, self.tensor_in_list[-2].tcm_region)
        self.ctx.past_valid_len = past_valid_len
        # self.ctx.core_num = 1
        limit = 64
        job_ = self.prefill_page(limit)

        job._job(job_)
        return job

    def prefill_page(self, limit):
        M = self.tensor_in_list[0].shape[2]
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = RopeKTokenPrefTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        ctx_loops.core_num = L2.CORE_NUM
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, RopeKTokenPrefKernels, RopeKTokenPrefBarriers)
        ctx_rest.loops_i = ctx_loops.loops - 1
        ctx_rest.core_num = (M % limit) // 16
        rest_kbolck, vars_rest = self.gen_kernels(ctx_rest, RopeKTokenPrefKernels, RopeKTokenPrefBarriers)
        """ pipeline barrier """
        kblock_loops, rest_kbolck, sync_kernel = RopeKTokenPrefBarriers(kblock_loops, rest_kbolck).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [kblock_loops, rest_kbolck],
            [vars_loops, vars_rest],
            addr_gens,
            M,
            limit,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def decoder_core(self, kblock_n16, vars_n16):
        valid_len, past_addr, loops, i, m = [self.ctx.valid_len, self.ctx.past_addr, self.ctx.tile, self.ctx.loops_key0, self.ctx.loops_i]
        """ gen job """
        job = SHJob()
        for key in kblock_n16.load_kernels.keys():
            job._fn(kblock_n16.load_kernels[key])
        for key in kblock_n16.compute_kernels.keys():
            job._fn(kblock_n16.compute_kernels[key])
        with job._for(i, 0, i < loops, 1):
            if 'test_rope' in self.attrs and self.attrs['test_rope'] is True:
                past_addr_ptr = Var('past_addr_ptr', SHType.int32)
                job._addr_init(past_addr_ptr, self.tensor_in_list[-4].addr, i+m*self.ctx.tile)
                job._var_init(past_addr, past_addr.dtype, past_addr_ptr*self.tensor_in_list[3].shape[-3]*16*16*self.tensor_in_list[3].ele_bytes)
            else:
                job._addr_init(past_addr, self.tensor_in_list[3].addr, i+m*self.ctx.tile)
            job._addr_init(valid_len, self.tensor_in_list[-2].addr, i+m*self.ctx.tile, self.tensor_in_list[-2].tcm_region)
            for var in vars_n16:
                if hasattr(var, 'addr'):
                    job.loading_variable([var], [var.addr])
                else:
                    job._var_init(var.label, var.dtype, var.value)
            for key in kblock_n16.store_kernels.keys():
                job._fn(kblock_n16.store_kernels[key])
        job.scalar_wait(False, kblock_n16.kernels[list(kblock_n16.kernels.keys())[-1]].sbarrier)
        job.scalar_set(self.sbarrier)
        return job

    def decoder_batch_tiling(self, GenKernels, SetBarriers):
        # suuport K' > 64, K'=80 , M 16 align
        valid_len = Var('current_valid_len', SHType.int32)
        self.ctx.valid_len = valid_len
        past_addr = Var('current_past_addr', SHType.int32)
        self.ctx.past_addr = past_addr
        i = Var("loops_i", dtype=SHType.int32)
        M = self.tensor_in_list[0].shape[2]
        self.ctx.loops_key0 = i
        self.ctx.loops_key1 = 0
        limit = 16
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = RopeKDcodTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        dcod_loops = GenKernels(ctx_loops)
        dcod_loops.store_mode = 'not16multi'
        kblock_loops_, vars_loops = dcod_loops.make()
        kblock_loops = SetBarriers(kblock_loops_).make()
        self.ctx.tile = ctx_loops.tile
        self.ctx.loops_i = ctx_loops.loops_i

        ctx_rest.loops_i = ctx_loops.loops-1
        dcod_rest = GenKernels(ctx_rest)
        dcod_rest.store_mode = 'not16multi'
        rest_kbolck_, vars_rest = dcod_rest.make()
        rest_kbolck = SetBarriers(rest_kbolck_).make()
        """ set barrier """
        loops_barrier = self.sbarrier
        kblock_loops.kernels[list(
            kblock_loops.kernels.keys())[0]].wbarrier.extend(loops_barrier)

        if rest_kbolck is not None:
            rest_kbolck.kernels[list(
                kblock_loops.kernels.keys())[0]].wbarrier.extend(loops_barrier)
        else:
            rest_kbolck = kblock_loops
        """ gen job """
        job = SHJob()
        job_ = self.gen_jobs(self.decoder_core, [kblock_loops, rest_kbolck], [vars_loops, vars_rest], addr_gens, M, limit, True, True)
        job._job(job_)
        return job

    def decoder_batch_core(self, kblock_n16, vars_n16):
        M = self.tensor_in_list[0].shape[2]
        """ gen job """
        job = SHJob()
        for var in vars_n16:
            if hasattr(var, 'addr'):
                job.loading_variable([var], [var.addr])
            else:
                job._var_init(var.label, var.dtype, var.value)
        for key in kblock_n16.load_kernels.keys():
            job._fn(kblock_n16.load_kernels[key])
        for key in kblock_n16.compute_kernels.keys():
            job._fn(kblock_n16.compute_kernels[key])
        for key in kblock_n16.prestore_kernels.keys():
            if KN.Rope.dlt_pad in kblock_n16.prestore_kernels.keys():
                if key == KN.Rope.dlt_pad:
                    with job._if(M < 32):
                        job._fn(kblock_n16.prestore_kernels[key])
                elif key == 'rdma_ids_dlt_pad':
                    with job._if(M < 32):
                        job._fn(kblock_n16.prestore_kernels[key])
                elif key == 'rdma_ids_dlt':
                    with job._else():
                        job._fn(kblock_n16.prestore_kernels[key])
                else:
                    job._fn(kblock_n16.prestore_kernels[key])
            else:
                job._fn(kblock_n16.prestore_kernels[key])
        for key in kblock_n16.store_kernels.keys():
            job._fn(kblock_n16.store_kernels[key])
        return job

    def decoder_batch_3(self, GenKernels, SetBarriers):
        # TILING M
        M = self.tensor_in_list[0].shape[2]
        K_ = self.tensor_in_list[0].shape[1]
        assert K_ <= 64, 'not support K_>64 ! (dlt lut index limit)'
        if K_ >= 16:
            limit = 64 * 16 // K_
        elif self.tensor_in_list[1].shape[-2] == 1:
            limit = 64
            self.ctx.core_num = 1
        else:
            limit = 64
        if K_ == 1:
            dlt_pad_addr = Var('dlt_pad_addr', SHType.int32)
            self.ctx.dlt_pad_addr = dlt_pad_addr
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = RopeKDcodTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        dcod_loops = GenKernels(ctx_loops)
        dcod_loops.store_mode = 'not16multi'
        kblock_loops_, vars_loops = dcod_loops.make2()
        kblock_loops = SetBarriers(kblock_loops_).make2()

        ctx_rest.loops_i = ctx_loops.loops - 1
        dcod_rest = GenKernels(ctx_rest)
        dcod_rest.store_mode = 'not16multi'
        rest_kbolck_, vars_rest = dcod_rest.make2()
        rest_kbolck = SetBarriers(rest_kbolck_).make2()
        """ set barrier """
        kblock_loops, rest_kbolck, sync_kernel = SetBarriers(kblock_loops, rest_kbolck).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen job """
        job = self.gen_jobs(self.decoder_batch_core, [kblock_loops, rest_kbolck], [vars_loops, vars_rest], addr_gens, M, limit, sync_kernel)
        return job

    def decoder(self):
        K_ = self.tensor_in_list[0].shape[1]
        self.ctx.core_num = L2.CORE_NUM
        self.ctx.decode_mode = 'M5'
        if 'rope_batch' in self.attrs:
            if self.attrs['rope_batch'] in [7] and K_ >= 8:
                if K_ <= 64:
                    self.ctx.decode_mode = 'M5'
                else:
                    self.ctx.decode_mode = 'M4'
            elif self.attrs['rope_batch'] in [7] and K_ < 8:
                self.ctx.decode_mode = 'M6'
            elif self.attrs['rope_batch'] in [11] and K_ >= 8:
                self.ctx.decode_mode = 'M11'
            elif self.attrs['rope_batch'] in [11] and K_ < 8:
                self.ctx.decode_mode = 'M12'
            elif self.attrs['rope_batch'] == 13:
                self.ctx.decode_mode = 'M13'
                self.ctx.past_valid_len = 0
        if self.ctx.decode_mode == 'M4':
            job = self.decoder_batch_tiling(RopeKBatchDcodKernels, RopeKBatchDcodBarriers)
        elif self.ctx.decode_mode in ['M5', 'M6', 'M11', 'M12', 'M13']:
            job = self.decoder_batch_3(RopeKBatchDcodKernels, RopeKBatchDcodBarriers)  # tiling
        else:
            assert False
        return job

    def shape_norm(self):
        if len(self.tensor_in_list[0].shape) == 5:
            # (tile_num, k', B, M, k16) -> (tile_num, k', B*M, k16)
            shape = self.tensor_in_list[0].shape
            self.tensor_in_list[0].reshape([*shape[:2], shape[2]*shape[3], shape[4]])
            self.ctx.in_list[0] = self.tensor_in_list[0]
        else:
            # (tile_num, k', B*M, k16)
            assert len(self.tensor_in_list[0].shape) == 4

    def lower(self):
        """ single tile lowering """
        self.shape_norm()
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager().alloc_space_seq(8)
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            self.ctx.var_dict = job.loading_variable(vars_list, self.vars_address)
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        stage_flag = self.tensor_in_list[-1].var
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
                    job._job(self.prefill_chunk())
            if self.sbarrier is not None:
                with job._else():
                    job.scalar_set(self.sbarrier)
        else:
            with job._if(stage_flag == 0):
                job._job(self.prefill())
            with job._if(stage_flag == 1):
                job._job(self.decoder())
            with job._if(stage_flag == 2):
                job._job(self.prefill_chunk())
        return job
