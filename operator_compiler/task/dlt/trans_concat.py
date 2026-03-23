from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, L2, NodeType, SHType, Var
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, VConcatBarriers, VBatchConcatKernels, VBatchConcatBarriers, ConcatDcodTiler, VTransTokenKernels, VTransTokenBarriers, VTransTokenTiler
from AGOPS.utility import KernelName as KN


class TransConcatTask(DLTTask):
    """ Trans Concat V

    Support:
        trans  : (64, K', M, K16)  → (64, M', K', M16, K16)
        concat : (64, K', 1, K16)  → (64, (M+1)//M16, K', M16, K16)
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.TransConcat
        self.init_context()

    def prefill_page(self):
        K_ = self.tensor_in_list[0].shape[1]
        if self.attrs['rope_batch'] == 7 and K_ >= 8:
            self.ctx.prefill_mode = 'M7'
        elif self.attrs['rope_batch'] == 7 and K_ < 8:
            self.ctx.prefill_mode = 'M8'
        self.ctx.tile = self.tensor_in_list[0].shape[-2]
        # self.ctx.core_num = L2.CORE_NUM

        job = SHJob()
        self.tensor_out_list[0].shape = [
            self.tensor_in_list[0].shape[0], self.tensor_in_list[0].shape[2] // 16, self.tensor_in_list[0].shape[1], 16, 16
        ]
        self.ctx.out_list[0].shape = self.tensor_out_list[0].shape

        self.tensor_out_list[0].addr = 0
        self.ctx.out_list[0].addr = 0

        limit = 64
        job_ = self.prefill_page_pipeline(limit)
        job._job(job_)
        return job

    def prefill_page_pipeline(self, limit):
        M = self.tensor_in_list[0].shape[2]
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = VTransTokenTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        ctx_loops.core_num = L2.CORE_NUM
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, VTransTokenKernels, VTransTokenBarriers)
        ctx_rest.loops_i = ctx_loops.loops - 1
        ctx_rest.core_num = (M % limit) // 16
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, VTransTokenKernels, VTransTokenBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = VTransTokenBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            M,
            limit,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def prefill(self, static=False):
        job = SHJob()
        self.tensor_out_list[0].shape = [
            self.tensor_in_list[0].shape[0], self.tensor_in_list[0].shape[2] // 16, self.tensor_in_list[0].shape[1], 16, 16
        ]
        self.ctx.out_list[0].shape = self.tensor_out_list[0].shape
        job_ = self.prefill_page()
        job._job(job_)
        return job

    def decoder_core(self, kblock_n16, vars_n16):
        valid_len, past_addr, loops, i, m = [self.ctx.valid_len, self.ctx.past_addr, self.ctx.tile, self.ctx.loops_key0, self.ctx.loops_i]
        """ gen job """
        job = SHJob()
        kblock_n16.kernels[list(kblock_n16.load_kernels.keys())[-1]].sbarrier = [13]
        for key in kblock_n16.load_kernels.keys():
            job._fn(kblock_n16.load_kernels[key])
        with job._for(i, 0, i < loops, 1):
            out_addr_ptr = Var('out_addr_ptr', SHType.int32)
            job._addr_init(out_addr_ptr, self.tensor_in_list[1].addr, 0, self.tensor_in_list[1].tcm_region)
            job._addr_init(past_addr, out_addr_ptr, i + m * self.ctx.tile)
            job._addr_init(valid_len, self.tensor_in_list[-2].var, i + m * self.ctx.tile, self.tensor_in_list[-2].tcm_region)
            for var in vars_n16:
                if hasattr(var, 'addr'):
                    job.loading_variable([var], [var.addr])
                else:
                    job._var_init(var.label, var.dtype, var.value)
            kblock_n16.kernels[list(kblock_n16.store_kernels.keys())[0]].wbarrier = [13]
            kblock_n16.kernels[list(kblock_n16.store_kernels.keys())[-1]].sbarrier = [13]
            for key in kblock_n16.store_kernels.keys():
                job._fn(kblock_n16.store_kernels[key])
        job.scalar_wait(False, [13])
        job.scalar_set(self.sbarrier)
        return job

    def decoder_batch_tiling2(self, GenKernels, SetBarriers):
        # support k'>64
        past_addr = Var('current_past_addr', SHType.int32)
        self.ctx.past_addr = past_addr
        valid_len = Var('current_valid_len', SHType.int32)
        self.ctx.valid_len = valid_len
        M = self.tensor_in_list[0].shape[2]
        i = Var("loops_i", dtype=SHType.int32)
        self.ctx.loops_key0 = i
        self.ctx.loops_key1 = 0
        limit = 16
        self.ctx.tile = limit
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = ConcatDcodTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        dcod_loops = GenKernels(ctx_loops)
        dcod_loops.store_mode = 'not16multi'
        kblock_loops_, vars_loops = dcod_loops.make3()
        kblock_loops = SetBarriers(kblock_loops_).make()
        self.ctx.loops_i = ctx_loops.loops_i

        ctx_rest.loops_i = ctx_loops.loops - 1
        dcod_rest = GenKernels(ctx_rest)
        dcod_rest.store_mode = 'not16multi'
        kblock_rest_, vars_rest = dcod_rest.make3()
        kblock_rest = SetBarriers(kblock_rest_).make()
        """ set barrier """
        loops_barrier = self.sbarrier
        kblock_loops.kernels[list(kblock_loops.kernels.keys())[0]].wbarrier.extend(loops_barrier)

        if kblock_rest is not None:
            kblock_rest.kernels[list(kblock_loops.kernels.keys())[0]].wbarrier.extend(loops_barrier)
        else:
            kblock_rest = kblock_loops
        """ gen job """
        job = SHJob()
        job_ = self.gen_jobs(self.decoder_core, [kblock_loops, kblock_rest], [vars_loops, vars_rest], addr_gens, M, limit, True, True)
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

    def decoder_batch_tiling(self, GenKernels, SetBarriers):
        # TILING M
        M = self.tensor_in_list[0].shape[2]
        K_ = self.tensor_in_list[0].shape[1]
        if K_ >= 8:
            limit = 64 * 16 // K_
            assert K_ <= 64, 'not support K_>64 ! (dlt lut index limit)'
        else:
            limit = 128
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = ConcatDcodTiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        ctx_loops.loops_i = Var("i", dtype=SHType.int32)
        dcod_loops = GenKernels(ctx_loops)
        kblock_loops_, vars_loops = dcod_loops.make2()
        kblock_loops = SetBarriers(kblock_loops_).make()

        ctx_rest.loops_i = ctx_loops.loops - 1
        dcod_rest = GenKernels(ctx_rest)
        kblock_rest_, vars_rest = dcod_rest.make2()
        kblock_rest = SetBarriers(kblock_rest_).make()
        """ set barrier """
        loops_kblock, rest_kbolck, sync_kernel = SetBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen job """
        job = self.gen_jobs(self.decoder_batch_core, [loops_kblock, rest_kbolck], [vars_loops, vars_rest], addr_gens, M, limit, sync_kernel)
        return job

    def decoder(self):
        K_ = self.tensor_in_list[0].shape[1]
        self.ctx.decode_mode = 'M0'
        if self.attrs['rope_batch'] == 11:
            self.ctx.decode_mode = 'M11'
            job = self.decoder_batch_tiling(VBatchConcatKernels, VBatchConcatBarriers)
        elif K_ <= 64:
            job = self.decoder_batch_tiling(VBatchConcatKernels, VBatchConcatBarriers)
        else:
            job = self.decoder_batch_tiling2(VBatchConcatKernels, VConcatBarriers)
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
        self.ctx.tmp_space_l = BufManager(L2.L2_GROUP_SIZE).alloc_space_seq(8)
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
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
                    job._job(self.prefill())
            if self.sbarrier is not None:
                with job._else():
                    job.scalar_set(self.sbarrier)
        else:
            with job._if(stage_flag == 0):
                job._job(self.prefill())
            with job._if(stage_flag == 1):
                job._job(self.decoder())
            with job._if(stage_flag == 2):
                job._job(self.prefill())
        return job
