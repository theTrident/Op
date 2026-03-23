from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, L2, NodeType, ParallelDataMap
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, ResizeKernels, ResizeBarriers, ResizeTiler


class ResizeTask(DLTTask):
    """ Resize
        (Tile_num, Batch, H, C'', W, C16) -> (Tile_num, Batch, H*scalar, C'', W*scalar, C16)
        Tiling H.
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Resize
        self.init_context()
    # yapf: enable

    def resize_(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(4 * L2.L2_GROUP_SIZE).alloc_space_seq(2)
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(self.ctx, ResizeKernels, ResizeBarriers)
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.sbarrier is not None:
            kblock_loops.kernels[list(kblock_loops.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        job._job(self.gen_job(kblock_loops, vars_loops))
        return job

    def resize(self):
        self.ctx.limit = 4 * L2.L2_GROUP_SIZE
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ tiling tensors """

        self.ctx.in_list[0] = self.tensor_in_list[0].clone(name=self.tensor_in_list[0].name,
                                                           shape=[1, *self.tensor_in_list[0].shape[1:]],
                                                           tile_map=ParallelDataMap(0, tile_num=1, tile_id_list=[0]))
        self.ctx.out_list[0] = self.tensor_out_list[0].clone(name=self.tensor_out_list[0].name,
                                                             shape=[1, *self.tensor_out_list[0].shape[1:]],
                                                             tile_map=ParallelDataMap(0, tile_num=1, tile_id_list=[0]))
        resize_tile = ResizeTiler(self.ctx)
        loops, tile, rest = resize_tile.tile_limit(self.ctx.limit)
        ctx_loops, ctx_rest, addr_gens = resize_tile.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, ResizeKernels, ResizeBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, ResizeKernels, ResizeBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = ResizeBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.tensor_in_list[0].shape[2],  # tiling H
            tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def lower(self):
        """ single tile lowering """
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.resize())
        return job
