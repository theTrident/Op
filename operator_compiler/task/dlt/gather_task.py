from AGOPS.operator_compiler.task.dlt.embeding_task import EmbedTask
from AGOPS.utility import ReshapeManager, L2, NodeType, SHJob, SHType
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, GatherTiler, GatherBarriers, GatherKernels, GatherDLTKernels, GatherDLTBarriers
import copy


class GatherTask(EmbedTask):

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Gather
        self.init_context()
    # yapf: enable

    def M4(self, limit=128, mode='1core'):
        # TODO: 4core failed
        # RDMA gather
        self.ctx.core_mode = mode
        M = self.index_tnsr.shape[1]
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(4 * L2.L2_GROUP_SIZE).alloc_space_seq(2)
        """ tiling tensors """
        gather_tiler = GatherTiler(self.ctx)
        gather_tiler.mode = mode
        ctx_loops, ctx_rest, addr_gens = gather_tiler.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, GatherKernels, GatherBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, GatherKernels, GatherBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = GatherBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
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

    def gather_dlt(self,  limit=128, mode='1core'):
        K_ = self.ctx.out_list[0].shape[0] // self.ctx.out_list[0].tile_map.tile_num
        # only support M % 4 == 0
        assert self.ctx.in_list[1].dtype == SHType.uint16, "when K_base 16 align, index dtype must be uint16"
        assert self.ctx.in_list[0].size <= L2.L2_GROUP_SIZE*6*self.ctx.in_list[0].tile_map.tile_num, "input0 too big!"
        assert K_ <= 128, "not support K_>128"  # when K'=128, limit=16 == mini limit
        if K_ >= 16:
            limit = 128 // (K_//16)
        self.ctx.core_mode = mode
        M = self.index_tnsr.shape[1]
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(1 * L2.L2_GROUP_SIZE).alloc_space_seq(8)
        """ tiling tensors """
        gather_tiler = GatherTiler(self.ctx)
        gather_tiler.mode = mode
        ctx_loops, ctx_rest, addr_gens = gather_tiler.make_tensors(limit)
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, GatherDLTKernels, GatherDLTBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, GatherDLTKernels, GatherDLTBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = GatherDLTBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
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

    def shape_norm(self):
        tensor_in_shapes = []
        for i in range(len(self.tensor_in_list)):
            tensor_in_shapes.append(self.tensor_in_list[i].shape)
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).gather(tensor_in_shapes, [self.tensor_out_list[0].shape], self.attrs['axis'])
        self.ctx.tensor_in_list = copy.deepcopy(self.tensor_in_list)  # keep ori shape info
        self.ctx.tensor_out_list = copy.deepcopy(self.tensor_out_list)
        for i in range(len(ishape_l)):
            self.tensor_in_list[i].reshape(ishape_l[i])
            self.ctx.in_list[i] = self.tensor_in_list[i]
        self.tensor_out_list[0].reshape(oshape_l[0])
        self.ctx.out_list[0] = self.tensor_out_list[0]

    def lower(self):
        """ single tile lowering """
        """ gen jobs """

        self.shape_norm()
        limit = 128  # fill param limit
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)

        M = self.index_tnsr.shape[1]
        if (self.ctx.out_list[0].shape[-1] * self.ctx.out_list[0].ele_bytes) % L2.DMA_UNITS == 0:
            assert self.ctx.in_list[1].dtype == SHType.uint32, "when K_base 64 align, index dtype must be uint32"
            if isinstance(M, int):
                if M == 1:
                    job._job(self.M1())  # M=1
                elif M % 4 == 0:
                    job._job(self.M4())
            else:
                with job._if(M == 1):
                    job._job(self.M1())  # M=1
                with job._elif(M % 4 == 0):
                    job._job(self.M4())
        
        elif (self.ctx.out_list[0].shape[-1] * self.ctx.out_list[0].ele_bytes) % L2.DLT_UNITS == 0:
            job._job(self.gather_dlt())
        else:
            assert False, f"K_base {self.ctx.out_list[0].shape[-1]} size not 16 or 128 align ! "
        return job
