import numpy as np
from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, ReshapeTools, L2, Var, NodeType
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, EmbeddingTiler, EmbeddingKernels, EmbeddingBarriers


class EmbedTask(DLTTask):
    """ Embeding LLAMA 7B 13B 70B

    Support:
        M==1 or M==4*n or M<=limit !! not support M>limit and M != 4*n !!
        M > 128: tiling M, 128*loops + rest. (gather fill param limit)

        M=16*n: 64,MAX,K'pad,K16 -> RDMA gather -> 64,M,K'depad,K16 -> 4core dlt trans ->64,K',M,K16 -> WDMA remap
        M=4*n: 64,MAX,K'pad,K16 -> RDMA gather -> 64,M,K'depad,K16 -> 1core dlt trans ->64,K',M,K16 -> WMDA remap(tiling)
        M<=128,M!=4*n: 64,MAX,K'pad,K16 -> RDMA gather -> 64,M,K'depad,K16 -> 1core dlt trans ->64,K',M,K16 -> WMDA remap
        M=1: 64,MAX,K -> RDMA gather -> 64,1,K -> WDMA -> 64,1,K

        7B:
            input K'=4, output K'=4. 
        13B:
            input K'=8, output K'=5.
        70B:
            input K'=8, output K'=8.
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.in_data_tnsr   = self.tensor_in_list[0]
        self.index_tnsr     = self.tensor_in_list[1]
        self.out_data_tnsr  = self.tensor_out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.reshape        = ReshapeTools(self.ele_bytes)
        self.node_type      = NodeType.Embed
        self.init_context()
    # yapf: enable

    def M_belove_limit(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(4 * L2.L2_GROUP_SIZE).alloc_space_seq(2)
        """ gen kernels """
        kblock, vars = self.gen_kernels(self.ctx, EmbeddingKernels, EmbeddingBarriers)
        """ gen pipeline jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.sbarrier is not None:
            kblock.kernels[list(kblock.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        pipeline_job = self.gen_job(kblock, vars)
        job._job(pipeline_job)
        return job

    def M_above_limit(self, limit=128, mode='1core'):
        self.ctx.core_mode = mode
        M = self.index_tnsr.shape[1]
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(4 * L2.L2_GROUP_SIZE).alloc_space_seq(2)
        """ tiling tensors """
        embedding_tiler = EmbeddingTiler(self.ctx)
        embedding_tiler.mode = mode
        ctx_loops, ctx_rest, addr_gens = embedding_tiler.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, EmbeddingKernels, EmbeddingBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, EmbeddingKernels, EmbeddingBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = EmbeddingBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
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

    def M4(self, limit):
        return self.M_above_limit(limit, '1core')

    def M16(self, limit):
        return self.M_above_limit(limit, '4core')

    def M1(self):
        ids = Var('ids', self.index_tnsr.dtype, 0)
        M = self.index_tnsr.shape[1]  # valid = 1
        axis = 1
        buf_limit = 8 * L2.L2_GROUP_SIZE
        tmp_space_l = BufManager(buf_limit).alloc_space_seq(1)
        """ gen tensor"""
        data_1tile_tcm = self.in_data_tnsr.clone(
            name='data_1tile_tcm',
            shape=self.reshape.slice_0(
                self.reshape.split_0(self.in_data_tnsr.shape, self.in_data_tnsr.tile_map.axis, self.in_data_tnsr.tile_map.tile_num), axis,
                1),  # M = 1
            addr=self.in_data_tnsr.addr + ids * np.prod(self.in_data_tnsr.shape[axis + 1:]) * self.ele_bytes,
            strides=None,
        )
        data_4core = data_1tile_tcm.clone(
            name='data_4core',
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        dlt_1core = self.out_data_tnsr.clone(
            name='dlt_1core',
            addr=data_4core.addr,
            loc=data_4core.loc,
            shape=data_1tile_tcm.shape,
            strides=None,
        )
        out_1tile_tcm = self.out_data_tnsr.clone(
            name='out_1tile_tcm',
            shape=dlt_1core.shape,
        )
        """ gen kernel """
        rdma_kn = KlRDMA('RDMA')
        rdma_kn.construct(
            [data_1tile_tcm],
            [data_4core],
            {},
        )
        wdma_kn = KlWDMA('WDMA')
        wdma_kn.construct(
            [dlt_1core],
            [out_1tile_tcm],
            {},
        )
        kn_list = [rdma_kn, wdma_kn]
        """ set barrier """
        kn_list[0].set_sbarrier([1])
        kn_list[1].set_wbarrier([1])
        if self.sbarrier is not None:
            kn_list[-1].set_sbarrier(self.sbarrier)
        """gen jobs"""
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        job._addr_init(ids, self.index_tnsr.addr, reg_region=self.index_tnsr.tcm_region)
        job._fn(rdma_kn)
        job._fn(wdma_kn)
        return job

    def task_jobs(self):
        limit = 128  # fill param limit
        job = SHJob()
        M = self.index_tnsr.shape[1]
        # if isinstance(self.index_tnsr.shape[1], int):
        #     M = job._var_init('M', SHType.int32, self.index_tnsr.shape[1])
        # else:
        #     M = self.index_tnsr.shape[1]
        if isinstance(M, int):
            if M == 1:
                job._job(self.M1())  # M=1
            elif M % 16 == 0:
                job._job(self.M16(limit))  # M>=16 M=16*n
            elif M % 4 == 0:
                job._job(self.M4(limit))  # M>=4 M=4*n
            elif M <= limit:
                job._job(self.M_belove_limit())  # M<=limit M!=4*n, M supports any value less than limit
        else:
            with job._if(M == 1):
                job._job(self.M1())  # M=1
            with job._elif(M % 16 == 0):
                job._job(self.M16(limit))  # M>=16 M=16*n
            with job._elif(M % 4 == 0):
                job._job(self.M4(limit))  # M>=4 M=4*n
            with job._elif(M <= limit):
                job._job(self.M_belove_limit())  # M<=limit M!=4*n, M supports any value less than limit
        return job

    def lower(self):
        """ single tile lowering """
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.task_jobs())
        return job
