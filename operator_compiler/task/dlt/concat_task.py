from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, ReshapeManager, RemapCell
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, ConcatKernels, ConcatBarriers, ConcatTiler, ConcatPadKernels, ConcatPadBarriers
from AGOPS.operator_compiler.kernel import KlTDMA
import copy


class ConcatTask(DLTTask):
    """ Concat
        (Tile_num, Batch, H, C'', W, C16) concat C''
        Tiling H.
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Concat
        self.ele_bytes      = self.tensor_out_list[0].ele_bytes
        self.init_context()
    # yapf: enable

    def concat_l2(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(2 * L2.L2_GROUP_SIZE).alloc_space_seq(3)
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(self.ctx, ConcatKernels, ConcatBarriers)
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.sbarrier is not None:
            kblock_loops.kernels[list(kblock_loops.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        job._job(self.gen_job(kblock_loops, vars_loops))
        return job

    def concat_l2_tiling(self, tiler, Kernels, Barriers):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ tiling tensors """
        self.out_data_tnsr = self.tensor_out_list[0]
        self.ele_bytes = self.tensor_out_list[0].ele_bytes
        tile = tiler.tile
        ctx_loops, ctx_rest, addr_gens = tiler.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, Kernels, Barriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, Kernels, Barriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = Barriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.tensor_out_list[0].shape[0],  # tiling H
            tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def concat_tcm(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        data_in_list = []
        data_out_list = []
        offset_addr = self.tensor_out_list[0].addr
        for i in range(len(self.tensor_in_list)):
            trans_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).concat(self.tensor_in_list[i].shape, self.tensor_out_list[0].shape)
            data_in_tnsr = self.tensor_in_list[i].clone(name='data_in_tensor',)
            data_in_list.append(data_in_tnsr)
            data_out_tnsr = self.tensor_out_list[0].clone(
                name='data_out_tnsr',
                shape=data_in_tnsr.shape,
                addr=offset_addr,
                strides=trans_strides,
            )
            data_out_list.append(data_out_tnsr)
            offset_addr += data_in_tnsr.shape[-1] * self.ele_bytes
        """ kernel_gernerator """
        """ gen jobs """
        job = SHJob()
        for i in range(len(self.tensor_in_list)):
            # for i in range(1):
            tdma_data = KlTDMA('tdma_data')
            tdma_data.construct([data_in_list[i]], [data_out_list[i]], {})
            """ barrier manager """
            if i == 0:
                if self.wbarrier is not None:
                    tdma_data.set_wbarrier(self.wbarrier)
                tdma_data.set_sbarrier([i])
            elif i == len(self.tensor_in_list) - 1:
                if self.sbarrier is not None:
                    tdma_data.set_sbarrier(self.sbarrier)
                tdma_data.set_wbarrier([i - 1])
            else:
                tdma_data.set_sbarrier([i])
                tdma_data.set_wbarrier([i - 1])
            job._fn(tdma_data)
        return job

    def concat_pad(self):
        # a_pad + b_pad -> (a+b)_pad
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(2 * L2.L2_GROUP_SIZE).alloc_space_seq(4)
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(self.ctx, ConcatPadKernels, ConcatPadBarriers)
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.sbarrier is not None:
            kblock_loops.kernels[list(kblock_loops.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        job._job(self.gen_job(kblock_loops, vars_loops))
        return job

    def concat(self):
        self.ctx.inputs_num = len(self.tensor_in_list)
        self.ctx.limit = 4 * L2.L2_GROUP_SIZE
        tiler = ConcatTiler(self.ctx)
        loops, tile, rest, can_tiling = tiler.tile_limit(self.ctx.limit)    # tiling shape[0]
        if "concat_valid_len" in self.attrs:  # TODO: check value, is pad necessary
            # return self.concat_pad()
            return self.concat_l2_tiling(tiler, ConcatPadKernels, ConcatPadBarriers)
        else:
            if not can_tiling:
                return self.concat_tcm()
            else:
                # return self.concat_l2()
                return self.concat_l2_tiling(tiler, ConcatKernels, ConcatBarriers)

    def shape_norm(self):
        tensor_in_shapes = []
        for i in range(len(self.tensor_in_list)):
            tensor_in_shapes.append(self.tensor_in_list[i].shape[1:])
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).concat(tensor_in_shapes, [self.tensor_out_list[0].shape[1:]], self.attrs['axis'] - 1)
        self.ctx.tensor_in_list = copy.deepcopy(self.tensor_in_list)  # keep ori shape info
        self.ctx.tensor_out_list = copy.deepcopy(self.tensor_out_list)
        for i in range(len(ishape_l)):
            self.tensor_in_list[i].reshape(ishape_l[i])
            self.ctx.in_list[i] = self.tensor_in_list[i]
        self.tensor_out_list[0].reshape(oshape_l[0])
        self.ctx.out_list[0] = self.tensor_out_list[0]

    def lower(self):
        self.shape_norm()
        """ single tile lowering """
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.concat())
        return job
