import numpy as np
from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, ReshapeManager, RemapCell
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, DepadKernels, DepadBarriers, DepadTiler
from AGOPS.operator_compiler.kernel import KlTDMA


class DepadTask(DLTTask):
    """ Depad One TIle
        (X, Y, Z) -> (X, Y_depad, Z)
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Depad
        self.ele_bytes      = self.tensor_in_list[0].ele_bytes
        self.init_context()
        self.ctx.limit      = 4 * L2.L2_GROUP_SIZE
    # yapf: enable

    def parse_depads(self, attribute):
        location = np.where(attribute['depads'])
        axis = int(location[0])
        depad_location = int(location[1])
        depad_width = attribute['depads'][axis][depad_location]
        return axis, depad_width, depad_location

    def depad_l2_tiling(self):
        loops, tile, rest = DepadTiler(self.ctx).tile_limit(self.ctx.limit)
        ctx_loops, ctx_rest, addr_gens = DepadTiler(self.ctx).make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, DepadKernels, DepadBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, DepadKernels, DepadBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = DepadBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.ctx.out_list[0].shape[0],  # tiling H
            tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def depad_tcm(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        depad_src_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).depad(self.ctx.in_list[0].shape, self.ctx.out_list[0].shape)
        data_in_tnsr = self.ctx.in_list[0].clone(
            name='data_in_tensor',
            shape=self.ctx.out_list[0].shape,
            strides=depad_src_strides,
        )
        data_out_tnsr = self.ctx.out_list[0].clone(
            name='data_out_tnsr',
            shape=data_in_tnsr.shape,
        )
        """ kernel_gernerator """
        tdma_data = KlTDMA('tdma_data')
        tdma_data.construct([data_in_tnsr], [data_out_tnsr], {})
        """ barrier manager """
        if self.sbarrier is not None:
            tdma_data.set_sbarrier(self.sbarrier)
        """ gen jobs """
        job = SHJob()
        job._fn(tdma_data)
        return job

    def depad(self):
        if self.ctx.in_list[0].shape[1] * self.ctx.out_list[0].ele_bytes > self.ctx.limit:
            return self.depad_tcm()
        else:
            return self.depad_l2_tiling()

    def shape_norm(self):
        axis, depad_width, depad_loc = self.parse_depads(self.attrs)
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).pad_nlax([self.ctx.in_list[0].shape[1:]], [self.ctx.out_list[0].shape[1:]], axis - 1)
        self.ctx.in_list[0].reshape(ishape_l[0])
        self.ctx.out_list[0].reshape(oshape_l[0])

    def lower(self):
        self.shape_norm()
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.depad())
        return job
