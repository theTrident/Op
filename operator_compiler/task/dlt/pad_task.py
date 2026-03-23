import numpy as np
from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, ReshapeManager, RemapCell, SHTensor, BufferType, SHType, Var
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, PadKernels, PadBarriers, PadTiler
from AGOPS.operator_compiler.kernel import KlTDMA, KlDLT, KlWDMA


class PadTask(DLTTask):
    """ Pad
        (X, Y, Z) -> (X, Y_pad, Z)
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Pad
        self.init_context()
        self.ele_bytes      = self.tensor_out_list[0].ele_bytes
        self.ctx.limit      = 4 * L2.L2_GROUP_SIZE
    # yapf: enable

    def parse_pads(self, attribute):
        location = np.where(attribute['pads'])
        axis = int(location[0])
        pad_location = int(location[1])
        pad_width = attribute['pads'][axis][pad_location]
        return axis, pad_width, pad_location

    def pad_l2(self):
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(self.ctx, PadKernels, PadBarriers)
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.sbarrier is not None:
            kblock_loops.kernels[list(kblock_loops.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        job._job(self.gen_job(kblock_loops, vars_loops))
        return job

    def pad_x_tiling(self, tiler):
        ctx_loops, ctx_rest, addr_gens = tiler.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, PadKernels, PadBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, PadKernels, PadBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = PadBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.ctx.out_list[0].shape[0],  # tiling X
            tiler.tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def pad_y_tiling(self, tiler):
        # tiling x=1, y=tile*loops+rest
        self.ctx.loops = tiler.loops
        self.ctx.tile = tiler.tile
        self.ctx.rest = tiler.rest
        self.ctx.j_label = 'j'
        j = Var(self.ctx.j_label, dtype=SHType.int32)
        ctx_loops, ctx_rest, addr_gens = tiler.make_tensors_y()
        """ gen kernels """
        ctx_loops.attrs['tiling_mode'] = 'tiling_y_loops'
        ctx_rest.attrs['tiling_mode'] = 'tiling_y_rest'
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, PadKernels, PadBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, PadKernels, PadBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = PadBarriers(kblock_loops, kblock_rest).single_pipeline([13], [13])
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.ctx.out_list[0].shape[1],  # tiling Y
            tiler.tile,
            None,
        )
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        loops_j = job._var_init('loops_j', SHType.int32, self.ctx.out_list[0].shape[0])
        job.scalar_set([14])
        with job._for(j, 0, j < loops_j, 1):
            job.scalar_wait(False, [14])
            job.scalar_set([13])
            job._job(pipeline_job)
            job.scalar_wait(False, [13])
            job.scalar_set([14])
        job.scalar_wait(False, [14])
        if self.sbarrier is not None:
            job.scalar_set(self.sbarrier)
        return job

    def pad_tcm(self):
        assert self.ctx.in_list[0].shape[-1] * self.ele_bytes % 128 == 0
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        pad_dst_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).pad(self.ctx.in_list[0].shape, self.ctx.out_list[0].shape)
        imm_dst_len, imm_dst_str, offset = RemapCell(self.ele_bytes, L2.DMA_UNITS).imm_gen(self.ctx.in_list[0].shape, self.ctx.out_list[0].shape)
        data_in_tnsr = self.ctx.in_list[0].clone(name='data_in_tensor',)
        data_out_tnsr = self.ctx.out_list[0].clone(
            name='data_out_tnsr',
            shape=data_in_tnsr.shape,
            strides=pad_dst_strides,
        )
        immgen_shape = [data_in_tnsr.shape[0], self.ctx.out_list[0].shape[1] - data_in_tnsr.shape[1], data_in_tnsr.shape[2]]
        imm_gen_l2_in = SHTensor(name='imm_gen_l2_in', dtype=data_in_tnsr.dtype, shape=immgen_shape, addr=0, location=BufferType.L2, strides=None)
        imm_gen_l2_out = imm_gen_l2_in.clone(name='imm_gen_l2_out',)
        imm_gen_tcm = data_out_tnsr.clone(
            name='imm_gen_tcm',
            shape=immgen_shape,
            addr=data_out_tnsr.addr + offset[0],
            strides=[imm_dst_len, imm_dst_str],
        )
        """ kernel_gernerator """
        tdma_data = KlTDMA('tdma_data')
        tdma_data.construct([data_in_tnsr], [data_out_tnsr], {})
        if 'pad_value' in self.attrs:
            pad_value = self.attrs['pad_value']
        else:
            pad_value = 0
        pad_imm = KlDLT('pad_imm')
        pad_imm.construct([imm_gen_l2_in], [imm_gen_l2_out], {
            'dlt_mode': 'imm_gen',
            'imm_value': pad_value,
        })
        wdma_data = KlWDMA('wdma_data')
        wdma_data.construct([imm_gen_l2_out], [imm_gen_tcm], {})
        """ barrier manager """
        tdma_data.set_sbarrier([0])
        pad_imm.set_sbarrier([1])
        wdma_data.set_wbarrier([0, 1])
        if self.sbarrier is not None:
            wdma_data.set_sbarrier(self.sbarrier)
        """ gen jobs """
        job = SHJob()
        job._fn(tdma_data)
        job._fn(pad_imm)
        job._fn(wdma_data)
        return job

    def pad(self):
        tiler = PadTiler(self.ctx)
        loops, tile, rest, can_tiling = tiler.tile_limit(self.ctx.limit)
        if not can_tiling:
            return self.pad_tcm()
        elif np.prod(self.ctx.out_list[0].shape[1:]) * self.ctx.out_list[0].ele_bytes <= self.ctx.limit:
            return self.pad_x_tiling(tiler)  # tiling X
        else:
            return self.pad_y_tiling(tiler)  # tiling Y

    def shape_norm(self):
        axis, pad_width, pad_loc = self.parse_pads(self.attrs)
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
        job._job(self.pad())
        return job
