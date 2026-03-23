import copy
import numpy as np
from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, ReshapeTools, L2, NodeType, RemapCell, Expr
from AGOPS.operator_compiler.kernel import KlTDMA, KlRDMA, KlWDMA, KlDLT
from AGOPS.operator_compiler.task.dlt.schedule import BufManager, TransKernels, TransBarriers, TransTiler, Trans0213Tiler, Trans0213Kernels, Trans0213Barriers


class TransposeTask(DLTTask):
    """ Transpose
        (0,3,1,2,4,5): (Tile_num, Batch, H, C'', W, C16) -> (Tile_num, C'', Batch, H, W, C16)
        (0,2,3,1,4,5): (Tile_num, C'', Batch, H, W, C16) -> (Tile_num, Batch, H, C'', W, C16)
        (0, 2, 1, 3):  (64, TOKEN_LEN, 4, 16) -> (64, 4, TOKEN_LEN, 16)
        (0, 2, 1): (X, Y, Z) -> (X, Z, Y)
        (1,0,3,2): (N, X, Y, Z) -> (X, N, Z, Y)
        Generalization & big shape is not supported now.
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.in_data_tnsr   = copy.deepcopy(self.tensor_in_list[0])
        self.out_data_tnsr  = copy.deepcopy(self.tensor_out_list[0])
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.reshape        = ReshapeTools(self.ele_bytes)
        self.node_type      = NodeType.Transpose
        self.init_context()
    # yapf: enable

    def trans_l2(self, dlt_src_strides, dlt_dst_strides, attrs={}, dma_src_strides=None, dma_dst_strides=None):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen tensors """
        data_in_1tile = self.in_data_tnsr.clone(
            name='data_in_1tile',
            shape=self.reshape.split_0(
                self.in_data_tnsr.shape,
                self.in_data_tnsr.tile_map.axis,
                self.in_data_tnsr.tile_map.tile_num,
            ),
            strides=dma_src_strides,
        )
        data_in_1core_ = data_in_1tile.clone(
            name='data_in_1core_',
            addr=self.ctx.tmp_space_l[0].addr,
            loc=self.ctx.tmp_space_l[0].loc,
            strides=None,
        )
        data_in_1core = data_in_1core_.clone(
            name='data_in_1core',
            strides=dlt_src_strides,
        )
        data_out_1core = data_in_1core.clone(
            name='data_out_1core',
            addr=self.ctx.tmp_space_l[1].addr,
            loc=self.ctx.tmp_space_l[1].loc,
            strides=dlt_dst_strides,
        )
        data_out_1core_ = data_out_1core.clone(
            name='data_out_1core_',
            strides=None,
        )
        data_out_1tile = self.out_data_tnsr.clone(
            name='data_out_1tile',
            shape=data_in_1tile.shape,
            strides=dma_dst_strides,
        )
        """ kernel_gernerator """
        rdma_data = KlRDMA('rdma_data')
        rdma_data.construct([data_in_1tile], [data_in_1core_], {})
        dlt_data = KlDLT('dlt_data')
        dlt_data.construct([data_in_1core], [data_out_1core], attrs)
        wdma_data = KlWDMA('wdma_data')
        wdma_data.construct([data_out_1core_], [data_out_1tile], {})
        """ barrier manager """
        rdma_data.set_sbarrier([1])
        dlt_data.set_wbarrier([1])
        dlt_data.set_sbarrier([2])
        wdma_data.set_wbarrier([2])
        if self.sbarrier is not None:
            wdma_data.set_sbarrier(self.sbarrier)
        """ gen jobs """
        job = SHJob()
        job._fn(rdma_data)
        job._fn(dlt_data)
        job._fn(wdma_data)
        return job

    def trans_tdma(self, src_strides, dst_strides, attrs={}):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        data_in_tnsr = self.in_data_tnsr.clone(
            name='data_in_tensor',
            shape=self.reshape.split_0(
                self.in_data_tnsr.shape,
                self.in_data_tnsr.tile_map.axis,
                self.in_data_tnsr.tile_map.tile_num,
            ),
            strides=src_strides,
        )
        data_out_tnsr = self.out_data_tnsr.clone(
            name='data_out_tnsr',
            shape=data_in_tnsr.shape,
            strides=dst_strides,
        )
        """ kernel_gernerator """
        tdma_data = KlTDMA('tdma_data')
        tdma_data.construct([data_in_tnsr], [data_out_tnsr], attrs)
        """ barrier manager """
        if self.sbarrier is not None:
            tdma_data.set_sbarrier(self.sbarrier)
        """ gen jobs """
        job = SHJob()
        job._fn(tdma_data)
        return job

    def trans0213_l2(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen tensors """
        trans_src_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).trans_0213([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
            self.in_data_tnsr.shape[3],
        ], 'src')
        return self.trans_l2(trans_src_strides, None, {})

    def trans0213_tiling(self, trans_tile):
        ctx_loops, ctx_rest, addr_gens = trans_tile.make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, Trans0213Kernels, Trans0213Barriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, Trans0213Kernels, Trans0213Barriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = Trans0213Barriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.in_data_tnsr.shape[1],  # tiling shape 1
            trans_tile.tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def trans0213_tdma(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        trans_src_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).trans_0213([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
            self.in_data_tnsr.shape[3],
        ], 'src')
        return self.trans_tdma(trans_src_strides, None)

    def trans0213(self):
        job = SHJob()
        self.ctx.limit = 4 * L2.L2_GROUP_SIZE
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ tiling tensors """
        self.out_data_tnsr = self.out_data_tnsr
        self.ele_bytes = self.out_data_tnsr.ele_bytes
        self.ctx.in_list[0] = self.in_data_tnsr.clone(name=self.in_data_tnsr.name, shape=self.in_data_tnsr.shape, tile_map=self.in_data_tnsr.tile_map)
        self.ctx.out_list[0] = self.out_data_tnsr.clone(name=self.out_data_tnsr.name,
                                                        shape=self.out_data_tnsr.shape,
                                                        tile_map=self.out_data_tnsr.tile_map)
        M = self.in_data_tnsr.shape[1]
        trans_tile = Trans0213Tiler(self.ctx)
        loops, tile, rest, tiling_succeed = trans_tile.tile_limit(self.ctx.limit)
        if isinstance(M, Expr):
            with job._if((self.ctx.in_list[0].size // self.ctx.in_list[0].tile_map.tile_num) <= self.ctx.limit):
                job._job(self.trans0213_l2())
            with job._else():
                # if (shape3*ele)%128 != 0, M must 4 align, 16 align is better for tiling
                job._job(self.trans0213_tiling(trans_tile))
        else:
            if (self.ctx.in_list[0].size // self.ctx.in_list[0].tile_map.tile_num) <= self.ctx.limit:
                job._job(self.trans0213_l2())
            elif tiling_succeed is True:
                job._job(self.trans0213_tiling(trans_tile))
            elif self.in_data_tnsr.shape[-1] * self.ele_bytes % 128 == 0:
                job._job(self.trans0213_tdma())
            else:
                assert False, f"{self.ctx.in_list[0].shape} -> {self.ctx.out_list[0].shape} not support now !"
        return job

    def trans021(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen tensors """
        src_len, src_str, dst_len, dst_str = RemapCell(self.ele_bytes, L2.DLT_UNITS).trans_021([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
        ], [
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[2],
            self.in_data_tnsr.shape[1],
        ])
        return self.trans_l2([src_len, src_str], [dst_len, dst_str], {'dlt_mode': 'trans'})

    def trans021_tdma(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        src_len, src_str, dst_len, dst_str = RemapCell(self.ele_bytes, L2.DMA_UNITS).trans_021([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
        ], [
            self.in_data_tnsr.shape[1] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[0],
            self.in_data_tnsr.shape[3],
        ])
        return self.trans_tdma(
            [src_len, src_str],
            [dst_len, dst_str],
        )

    def trans1032(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen tensors """
        src_len, src_str, dst_len, dst_str = RemapCell(self.ele_bytes, L2.DLT_UNITS).trans_1032([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
            self.in_data_tnsr.shape[3],
        ], [
            self.in_data_tnsr.shape[1] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[0],
            self.in_data_tnsr.shape[3],
            self.in_data_tnsr.shape[2],
        ])
        return self.trans_l2([src_len, src_str], [dst_len, dst_str], {'dlt_mode': 'trans'})

    def trans1032_tdma(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        src_len, src_str, dst_len, dst_str = RemapCell(self.ele_bytes, L2.DMA_UNITS).trans_1032([
            self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[1],
            self.in_data_tnsr.shape[2],
            self.in_data_tnsr.shape[3],
        ], [
            self.in_data_tnsr.shape[1] // self.in_data_tnsr.tile_map.tile_num,
            self.in_data_tnsr.shape[0],
            self.in_data_tnsr.shape[3],
            self.in_data_tnsr.shape[2],
        ])
        return self.trans_tdma([src_len, src_str], [dst_len, dst_str])

    def trans04153267_tdma(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        align = L2.DMA_UNITS // self.ele_bytes
        # (tile, p1, p2, c', batch, h, w, c16) --> (tile, p2, c', batch, p1, h, w, c16) --> (tile, batch, p1, h, c', p2, w, c16)
        trans_src_strides = [
            [
                self.H * self.W * self.C16 // align,
                self.P,
                self.P * self.C_ * self.B,
                1,
            ],
            [
                1,
                self.P * self.C_ * self.B * self.H * self.W * self.C16 // align,
                self.H * self.W * self.C16 // align,
                0,
            ],
        ]
        trans_dst_strides = [
            [
                self.W * self.C16 // align,
                self.B * self.P * self.H,
                self.C_,
                self.P,
            ],
            [
                1,
                self.C_ * self.P * self.W * self.C16 // align,
                self.P * self.W * self.C16 // align,
                self.W * self.C16 // align,
            ],
        ]
        return self.trans_tdma(trans_src_strides, trans_dst_strides)

    def trans3402516(self):
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen tensors """
        # src_len, src_str, dst_len, dst_str = RemapCell(self.ele_bytes,
        #                               L2.DLT_UNITS).trans_3402516(
        #                                   self.in_data_tnsr.shape,
        #                                   self.out_data_tnsr.shape)
        # return self.trans_l2([src_len, src_str], [dst_len, dst_str])

        self.ctx.in_list[0] = self.in_data_tnsr
        self.ctx.out_list[0] = self.out_data_tnsr

        loops, tile, rest = TransTiler(self.ctx).tile_limit(self.ctx.limit)
        ctx_loops, ctx_rest, addr_gens = TransTiler(self.ctx).make_tensors()
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, TransKernels, TransBarriers)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, TransKernels, TransBarriers)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = TransBarriers(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen pipeline jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            self.ctx.out_list[0].shape[1],  # tiling H
            tile,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def trans(self):
        tile_size = self.in_data_tnsr.size // self.in_data_tnsr.tile_map.tile_num
        if self.ctx.perm == [0, 2, 1, 3]:
            job = self.trans0213()
        elif self.ctx.perm == [0, 2, 1]:
            self.ctx.limit = 4 * L2.L2_GROUP_SIZE
            if tile_size <= self.ctx.limit:
                job = self.trans021()
            elif self.in_data_tnsr.shape[-1] * self.ele_bytes % 128 == 0:
                job = self.trans021_tdma()
            else:
                assert False, f"shape size {tile_size} > limit {self.ctx.limit} ! "
        elif self.ctx.perm == [1, 0, 3, 2]:
            self.ctx.limit = 4 * L2.L2_GROUP_SIZE
            if tile_size <= self.ctx.limit:
                job = self.trans1032()
            elif self.in_data_tnsr.shape[-1] * self.ele_bytes % 128 == 0:
                job = self.trans1032_tdma()
            else:
                assert False, f"shape size {tile_size} > limit {self.ctx.limit} ! "
        elif self.ctx.perm == [0, 4, 1, 5, 3, 2, 6, 7]:
            self.ctx.limit = 4 * L2.L2_GROUP_SIZE
            if np.prod(self.in_data_tnsr.shape[-2:]) * self.ele_bytes % 128 == 0:
                job = self.trans04153267_tdma()
            else:
                assert False, f"shape size {tile_size} > limit {self.ctx.limit} ! "
        elif self.ctx.perm == [3, 4, 0, 2, 5, 1, 6]:
            self.ctx.limit = 4 * L2.L2_GROUP_SIZE
            job = self.trans3402516()
        else:
            assert False, f"perm {self.ctx.perm} not support now !!! "
        return job

    def shape_norm(self):
        perm = list(self.attrs['perm'])
        if perm == [0, 3, 1, 2, 4] or perm == [0, 3, 1, 2, 4, 5]:
            self.in_data_tnsr.reshape(
                [self.in_data_tnsr.shape[0],
                 np.prod(self.in_data_tnsr.shape[1:3]), self.in_data_tnsr.shape[3],
                 np.prod(self.in_data_tnsr.shape[4:])])
            self.out_data_tnsr.reshape(
                [self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[2], self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[3]])
            self.ctx.perm = [0, 2, 1, 3]
        elif perm == [0, 2, 3, 1, 4, 5]:
            self.in_data_tnsr.shape = [
                self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[1],
                np.prod(self.in_data_tnsr.shape[2:4]),
                np.prod(self.in_data_tnsr.shape[4:])
            ]
            self.out_data_tnsr.shape = [
                self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[2], self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[3]
            ]
            self.ctx.perm = [0, 2, 1, 3]
        elif perm == [0, 2, 1, 3, 4]:
            self.in_data_tnsr.shape = [
                self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[2],
                np.prod(self.in_data_tnsr.shape[3:])
            ]
            self.out_data_tnsr.shape = [
                self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[2], self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[3]
            ]
            self.ctx.perm = [0, 2, 1, 3]
        elif perm == [0, 1, 3, 2, 4]:
            self.in_data_tnsr.shape = [self.in_data_tnsr.shape[0] * self.in_data_tnsr.shape[1], *self.in_data_tnsr.shape[2:]]
            self.out_data_tnsr.shape = [
                self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[2], self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[3]
            ]
            self.ctx.perm = [0, 2, 1, 3]
        elif perm == [0, 2, 1, 3]:
            self.ctx.perm = [0, 2, 1, 3]

        elif perm == [0, 1, 2, 4, 3]:
            self.in_data_tnsr.shape = [
                np.prod(self.in_data_tnsr.shape[:3]),
                self.in_data_tnsr.shape[3],
                self.in_data_tnsr.shape[4],
            ]
            self.out_data_tnsr.shape = [
                self.in_data_tnsr.shape[0],
                self.in_data_tnsr.shape[2],
                self.in_data_tnsr.shape[1],
            ]
            self.ctx.perm = [0, 2, 1]
        elif perm == [0, 1, 3, 2]:
            self.in_data_tnsr.shape = [
                np.prod(self.in_data_tnsr.shape[:2]),
                self.in_data_tnsr.shape[2],
                self.in_data_tnsr.shape[3],
            ]
            self.out_data_tnsr.shape = [
                self.in_data_tnsr.shape[0],
                self.in_data_tnsr.shape[2],
                self.in_data_tnsr.shape[1],
            ]
            self.ctx.perm = [0, 2, 1]
        elif perm == [0, 2, 1]:
            self.ctx.perm = [0, 2, 1]

        elif perm == [0, 2, 1, 4, 3]:
            if self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num != 1:
                self.ctx.perm = [0, 2, 1, 4, 3]
            else:
                self.in_data_tnsr = self.ctx.in_list[0].clone(name=self.in_data_tnsr.name, shape=[*self.in_data_tnsr.shape[1:]])
                self.out_data_tnsr = self.ctx.out_list[0].clone(
                    name=self.out_data_tnsr.name,
                    shape=[self.in_data_tnsr.shape[1], self.in_data_tnsr.shape[0], self.in_data_tnsr.shape[3], self.in_data_tnsr.shape[2]])
                self.in_data_tnsr.tile_map.tile_num = 1
                self.out_data_tnsr.tile_map.tile_num = 1
                self.ctx.perm = [1, 0, 3, 2]

        elif perm == [1, 0, 3, 2]:
            self.ctx.perm = [1, 0, 3, 2]

        elif perm == [0, 4, 1, 5, 3, 2, 6, 7]:
            self.ctx.perm = [0, 4, 1, 5, 3, 2, 6, 7]

        elif perm == [0, 4, 5, 1, 3, 6, 2, 7]:
            if self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num != 1:
                self.ctx.perm = [0, 4, 5, 1, 3, 6, 2, 7]
            else:
                self.in_data_tnsr = self.ctx.in_list[0].clone(name=self.in_data_tnsr.name, shape=[*self.ctx.in_list[0].shape[1:]])
                self.out_data_tnsr = self.ctx.out_list[0].clone(name=self.out_data_tnsr.name,
                                                                shape=[
                                                                    self.in_data_tnsr.shape[3],
                                                                    self.in_data_tnsr.shape[4],
                                                                    self.in_data_tnsr.shape[0],
                                                                    self.in_data_tnsr.shape[2],
                                                                    self.in_data_tnsr.shape[5],
                                                                    self.in_data_tnsr.shape[1],
                                                                    self.in_data_tnsr.shape[6],
                                                                ])
                self.in_data_tnsr.tile_map.tile_num = 1
                self.out_data_tnsr.tile_map.tile_num = 1
                self.ctx.perm = [3, 4, 0, 2, 5, 1, 6]

        elif perm == [3, 4, 0, 2, 5, 1, 6]:
            self.ctx.perm = [3, 4, 0, 2, 5, 1, 6]

        else:
            assert False, f"perm {perm} not support now ! "

    def lower(self):
        self.shape_norm()
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.trans())
        return job
