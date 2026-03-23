import copy
import numpy as np
from AGOPS.utility import EngineName, AddrGenerator, BracketExpr, L2, Var, SHType, Expr


class TilerManager(object):

    def __init__(self, ctx) -> None:
        self.ctx = ctx

    def make_tensors(self):
        ...


class EmbeddingTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.ids_tnsr       = self.ctx.in_list[1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        self.mode           = '1core'
        # yapf: enable

    def make_tensors(self):

        def wdma_dst_strides(tile):
            if self.mode == '4core':
                # for example:
                # M_tile=128, (loops,4m,4core,32,16) -> (4core, loops*4m*32+rest, 16) = (4core, M, 16)
                dst_stri = [
                    [
                        (tile // 4) * 16 * self.ele_bytes // 128,
                        K_,
                        4,  # 4m
                        1,
                    ],
                    [
                        1,
                        M * 16 * self.ele_bytes // L2.DMA_UNITS,
                        (tile // 4) * 16 * self.ele_bytes // 128,  # len0
                        0,
                    ],
                ]
            else:
                # for example:
                # M_tile=128, (loops,4,m,16) -> (4,loops*m+rest,16) = (4,M+rest,16), m=4*n
                dst_stri = None  # TODO
                dst_stri = [[
                    tile * 16 * self.ele_bytes // L2.DMA_UNITS,
                    K_,
                    1,
                    1,
                ], [
                    1,
                    M * 16 * self.ele_bytes // L2.DMA_UNITS,
                    0,
                    0,
                ]]
            return dst_stri

        # rdma gather < 128
        axis = self.attrs['axis']
        M = self.ids_tnsr.shape[axis]
        K_ = self.out_data_tnsr.shape[1]  # K'
        tile = 128
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = M % tile

        loops_dst_stri = wdma_dst_strides(tile)
        rest_dst_stri = wdma_dst_strides(rest)

        rlen_1 = [
            loops,
        ]
        rstr_1 = [
            self.ids_tnsr.ele_bytes * tile,
        ]
        rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            128 * 16 * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens = [rgen1, wgen0]

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(name=self.in_data_tnsr.name + '_loops',)
        ctx_loops.in_list[1] = self.ids_tnsr.clone(
            name=self.ids_tnsr.name + '_loops',
            shape=[*self.ids_tnsr.shape[:-1], tile],
            addr_generator=rgen1,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:2], tile, self.out_data_tnsr.shape[-1]],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        ctx_rest = copy.deepcopy(self.ctx)
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(name=self.in_data_tnsr.name + '_loops',)
        ctx_rest.in_list[1] = self.ids_tnsr.clone(
            name=self.ids_tnsr.name + '_loops',
            shape=[*self.ids_tnsr.shape[:-1], M % tile],
            addr_generator=rgen1,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:2], M % tile, self.out_data_tnsr.shape[-1]],
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )

        return ctx_loops, ctx_rest, addr_gens


class GatherTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.ids_tnsr       = self.ctx.in_list[1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        self.mode           = '1core'
        # yapf: enable

    def make_tensors(self, limit=128):

        def wdma_dst_strides(tile):
            if self.mode == '4core':
                # TODO
                # for example:
                # M_tile=128, (loops,4m,4core,32,16) -> (4core, loops*4m*32+rest, 16) = (4core, M, 16)
                dst_stri = [
                    [
                        (tile // 4) * 16 * self.ele_bytes // 128,
                        K_,
                        4,  # 4m
                        1,
                    ],
                    [
                        1,
                        M * 16 * self.ele_bytes // L2.DMA_UNITS,
                        (tile // 4) * 16 * self.ele_bytes // 128,  # len0
                        0,
                    ],
                ]
            else:
                # for example:
                # M_tile=128, (loops,4,m,16) -> (4,loops*m+rest,16) = (4,M+rest,16), m=4*n
                dst_stri = [[
                    tile * self.out_data_tnsr.shape[-1] * self.ele_bytes // L2.DMA_UNITS,
                    K_,
                    1,
                    1,
                ], [
                    1,
                    M * self.out_data_tnsr.shape[-1] * self.ele_bytes // L2.DMA_UNITS,
                    0,
                    0,
                ]]
            return dst_stri

        # rdma gather < 128
        axis = self.attrs['axis'] - 1
        M = self.ids_tnsr.shape[1]
        K_ = self.out_data_tnsr.shape[0]  # K'
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = M % tile
        loops_dst_stri = wdma_dst_strides(tile)
        rest_dst_stri = wdma_dst_strides(rest)

        rlen_1 = [
            loops,
        ]
        rstr_1 = [
            self.ids_tnsr.ele_bytes * tile,
        ]
        rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * self.out_data_tnsr.shape[-1] * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens = [rgen1, wgen0]

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(name=self.in_data_tnsr.name + '_loops',)
        ctx_loops.in_list[1] = self.ids_tnsr.clone(
            name=self.ids_tnsr.name + '_loops',
            shape=[*self.ids_tnsr.shape[:-1], tile],
            addr_generator=rgen1,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:1], tile, *self.out_data_tnsr.shape[-1:]],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        ctx_rest = copy.deepcopy(self.ctx)
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(name=self.in_data_tnsr.name + '_loops',)
        ctx_rest.in_list[1] = self.ids_tnsr.clone(
            name=self.ids_tnsr.name + '_loops',
            shape=[*self.ids_tnsr.shape[:-1], M % tile],
            addr_generator=rgen1,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:1], M % tile, *self.out_data_tnsr.shape[-1:]],
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )

        return ctx_loops, ctx_rest, addr_gens


class RopeQPrefTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.cos_tnsr       = self.ctx.in_list[1]
        self.sin_tnsr       = self.ctx.in_list[2]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        # yapf: enable

    def data_strides(self, tile, M):
        stri = [
            [
                tile * 16 * self.ele_bytes // L2.DMA_UNITS,
                self.in_data_tnsr.shape[1],
                1,
                1,
            ],
            [
                1,
                M * 16 * self.ele_bytes // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        return stri

    def in_strides(self, tile, M):
        return self.data_strides(tile, M)

    def out_strides(self, tile, M):
        ele_bytes = self.out_data_tnsr.ele_bytes
        stri = [
            [
                tile * 16 * ele_bytes // L2.DMA_UNITS,
                self.in_data_tnsr.shape[1],
                1,
                1,
            ],
            [
                1,
                M * 16 * ele_bytes // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        return stri

    def make_addr_gen(self, tile, loops, K_base):
        len = [
            loops,
        ]
        str = [
            tile * K_base * self.ele_bytes,
        ]
        return len, str

    def in_addr_gen(self, tile, loops, K_base):
        return self.make_addr_gen(tile, loops, K_base)

    def out_addr_gen(self, tile, loops, K_base):
        return self.make_addr_gen(tile, loops, K_base)

    def cs_addr_gen(self, tile, loops, K_base):
        return self.make_addr_gen(tile, loops, K_base)

    def data_shape(self, shape, tile):
        return [*shape[:2], tile, shape[-1]]

    def in_shape(self, shape, tile):
        return self.data_shape(shape, tile)

    def out_shape(self, shape, tile):
        return self.data_shape(shape, tile)

    def make_tensors(self, limit):
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = self.out_strides(tile, M)
        rest_dst_stri = self.out_strides(rest, M)

        addr_gens = []
        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        rlen_1, rstr_1 = self.cs_addr_gen(tile, loops, self.cos_tnsr.shape[2] * 8)
        if rlen_1 != None:
            rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)
            addr_gens.append(rgen1)
            rlen_2 = rlen_1
            rstr_2 = rstr_1
            rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
            addr_gens.append(rgen2)
        else:
            rgen1 = None
            rgen2 = None
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16)
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=rgen1,
        )
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
            addr_generator=rgen2,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=rgen1,
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
            addr_generator=rgen2,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class RopeQDcodTiler(RopeQPrefTiler):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def data_strides(self, tile, M):
        return None

    def cs_addr_gen(self, tile, loops, K_base):
        rlen = [
            L2.CORE_NUM,
            loops,
        ]
        rstr = [
            0,
            tile * K_base * self.ele_bytes,
        ]
        return rlen, rstr


class RopeKPrefTiler(RopeQPrefTiler):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def out_strides(self, tile, M):
        return None

    def out_addr_gen(self, tile, loops, K_base):
        len = [
            loops,
        ]
        str = [
            self.out_data_tnsr.shape[-3] * tile * K_base * self.out_data_tnsr.ele_bytes,
        ]
        return len, str

    def out_shape(self, shape, tile):
        return [shape[0], (tile + (16 - 1)) // 16, *shape[-3:]]


class RopeKTokenPrefTiler(RopeQPrefTiler):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def out_strides(self, tile, M):
        return None

    def out_addr_gen(self, tile, loops, K_base):
        len = [
            loops,
        ]
        str = [
            self.out_data_tnsr.shape[-3] * tile * K_base * self.out_data_tnsr.ele_bytes,
        ]
        return len, str

    def out_shape(self, shape, tile):
        return [shape[0], (tile + (16 - 1)) // 16, *shape[-3:]]

    def make_tensors(self, limit):
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        K_pad = self.cos_tnsr.shape[2]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = self.out_strides(tile, M)
        rest_dst_stri = self.out_strides(rest, M)

        addr_gens = []
        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        rlen_1, rstr_1 = self.cs_addr_gen(tile, loops, K_pad * 8)
        if rlen_1 is None:
            rgen1 = None
            rgen2 = None
        else:
            rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)
            addr_gens.append(rgen1)
            rlen_2 = rlen_1
            rstr_2 = rstr_1
            rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
            addr_gens.append(rgen2)
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16)
        wgen0 = None

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=rgen1,
        )
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
            addr_generator=rgen2,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=rgen1,
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
            addr_generator=rgen2,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class RopeKDcodTiler(RopeKPrefTiler):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.new_data_tnsr      = self.ctx.in_list[0]
        self.cos_tnsr           = self.ctx.in_list[1]
        self.sin_tnsr           = self.ctx.in_list[2]
        self.old_data_tnsr      = self.ctx.in_list[3]
        self.past_addr_tnsr     = self.ctx.in_list[-4]
        self.past_valid_tnsr    = self.ctx.in_list[-3]
        self.valid_tnsr         = self.ctx.in_list[-2]
        self.stage_tnsr         = self.ctx.in_list[-1]
        self.out_data_tnsr      = self.ctx.out_list[0]
        self.ele_bytes          = self.new_data_tnsr.ele_bytes
        # yapf: enable

    def in_shape_(self, shape, tile):
        return [shape[0], tile, *shape[2:]]

    def out_shape_(self, shape, tile):
        return [*shape[:2], tile, *shape[3:]]

    def out_shape(self, shape, tile):
        return [shape[0], tile, *shape[2:]]

    def make_tensors_(self, limit):
        # tiling K_
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        M_core = M // L2.CORE_NUM
        tile = limit
        assert K_ % tile == 0, f"K_: {K_}, tile: {tile}"
        loops = BracketExpr(K_ + (tile - 1)) // tile
        rest = BracketExpr(K_ % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile
        tile_core = tile // L2.CORE_NUM
        K_core = K_ // L2.CORE_NUM

        loops_cs_stri = [
            [tile * 8 * self.sin_tnsr.ele_bytes // L2.DMA_UNITS, M, 1, 1],
            [1, tile * 8 * self.sin_tnsr.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]
        loops_old_stri = [
            [tile * 16 * 16 * self.old_data_tnsr.ele_bytes // L2.DMA_UNITS, M, 1, 1],
            [1, K_ * 16 * 16 * self.old_data_tnsr.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]
        rest_cs_stri = [
            [rest * 8 * self.sin_tnsr.ele_bytes // L2.DMA_UNITS, M, 1, 1],
            [1, tile * 8 * self.sin_tnsr.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]
        rest_old_stri = [
            [rest * 16 * 16 * self.old_data_tnsr.ele_bytes // L2.DMA_UNITS, M, 1, 1],
            [1, K_ * 16 * 16 * self.old_data_tnsr.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]

        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, M * 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        rlen_1, rstr_1 = [
            [loops, 1, 1, 1],
            [K_ * 8 * self.ele_bytes, 0, 0, 0],
        ]
        rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)
        rlen_2, rstr_2 = [rlen_1, rstr_1]
        rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
        rlen_3, rstr_3 = self.make_addr_gen(tile, loops, 16 * 16)  # old
        rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16 * 16)
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens = [rgen0, rgen1, rgen2, wgen0]

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
        )
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=rgen1,
            strides=loops_cs_stri,
        )
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
            addr_generator=rgen2,
            strides=loops_cs_stri,
        )
        ctx_loops.in_list[3] = self.old_data_tnsr.clone(
            name=self.old_data_tnsr.name + '_loops',
            addr_generator=rgen3,
            strides=loops_old_stri,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_old_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=rgen1,
            strides=rest_cs_stri,
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
            addr_generator=rgen2,
            strides=rest_cs_stri,
        )
        ctx_rest.in_list[3] = self.old_data_tnsr.clone(
            name=self.old_data_tnsr.name + '_rest',
            addr_generator=rgen3,
            strides=rest_old_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_old_stri,
        )

        return ctx_loops, ctx_rest, addr_gens

    def make_tensors(self, limit):
        # tiling M
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = None
        rest_dst_stri = None

        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)  # new data
        ctx_loops.rgen0 = rgen0
        ctx_rest.rgen0 = rgen0

        if self.ctx.in_list[1].shape[-2] == 1:
            rlen_1, rstr_1 = self.cs_addr_gen(tile, loops, 8)
            rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)  # rdma cos
            ctx_loops.rgen1 = rgen1
            ctx_rest.rgen1 = rgen1
            rlen_2, rstr_2 = self.cs_addr_gen(tile, loops, 8)
            rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)  # rdma sin
            ctx_loops.rgen2 = rgen2
            ctx_rest.rgen2 = rgen2
        else:
            rgen1 = None
            rgen2 = None
        # rlen_1, rstr_1 = [
        #     [3, loops, 1, 1],
        #     [0, tile*4, 0, 0],
        # ]
        # rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)     # dma ids index

        # ctx_loops.rgen1 = rgen1
        # ctx_rest.rgen1 = rgen1

        # rlen_3, rstr_3 = [
        #     [loops, 1, 1, 1],
        #     [(tile//L2.CORE_NUM)*K_*2, 0, 0, 0],
        # ]   # M,K' = CORE NUM, M',K
        # rgen3 = AddrGenerator(EngineName.rdma, 3, 0, 1, rlen_3, rstr_3)     # old dlt index

        # ctx_loops.rgen3 = rgen3
        # ctx_rest.rgen3 = rgen3
        addr_gens = [rgen0, rgen1, rgen2]

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=rgen1,
        )
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
            addr_generator=rgen2,
        )
        ctx_loops.in_list[3] = self.old_data_tnsr.clone(
            name=self.old_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=None,
            strides=None,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=None,
            strides=loops_dst_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=rgen1,
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
            addr_generator=rgen2,
        )
        ctx_rest.in_list[3] = self.old_data_tnsr.clone(
            name=self.old_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=None,
            strides=None,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=None,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class ConcatTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_l   = self.ctx.in_list
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def tile_limit(self, limit, core_num=4):
        can_tiling = True
        H = self.out_data_tnsr.shape[0]
        if self.out_data_tnsr.size > limit:
            loops_out = (self.out_data_tnsr.size + (limit - 1)) // limit
            if loops_out > H:  # tiling H is not enough
                can_tiling = False
                self.loops = 1
                self.tile = H
                self.rest = 0
            else:
                self.tile = H // loops_out
                self.loops = H // self.tile
                self.rest = H % self.tile
        else:
            self.loops = 1
            self.tile = H
            self.rest = 0
        return self.loops, self.tile, self.rest, can_tiling

    def gen_strides(self, shape, tile, loops):
        return [
            [shape[-1] * tile * self.ele_bytes // L2.DMA_UNITS, 1, 1, 1],
            [1, shape[0] * shape[-1] * self.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]

    def make_tensors(self):
        inputs_num = len(self.in_data_l)
        assert inputs_num <= 4  # addr_gen
        limit = 2 * L2.L2_GROUP_SIZE
        loops, tile, rest = (self.loops, self.tile, self.rest)

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        if rest != 0:
            loops += 1
        addr_gens = []
        for i, self.in_data_tnsr in enumerate(self.in_data_l):
            assert i <= 3
            loops_src_stri = self.gen_strides(self.in_data_tnsr.shape, tile, loops)
            rest_src_stri = self.gen_strides(self.in_data_tnsr.shape, rest, 1)

            str0 = tile * self.in_data_tnsr.shape[-1] * self.ele_bytes
            if str0 % 128 == 0:
                rlen_0 = [
                    loops,
                ]
                rstr_0 = [
                    tile * self.in_data_tnsr.shape[-1] * self.ele_bytes,
                ]
                rgen0 = AddrGenerator(EngineName.rdma, i, 0, 1, rlen_0, rstr_0)
                addr_gens.append(rgen0)
                ofst_loops = 0
                ofst_rest = 0
            else:
                rgen0 = None
                loops_i = Var(self.ctx.i_label, dtype=SHType.int32)
                ofst_loops = loops_i * str0
                ofst_rest = loops * str0
            ctx_loops.in_list[i] = self.in_data_tnsr.clone(
                name=self.in_data_tnsr.name + '_loops',
                shape=[
                    tile,
                    self.in_data_tnsr.shape[-1],
                ],
                addr=ctx_loops.in_list[i].addr + ofst_loops,
                strides=loops_src_stri,
                addr_generator=rgen0,
            )

            ctx_rest.in_list[i] = self.in_data_tnsr.clone(
                name=self.in_data_tnsr.name + '_loops',
                shape=[
                    rest,
                    self.in_data_tnsr.shape[-1],
                ],
                addr=ctx_rest.in_list[i].addr + ofst_rest,
                strides=rest_src_stri,
                addr_generator=rgen0,
            )
        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * self.out_data_tnsr.shape[-1] * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)
        loops_dst_stri = self.gen_strides(self.out_data_tnsr.shape, tile, loops)
        rest_dst_stri = self.gen_strides(self.out_data_tnsr.shape, rest, 1)
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                tile,
                self.out_data_tnsr.shape[-1],
            ],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                rest,
                self.out_data_tnsr.shape[-1],
            ],
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class VTransTokenTiler(RopeKTokenPrefTiler):

    def __init__(self, ctx) -> None:
        # yapf: disable
        self.ctx            = ctx
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        # yapf: enable

    def make_tensors(self, limit):
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = None
        rest_dst_stri = None

        addr_gens = []
        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16)
        wgen0 = None

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class ConcatDcodTiler(RopeKDcodTiler):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.new_data_tnsr      = self.ctx.in_list[0]
        self.old_data_tnsr      = self.ctx.in_list[1]
        self.past_addr_tnsr     = self.ctx.in_list[-4]
        self.past_valid_tnsr    = self.ctx.in_list[-3]
        self.valid_tnsr         = self.ctx.in_list[-2]
        self.stage_tnsr         = self.ctx.in_list[-1]
        self.out_data_tnsr      = self.ctx.out_list[0]
        self.ele_bytes          = self.new_data_tnsr.ele_bytes
        # yapf: enable

    def make_tensors(self, limit):
        # tiling M
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = None
        rest_dst_stri = None

        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)  # new data
        ctx_loops.rgen0 = rgen0
        ctx_rest.rgen0 = rgen0

        addr_gens = [
            rgen0,
        ]

        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=None,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=None,
            strides=loops_dst_stri,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=None,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=None,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class ResizeTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def gen_strides(self, shape, tile, loops):
        return [
            [tile * np.prod(shape[3:]) * self.ele_bytes // L2.DMA_UNITS, shape[1], 1, 1],
            [1, np.prod(shape[2:]) * self.ele_bytes // L2.DMA_UNITS, 0, 0],
        ]

    def tile_limit(self, limit, core_num=4):
        Hi = self.in_data_tnsr.shape[2]
        Ho = self.out_data_tnsr.shape[2]
        scalar = Ho // Hi
        limit = self.ctx.limit
        N = self.in_data_tnsr.shape[1]
        if N < 4:
            core_num = N
        else:
            core_num = L2.CORE_NUM
        outdata_size = (np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes) // core_num
        if outdata_size > limit:
            loops_out = (outdata_size + (limit - 1)) // limit
            tile_out = (Ho // loops_out) // scalar
            self.loops = Hi // tile_out
            self.rest = Hi % tile_out
            self.tile = tile_out
        else:
            self.loops = 1
            self.tile = Hi
            self.rest = 0
        return self.loops, self.tile, self.rest

    def make_tensors(self):
        Hi = self.in_data_tnsr.shape[2]
        Ho = self.out_data_tnsr.shape[2]
        scalar = Ho // Hi
        loops, tile, rest = [self.loops, self.tile, self.rest]

        loops_src_stri = self.gen_strides(self.in_data_tnsr.shape, tile, loops)
        rest_src_stri = self.gen_strides(self.in_data_tnsr.shape, rest, 1)
        loops_dst_stri = self.gen_strides(self.out_data_tnsr.shape, tile * scalar, loops)
        rest_dst_stri = self.gen_strides(self.out_data_tnsr.shape, rest * scalar, 1)

        assert tile * np.prod(self.in_data_tnsr.shape[3:]) * self.ele_bytes % L2.DMA_UNITS == 0
        if rest != 0:
            loops += 1
        rlen_0 = [
            loops,
        ]
        rstr_0 = [tile * np.prod(self.in_data_tnsr.shape[3:]) * self.ele_bytes]
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)

        wlen_0 = [
            loops,
        ]
        wstr_0 = [tile * scalar * np.prod(self.out_data_tnsr.shape[3:]) * self.ele_bytes]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens = [rgen0, wgen0]

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[*self.in_data_tnsr.shape[:2], tile, *self.in_data_tnsr.shape[3:]],
            strides=loops_src_stri,
            addr_generator=rgen0,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:2], tile * scalar, *self.out_data_tnsr.shape[3:]],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        if rest == 0:
            rest = 1
        ctx_rest = copy.deepcopy(self.ctx)
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[*self.in_data_tnsr.shape[:2], rest, *self.in_data_tnsr.shape[3:]],
            strides=rest_src_stri,
            addr_generator=rgen0,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[*self.out_data_tnsr.shape[:2], rest * scalar, *self.out_data_tnsr.shape[3:]],
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class PadTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def gen_strides(self, shape, tile, loops):
        # return [
        #     [
        #         tile * np.prod(shape[2:]) * self.ele_bytes // L2.DMA_UNITS,
        #         shape[0], 1, 1
        #     ],
        #     [1, np.prod(shape[1:]) * self.ele_bytes // L2.DMA_UNITS, 0, 0],
        # ]
        return None

    def tile_limit(self, limit):
        # (X, Y, Z)
        X = self.out_data_tnsr.shape[0]
        Y_in = self.in_data_tnsr.shape[1]
        Y_out = self.out_data_tnsr.shape[1]
        Z = self.out_data_tnsr.shape[-1]
        if np.prod(self.ctx.out_list[0].shape[1:]) * self.ctx.out_list[0].ele_bytes <= limit:
            can_tiling = True
            if self.out_data_tnsr.size > limit:
                # tiling X
                loops_out = (self.out_data_tnsr.size + (limit - 1)) // limit
                self.tile = X // loops_out
                self.loops = X // self.tile
                self.rest = X % self.tile
            else:
                self.loops = 1
                self.tile = X
                self.rest = 0
        else:
            limit = limit * 2  # limit bigger than tiling X
            if Z * self.ctx.out_list[0].ele_bytes <= limit:
                self.tile = limit // (Z)
                self.rest = Y_out % self.tile
                self.loops = (Y_out // self.tile)
                can_tiling = True
            else:
                self.loops = 1
                self.tile = X
                self.rest = 0
                can_tiling = False
        # print(self.loops, self.tile, self.rest)
        return self.loops, self.tile, self.rest, can_tiling

    def make_tensors(self):
        loops, tile, rest, can_tiling = self.tile_limit(self.ctx.limit)

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        addr_gens = []
        loops_src_stri = None
        rest_src_stri = None
        i = Var(self.ctx.i_label, dtype=SHType.int32)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                tile,
                *self.in_data_tnsr.shape[1:],
            ],
            addr=self.in_data_tnsr.addr + i * tile * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=loops_src_stri,
            addr_generator=None,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                rest,
                *self.in_data_tnsr.shape[1:],
            ],
            addr=self.in_data_tnsr.addr + loops * tile * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=rest_src_stri,
            addr_generator=None,
        )

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)
        loops_dst_stri = None
        rest_dst_stri = None
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                tile,
                *self.out_data_tnsr.shape[1:],
            ],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                rest,
                *self.out_data_tnsr.shape[1:],
            ],
            addr=self.out_data_tnsr.addr + loops * tile * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
            addr_generator=None,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens

    def make_tensors_y(self):
        loops, tile, rest, can_tiling = self.tile_limit(self.ctx.limit)

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        addr_gens = []
        loops_src_stri = self.gen_strides(self.in_data_tnsr.shape, tile, loops)
        rest_src_stri = self.gen_strides(self.in_data_tnsr.shape, self.in_data_tnsr.shape[1] % tile, 1)
        loops_dst_stri = self.gen_strides(self.out_data_tnsr.shape, tile, loops)
        rest_dst_stri = self.gen_strides(self.out_data_tnsr.shape, rest, 1)
        i = Var(self.ctx.i_label, dtype=SHType.int32)
        j = Var(self.ctx.j_label, dtype=SHType.int32)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                1,
                tile,
                *self.in_data_tnsr.shape[2:],
            ],
            addr=self.in_data_tnsr.addr + i * tile * np.prod(self.in_data_tnsr.shape[2:]) * self.ele_bytes +
            j * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=loops_src_stri,
            addr_generator=None,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                1,
                self.in_data_tnsr.shape[1] % tile,
                *self.in_data_tnsr.shape[2:],
            ],
            addr=self.in_data_tnsr.addr + loops * tile * np.prod(self.in_data_tnsr.shape[2:]) * self.ele_bytes +
            j * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=rest_src_stri,
            addr_generator=None,
        )

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)
        loops_dst_stri = None
        rest_dst_stri = None
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                1,
                tile,
                *self.out_data_tnsr.shape[2:],
            ],
            addr=self.out_data_tnsr.addr + i * tile * np.prod(self.out_data_tnsr.shape[2:]) * self.ele_bytes +
            j * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
            addr_generator=None,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                1,
                rest,
                *self.out_data_tnsr.shape[2:],
            ],
            addr=self.out_data_tnsr.addr + loops * tile * np.prod(self.out_data_tnsr.shape[2:]) * self.ele_bytes +
            j * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
            addr_generator=None,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class DepadTiler(PadTiler):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def tile_limit(self, limit):
        H = self.in_data_tnsr.shape[0]
        if self.in_data_tnsr.size > limit:
            loops_out = (self.in_data_tnsr.size + (limit - 1)) // limit
            tile = H // loops_out
            loops = H // tile
            rest = H % tile
        else:
            loops = 1
            tile = H
            rest = 0
        return loops, tile, rest

    def make_tensors(self):
        loops, tile, rest = self.tile_limit(self.ctx.limit)

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        addr_gens = []
        loops_src_stri = None
        rest_src_stri = None
        rlen_0 = [
            loops,
        ]
        rstr_0 = [
            tile * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
        ]
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        i = Var(self.ctx.i_label, dtype=SHType.int32)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                tile,
                *self.in_data_tnsr.shape[1:],
            ],
            strides=loops_src_stri,
            addr_generator=rgen0,
        )
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                rest,
                *self.in_data_tnsr.shape[1:],
            ],
            addr=self.in_data_tnsr.addr + loops * tile * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=rest_src_stri,
            addr_generator=None,
        )

        loops_dst_stri = None
        rest_dst_stri = None
        i = Var(self.ctx.i_label, dtype=SHType.int32)
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                tile,
                *self.out_data_tnsr.shape[1:],
            ],
            addr=self.out_data_tnsr.addr + i * tile * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
            addr_generator=None,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                rest,
                *self.out_data_tnsr.shape[1:],
            ],
            addr=self.out_data_tnsr.addr + loops * tile * np.prod(self.out_data_tnsr.shape[1:]) * self.ele_bytes,
            addr_generator=None,
            strides=rest_dst_stri,
        )

        return ctx_loops, ctx_rest, addr_gens


class TransTiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def tile_limit(self, limit):
        H = self.in_data_tnsr.shape[4]
        if self.in_data_tnsr.size > limit:
            loops_out = (self.in_data_tnsr.size + (limit - 1)) // limit
            tile = H // loops_out
            loops = H // tile
            rest = H % tile
        else:
            loops = 1
            tile = H
            rest = 0
        return loops, tile, rest

    def gen_strides(self, shape, tile, mode):
        malgn = L2.DMA_UNITS // self.in_data_tnsr.ele_bytes
        if mode == 'src':
            Ph = shape[0]
            Pw = shape[1]
            C_ = shape[2]
            B = shape[3]
            H = shape[4]
            W = shape[5]
            C16 = shape[6]
            strides = [
                [tile * W * C16 // malgn, B * C_ * Ph * Pw, 1, 1],
                [1, H * W * C16 // malgn, 0, 0],
            ]
        else:
            strides = [
                [(tile * np.prod(shape[2:])) // malgn, shape[0], 1, 1],
                [1, np.prod(shape[1:]) // malgn, 0, 0],
            ]
        return strides

    def make_tensors(self):
        loops, tile, rest = self.tile_limit(self.ctx.limit)

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        addr_gens = []

        loops_src_stri = self.gen_strides(self.in_data_tnsr.shape, tile, 'src')
        rest_src_stri = self.gen_strides(self.in_data_tnsr.shape, rest, 'src')

        i = Var(self.ctx.i_label, dtype=SHType.int32)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                *self.in_data_tnsr.shape[:4],
                tile,
                *self.in_data_tnsr.shape[5:],
            ],
            addr=self.in_data_tnsr.addr + i * tile * np.prod(self.in_data_tnsr.shape[5:]) * self.ele_bytes,
            strides=loops_src_stri,
            addr_generator=None,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                *self.in_data_tnsr.shape[:4],
                rest,
                *self.in_data_tnsr.shape[5:],
            ],
            addr=self.in_data_tnsr.addr + loops * tile * np.prod(self.in_data_tnsr.shape[1:]) * self.ele_bytes,
            strides=rest_src_stri,
            addr_generator=None,
        )

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * np.prod(self.out_data_tnsr.shape[2:]) * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)
        loops_dst_stri = self.gen_strides(self.out_data_tnsr.shape, tile, 'dst')
        rest_dst_stri = self.gen_strides(self.out_data_tnsr.shape, rest, 'dst')
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                *self.out_data_tnsr.shape[:1],
                tile,
                *self.out_data_tnsr.shape[2:],
            ],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                *self.out_data_tnsr.shape[:1],
                rest,
                *self.out_data_tnsr.shape[2:],
            ],
            addr=self.out_data_tnsr.addr + loops * tile * np.prod(self.out_data_tnsr.shape[2:]) * self.ele_bytes,
            addr_generator=None,
            strides=rest_dst_stri,
        )

        return ctx_loops, ctx_rest, addr_gens


class Trans0213Tiler(TilerManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.attrs          = self.ctx.attrs
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def tile_limit(self, limit):
        # tiling shape1
        shape1 = self.in_data_tnsr.shape[1]
        shape3 = self.in_data_tnsr.shape[3]
        algn = L2.DMA_UNITS // self.in_data_tnsr.ele_bytes
        if shape3 % algn != 0:
            tile_base = 4
        else:
            tile_base = 1
        if shape3 % (L2.CORE_NUM * algn) != 0:
            if shape3 % (3 * L2.CORE_NUM * algn) == 0:
                core_num = 3
            elif shape3 % (2 * L2.CORE_NUM * algn) == 0:
                core_num = 2
            else:
                core_num = 1
        else:
            core_num = L2.CORE_NUM
        self.ctx.core_num = core_num
        self.ctx.core_size = (self.in_data_tnsr.size // self.in_data_tnsr.shape[0]) // self.ctx.core_num
        if isinstance(shape1, Expr):
            tiling_succeed = True
            tile_ = limit // ((self.ctx.core_size // shape1) * tile_base)
            self.tile = tile_ * tile_base
            self.loops = shape1 // self.tile
            self.rest = shape1 % self.tile
        else:
            if self.ctx.core_size > limit:
                if shape1 % tile_base != 0:
                    tiling_succeed = False
                    self.loops = 1
                    self.tile = shape1
                    self.rest = 0
                else:
                    tiling_succeed = False
                    loops_out = shape1 // tile_base
                    for i in range(1, loops_out + 1):
                        tile_ = i * tile_base
                        if self.ctx.core_size // shape1 * tile_ <= limit and (shape1 % tile_) % tile_base == 0:
                            tile = tile_
                            tiling_succeed = True
                    if tiling_succeed:
                        self.tile = tile
                        self.loops = shape1 // self.tile
                        self.rest = shape1 % self.tile
                    else:
                        self.loops = 1
                        self.tile = shape1
                        self.rest = 0
            else:
                tiling_succeed = True
                self.loops = 1
                self.tile = shape1
                self.rest = 0

        return self.loops, self.tile, self.rest, tiling_succeed

    def gen_strides(self, shape, tile, mode):
        malgn = L2.DMA_UNITS // self.in_data_tnsr.ele_bytes
        shape0 = shape[0]
        shape1 = shape[1]
        shape2 = shape[2]
        shape3 = shape[3]
        if mode == 'src':
            strides = [
                [
                    tile * shape2 * shape3 // malgn,
                    shape0,
                    1,
                    1,
                ],
                [
                    1,
                    shape1 * shape2 * shape3 // malgn,
                    0,
                    0,
                ],
            ]
        else:
            strides = [
                [
                    tile * shape3 // malgn,
                    shape0 * shape1,
                    1,
                    1,
                ],
                [
                    1,
                    shape2 * shape3 // malgn,
                    0,
                    0,
                ],
            ]
        return strides

    def make_tensors(self):
        loops, tile, rest = [self.loops, self.tile, self.rest]

        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)

        if rest != 0:
            loops += 1
        addr_gens = []
        rlen_0 = [
            loops,
        ]
        rstr_0 = [
            tile * np.prod(self.in_data_tnsr.shape[2:]) * self.ele_bytes,
        ]
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)

        loops_src_stri = self.gen_strides([self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num, *self.in_data_tnsr.shape[1:]], tile,
                                          'src')
        rest_src_stri = self.gen_strides([self.in_data_tnsr.shape[0] // self.in_data_tnsr.tile_map.tile_num, *self.in_data_tnsr.shape[1:]], rest,
                                         'src')
        # i = Var(self.ctx.i_label, dtype=SHType.int32)
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                *self.in_data_tnsr.shape[:1],
                tile,
                *self.in_data_tnsr.shape[2:],
            ],
            strides=loops_src_stri,
            addr_generator=rgen0,
        )

        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=[
                *self.in_data_tnsr.shape[:1],
                rest,
                *self.in_data_tnsr.shape[2:],
            ],
            addr=self.in_data_tnsr.addr,
            strides=rest_src_stri,
            addr_generator=rgen0,
        )

        wlen_0 = [
            loops,
        ]
        wstr_0 = [
            tile * np.prod(self.out_data_tnsr.shape[3:]) * self.ele_bytes,
        ]
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)
        if rest == 0:
            rest = 1
        loops_dst_stri = self.gen_strides([self.out_data_tnsr.shape[0] // self.out_data_tnsr.tile_map.tile_num, *self.out_data_tnsr.shape[1:]], tile,
                                          'dst')
        rest_dst_stri = self.gen_strides([self.out_data_tnsr.shape[0] // self.out_data_tnsr.tile_map.tile_num, *self.out_data_tnsr.shape[1:]], rest,
                                         'dst')
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                *self.out_data_tnsr.shape[:2],
                tile,
                *self.out_data_tnsr.shape[3:],
            ],
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=[
                *self.out_data_tnsr.shape[:2],
                rest,
                *self.out_data_tnsr.shape[3:],
            ],
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        return ctx_loops, ctx_rest, addr_gens


class RopeTiler(RopeQPrefTiler):
    """
    支持所有场景（Prefill/Decode/Chunk_Prefill/PD融合），处理position_id的Tiling。
    当M > limit时，进行分块处理
    继承自RopeQPrefTiler是为了复用已有的Tiling逻辑，而非场景限制。
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        # 获取position_id tensor
        self.position_id_tnsr = self.ctx.in_list[3]

    def make_tensors(self, limit):
        """生成tiling后的tensors，支持position_id"""
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = self.out_strides(tile, M)
        rest_dst_stri = self.out_strides(rest, M)

        addr_gens = []
        
        # input tensor address generator
        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        
        # position_id address generator
        plen = [loops]
        pstr = [tile * self.position_id_tnsr.ele_bytes]
        pgen = AddrGenerator(EngineName.rdma, 3, 0, 1, plen, pstr)
        addr_gens.append(pgen)
        
        # output address generator
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16)
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)

        # 设置loops context
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        # cos/sin cache是固定的查找表，不需要addr_generator，gather时使用position_id的值作为索引
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
        )
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
        )
        if self.position_id_tnsr is not None:
            ctx_loops.in_list[3] = self.position_id_tnsr.clone(
                name=self.position_id_tnsr.name + '_loops',
                shape=[*self.position_id_tnsr.shape[:-1], tile],
                addr_generator=pgen,
            )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        # 设置rest context
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
        )
        if self.position_id_tnsr is not None:
            ctx_rest.in_list[3] = self.position_id_tnsr.clone(
                name=self.position_id_tnsr.name + '_rest',
                shape=[*self.position_id_tnsr.shape[:-1], rest],
                addr_generator=pgen,
            )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        
        return ctx_loops, ctx_rest, addr_gens


class RopeOnlineTiler(RopeQPrefTiler):
    """
    与rope算子tiler的区别：
    当M > limit时，进行分块处理。由于无gather处理，对limit无256限制
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def cs_addr_gen(self, tile, loops, K_base):
        """cos/sin的地址生成器，直接按M维度slice"""
        len = [loops]
        str = [tile * K_base * self.ele_bytes]
        return len, str

    def make_tensors(self, limit):
        """生成tiling后的tensors，cos/sin使用直接加载"""
        ctx_loops = copy.deepcopy(self.ctx)
        ctx_rest = copy.deepcopy(self.ctx)
        K_ = self.in_data_tnsr.shape[1]
        M = self.in_data_tnsr.shape[2]
        tile = limit
        loops = BracketExpr(M + (tile - 1)) // tile
        rest = BracketExpr(M % tile)
        ctx_loops.tile = tile
        ctx_loops.loops = loops
        ctx_rest.loops = loops
        ctx_rest.rest = rest
        ctx_rest.tile = tile

        loops_in_stri = self.in_strides(tile, M)
        rest_in_stri = self.in_strides(rest, M)
        loops_dst_stri = self.out_strides(tile, M)
        rest_dst_stri = self.out_strides(rest, M)

        addr_gens = []
        
        # input tensor address generator
        rlen_0, rstr_0 = self.in_addr_gen(tile, loops, 16)
        rgen0 = AddrGenerator(EngineName.rdma, 0, 0, 1, rlen_0, rstr_0)
        addr_gens.append(rgen0)
        
        # cos address generator - 直接按M维度加载
        rlen_1, rstr_1 = self.cs_addr_gen(tile, loops, self.cos_tnsr.shape[2] * 8)
        rgen1 = AddrGenerator(EngineName.rdma, 1, 0, 1, rlen_1, rstr_1)
        addr_gens.append(rgen1)
        
        # sin address generator - 直接按M维度加载
        rlen_2 = rlen_1
        rstr_2 = rstr_1
        rgen2 = AddrGenerator(EngineName.rdma, 2, 0, 1, rlen_2, rstr_2)
        addr_gens.append(rgen2)
        
        # output address generator
        wlen_0, wstr_0 = self.out_addr_gen(tile, loops, 16)
        wgen0 = AddrGenerator(EngineName.wdma, 0, 0, 1, wlen_0, wstr_0)
        addr_gens.append(wgen0)

        # 设置loops context
        ctx_loops.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_loops',
            shape=self.in_shape(self.in_data_tnsr.shape, tile),
            addr_generator=rgen0,
            strides=loops_in_stri,
        )
        # cos使用直接加载，带地址生成器
        ctx_loops.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_loops',
            addr_generator=rgen1,
        )
        # sin使用直接加载，带地址生成器
        ctx_loops.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_loops',
            addr_generator=rgen2,
        )
        ctx_loops.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_loops',
            shape=self.out_shape(self.out_data_tnsr.shape, tile),
            addr_generator=wgen0,
            strides=loops_dst_stri,
        )

        # 设置rest context
        ctx_rest.in_list[0] = self.in_data_tnsr.clone(
            name=self.in_data_tnsr.name + '_rest',
            shape=self.in_shape(self.in_data_tnsr.shape, rest),
            addr_generator=rgen0,
            strides=rest_in_stri,
        )
        ctx_rest.in_list[1] = self.cos_tnsr.clone(
            name=self.cos_tnsr.name + '_rest',
            addr_generator=rgen1,
        )
        ctx_rest.in_list[2] = self.sin_tnsr.clone(
            name=self.sin_tnsr.name + '_rest',
            addr_generator=rgen2,
        )
        ctx_rest.out_list[0] = self.out_data_tnsr.clone(
            name=self.out_data_tnsr.name + '_rest',
            shape=self.out_shape(self.out_data_tnsr.shape, rest),
            addr_generator=wgen0,
            strides=rest_dst_stri,
        )
        
        return ctx_loops, ctx_rest, addr_gens