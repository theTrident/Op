#import imp
import math
import numpy as np
from AGOPS.utility import L2, ReshapeTools, Var, SHType, RemapCell, Expr, BufferType, SHTensor, TCMRegion
from AGOPS.utility import TensorName as TN


class TensorBlock(object):
    """ Tensors block """

    # yapf: disable
    def __init__(self) -> None:
        self.load_tensors       = {}
        self.compute_tensors    = {}
        self.dlt_tensors        = {}
        self.store_tensors      = {}
        self.tensors            = {}
        self.vars               = []

    def set_block(self, tensor_list, vars, block):
        block.update(tensor_list)
        self.tensors.update(tensor_list)
        self.vars.extend(vars)

    def set_load(self, tensor_list, vars):
        self.set_block(tensor_list , vars, self.load_tensors)

    def set_compute(self, tensor_list, vars):
        self.set_block(tensor_list , vars, self.compute_tensors)

    def set_dlt(self, tensor_list, vars):
        self.set_block(tensor_list , vars, self.dlt_tensors)

    def set_store(self, tensor_list, vars):
        self.set_block(tensor_list , vars, self.store_tensors)

    def __str__(self) -> str:
        s = '\n'
        s += f"load_tensors     : {self.load_tensors} \n"
        s += f"compute_tensors  : {self.compute_tensors}\n"
        s += f"dlt_tensors      : {self.dlt_tensors}\n"
        s += f"store_tensors    : {self.store_tensors}\n"
        s += f"tensors          : {self.tensors}\n"
        s += f"vars             : {self.vars}\n"
        return s
    # yapf: enable


class TensorGenerator(object):

    def __init__(self, ele_bytes=1, ctx=None) -> None:
        self.ele_bytes = ele_bytes
        self.reshape = ReshapeTools(ele_bytes)
        self.block = TensorBlock()
        self.ctx = ctx

    def rope_compute(self, tensor_list, tmp_space_l):
        x1_1core, x2_1core, cos_1core, sin_1core = tensor_list
        mul_l_1 = x1_1core.clone(
            name=TN.Rope.mul_l_1,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        mul_l_2 = mul_l_1.clone(
            name=TN.Rope.mul_l_2,
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
        )
        mul_r_1 = mul_l_1.clone(
            name=TN.Rope.mul_r_1,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
        )
        mul_r_2 = mul_l_1.clone(
            name=TN.Rope.mul_r_2,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
        )
        sub_tnsr = mul_l_1.clone(
            name=TN.Rope.sub,
            addr=tmp_space_l[4].addr,
            loc=tmp_space_l[4].loc,
        )
        # add_addr = Var('add_addr', SHType.int64)
        if not isinstance(sub_tnsr.size, Expr) and sub_tnsr.size <= 32:  # K dcoder 1,1,1,8->VECTOR_UNITS
            add_addr = sub_tnsr.addr + math.ceil(sub_tnsr.size / L2.VECTOR_UNITS) * L2.VECTOR_UNITS
        else:
            add_addr = (sub_tnsr.addr + sub_tnsr.size)
        add_tnsr = sub_tnsr.clone(
            name=TN.Rope.add,
            addr=add_addr,
        )
        compute_tensors = {
            x1_1core.name: x1_1core,
            x2_1core.name: x2_1core,
            cos_1core.name: cos_1core,
            sin_1core.name: sin_1core,
            mul_l_1.name: mul_l_1,
            mul_l_2.name: mul_l_2,
            mul_r_1.name: mul_r_1,
            mul_r_2.name: mul_r_2,
            sub_tnsr.name: sub_tnsr,
            add_tnsr.name: add_tnsr,
        }
        vars = [
            # add_addr,
        ]
        return compute_tensors, vars

    def rope_compute_fused(self, tensor_list, tmp_space_l):
        x_1core, cos_1core, sin_1core = tensor_list
        rope_compute = x_1core.clone(
            name=TN.Rope.rope_compute,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )

        compute_tensors = {
            x_1core.name: x_1core,
            cos_1core.name: cos_1core,
            sin_1core.name: sin_1core,
            rope_compute.name: rope_compute,
        }
        vars = []
        return compute_tensors, vars

    def rope_load_9(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 1,K',M/4,8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,K',M/4,8
        in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr, token_offset = tensor_list
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        M4 = 4

        K16 = in_data_tnsr.shape[-1]
        K8 = cos_tnsr.shape[-1]
        max_ = cos_tnsr.shape[2]
        valid_len = valid_tnsr.addr
        ele_bytes = in_data_tnsr.ele_bytes
        x_addr_offset = 0

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = [
            [K8 * ele_bytes // L2.DLT_UNITS, M_core * K_, 1, 1],
            [1, 2 * K8 * ele_bytes // L2.DLT_UNITS, 0, 0],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_ * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]
        cs_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                M_core,
                K_,
                1,
            ],
            [
                1,
                K_ * K8 * ele_bytes // L2.DLT_UNITS,
                K8 * ele_bytes // L2.DLT_UNITS,
                0,
            ],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr + x_addr_offset,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        x_1core_1 = x_4core.clone(
            name=TN.Rope.x_1core_1,
            shape=[1, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 1,K',M//core_num,K8
            strides=x_split_strides,
        )
        x1_1core = x_1core_1.clone(
            name=TN.Rope.x1_1core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=None,
        )
        x_1core_2 = x_4core.clone(
            name=TN.Rope.x_1core_2,
            shape=[1, K_, M_core, K8],
            addr=x_4core.addr + K8 * self.ele_bytes,
            strides=x_split_strides,
        )
        x2_1core = x_1core_2.clone(
            name=TN.Rope.x2_1core,
            addr=tmp_space_l[5].addr,
            loc=tmp_space_l[5].loc,
            strides=None,
        )

        offset = self.ctx.loops_i * self.ctx.tile * 4
        if static:
            ids_1tile_tcm = SHTensor(SHType.uint32, 0x12000000, BufferType.TCM, (M,), None, 'ids_1tile_tcm', tcm_region=valid_tnsr.tcm_region)
        else:
            ids_1tile_tcm = SHTensor(SHType.uint32, valid_tnsr.addr + offset, BufferType.TCM, (M,), None, 'ids_1tile_tcm', tcm_region=valid_tnsr.tcm_region)
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=cos_tnsr.addr,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_dlt = cos_4core.clone(
            name='cos_dlt',
            shape=[1, K_, M_core, K8],
            strides=cs_strides,
        )  # 1,M_core,K',K8 -> 1,K',M_out,K8
        cos_1core = cos_dlt.clone(
            name=TN.Rope.cos_1core,
            addr=tmp_space_l[6].addr,
            loc=tmp_space_l[6].loc,
            strides=None,
        )

        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[4].addr,
            loc=tmp_space_l[4].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_dlt = sin_4core.clone(
            name='sin_dlt',
            shape=[1, K_, M_core, K8],
            strides=cs_strides,
        )
        sin_1core = sin_dlt.clone(
            name=TN.Rope.sin_1core,
            addr=tmp_space_l[7].addr,
            loc=tmp_space_l[7].loc,
            strides=None,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core_1.name: x_1core_1,
            x_1core_2.name: x_1core_2,
            x1_1core.name: x1_1core,
            x2_1core.name: x2_1core,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_dlt.name: cos_dlt,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_dlt.name: sin_dlt,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
        }
        vars = []
        return load_tensors, vars

    def rope_load_10(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,M/4,K',8
        in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr, token_offset = tensor_list
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        tile = self.ctx.tile

        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_ * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            # dtype=SHType.bf16,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        # offset = self.ctx.loops_i*tile*4
        offset = 0
        if static:
            ids_1tile_tcm = SHTensor(SHType.uint32, 0x12000000, BufferType.TCM, (M,), None, 'ids_1tile_tcm', tcm_region=valid_tnsr.tcm_region)
        else:
            ids_1tile_tcm = SHTensor(
                SHType.uint32,
                valid_tnsr.addr + offset,
                BufferType.TCM,
                (M,),
                None,
                'ids_1tile_tcm',
                tcm_region=valid_tnsr.tcm_region,
                #  addr_generator=self.ctx.rgen1,
                addr_generator=None,
            )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=cos_tnsr.addr,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_1core = cos_4core.clone(
            name=TN.Rope.cos_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_1core = sin_4core.clone(
            name=TN.Rope.sin_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
        }
        vars = []
        return load_tensors, vars

    def rope_load_11(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> 128 X4 rdma gather -> 1,M/4,K',8
        if len(tensor_list) == 5:
            in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr, token_offset = tensor_list
        elif len(tensor_list) == 4:
            in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr = tensor_list
        else:
            raise ValueError(f"rope_load_11 expects 4 or 5 arguments, got {len(tensor_list)}")
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        tile = self.ctx.tile

        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_ * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        offset = self.ctx.loops_i * tile * 4
        # offset = 0
        if static:
            ids_1tile_tcm = SHTensor(SHType.uint32, 0x12000000, BufferType.TCM, (M,), None, 'ids_1tile_tcm', tcm_region=valid_tnsr.tcm_region)
        else:
            ids_1tile_tcm = SHTensor(
                SHType.uint32,
                valid_tnsr.addr + offset,
                BufferType.TCM,
                (M,),
                None,
                'ids_1tile_tcm',
                tcm_region=valid_tnsr.tcm_region,
                #  addr_generator=self.ctx.rgen1,
                addr_generator=None,
            )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=cos_tnsr.addr,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_1core = cos_4core.clone(
            name=TN.Rope.cos_1core,
            strides=None,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_ * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_1core = sin_4core.clone(
            name=TN.Rope.sin_1core,
            strides=None,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
        }
        vars = []
        return load_tensors, vars

    def rope_load_12(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        # K'=1  K'=2
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K'pad,8 -> rdma -> 1,M/4,K'pad,8 -> dlt -> 1,M/4,K',8
        in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr = tensor_list
        K_pad = cos_tnsr.shape[2]
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        tile = self.ctx.tile

        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        cs_slice_strides = [
            [K_ * 8 * cos_tnsr.ele_bytes // L2.DLT_UNITS, M_core, 1, 1],
            [1, K_pad * 8 * cos_tnsr.ele_bytes // L2.DLT_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            # dtype=SHType.bf16,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        offset = self.ctx.loops_i * tile * 4
        # offset = 0
        if static:
            ids_1tile_tcm = SHTensor(SHType.uint32, 0x12000000, BufferType.TCM, (M,), None, 'ids_1tile_tcm', tcm_region=valid_tnsr.tcm_region)
        else:
            ids_1tile_tcm = SHTensor(
                SHType.uint32,
                valid_tnsr.addr + offset,
                BufferType.TCM,
                (M,),
                None,
                'ids_1tile_tcm',
                tcm_region=valid_tnsr.tcm_region,
                #  addr_generator=self.ctx.rgen1,
                addr_generator=None,
            )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=cos_tnsr.addr,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_dlt = cos_4core.clone(
            name='cos_dlt',
            shape=[1, 1, M_core, K_, K8],
            strides=cs_slice_strides,
        )
        cos_1core = cos_dlt.clone(
            name=TN.Rope.cos_1core,
            strides=None,
            addr=tmp_space_l[4].addr,
            loc=tmp_space_l[4].loc,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_dlt = sin_4core.clone(
            name='sin_dlt',
            shape=[1, 1, M_core, K_, K8],
            strides=cs_slice_strides,
        )
        sin_1core = sin_dlt.clone(
            name=TN.Rope.sin_1core,
            strides=None,
            addr=tmp_space_l[5].addr,
            loc=tmp_space_l[5].loc,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
            cos_dlt.name: cos_dlt,
            sin_dlt.name: sin_dlt,
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
        }
        vars = []
        return load_tensors, vars

    def rope_load_13(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        # prefill
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> rdma -> 1,M/4,K',8
        in_data_tnsr, cos_tnsr, sin_tnsr = tensor_list
        K_pad = cos_tnsr.shape[2]
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        tile = self.ctx.tile

        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            # dtype=SHType.bf16,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=cos_tnsr.addr,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_1core = cos_4core.clone(
            name=TN.Rope.cos_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=sin_tnsr.addr,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_1core = sin_4core.clone(
            name=TN.Rope.sin_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
        }
        vars = []
        return load_tensors, vars

    def rope_load_16(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        # prefill
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K',8 -> rdma -> 1,M/4,K',8
        in_data_tnsr, cos_tnsr, sin_tnsr = tensor_list
        K_pad = cos_tnsr.shape[2]
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes
        offset = self.ctx.past_valid_len * K_pad * K8 * ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            # dtype=SHType.bf16,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=cos_tnsr.addr + offset,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_1core = cos_4core.clone(
            name=TN.Rope.cos_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=sin_tnsr.addr + offset,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_1core = sin_4core.clone(
            name=TN.Rope.sin_1core,
            shape=[1, 1, M_core, K_, K8],
            strides=None,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
        }
        vars = []
        return load_tensors, vars

    def rope_load_17(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM, static=False):
        # K'=1  K'=2
        #   1,K',M,16 -> 1,K',M/4,16 -> x1&x2 2,M/4,K',8
        #   1,max,K'pad,8 -> rdma -> 1,M/4,K'pad,8 -> dlt -> 1,M/4,K',8
        if len(tensor_list) == 3:
            in_data_tnsr, cos_tnsr, sin_tnsr = tensor_list
        elif len(tensor_list) == 4:
            in_data_tnsr, cos_tnsr, sin_tnsr, valid_tnsr = tensor_list
        else:
            raise ValueError(f"rope_load_17 expects 3 or 4 arguments, got {len(tensor_list)}")
        K_pad = cos_tnsr.shape[2]
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        K8 = 8
        ele_bytes = in_data_tnsr.ele_bytes
        cs_offset = self.ctx.past_valid_len * K_pad * K8 * ele_bytes

        K8 = cos_tnsr.shape[-1]
        K2 = 2
        ele_bytes = in_data_tnsr.ele_bytes

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_split_strides = None
        x_trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]

        tcm_4core_strides_cs = [
            [M_core * K_pad * K8 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        cs_slice_strides = [
            [K_ * 8 * cos_tnsr.ele_bytes // L2.DLT_UNITS, M_core, 1, 1],
            [1, K_pad * 8 * cos_tnsr.ele_bytes // L2.DLT_UNITS, 0, 0],
        ]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            # dtype=SHType.bf16,
        )
        x_1core_trans = x_4core.clone(
            name="x_1core_trans",
            shape=[1, 2, K_, M_core, K8],  # 1,K',M//core_num,K16 -> 2,M//core_num,K',K8
            strides=x_split_strides,
        )
        x_1core = x_1core_trans.clone(
            name=TN.Rope.x_1core,
            shape=[1, 2, M_core, K_, K8],
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=x_trans_strides,
        )

        cos_1tile_tcm = cos_tnsr.clone(
            name=TN.Rope.cos_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=cos_tnsr.addr + cs_offset,
        )  # 1,max,K',K8 -> 1,M,K',,K8 -> 1,M_core,K',K8
        cos_4core = cos_1tile_tcm.clone(
            name=TN.Rope.cos_4core,
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
            strides=tcm_4core_strides_cs,
        )
        cos_dlt = cos_4core.clone(
            name='cos_dlt',
            shape=[1, 1, M_core, K_, K8],
            strides=cs_slice_strides,
        )
        cos_1core = cos_dlt.clone(
            name=TN.Rope.cos_1core,
            strides=None,
            addr=tmp_space_l[4].addr,
            loc=tmp_space_l[4].loc,
        )
        sin_1tile_tcm = sin_tnsr.clone(
            name=TN.Rope.sin_1tile_tcm,
            shape=[1, M, K_pad * K8],
            addr=sin_tnsr.addr + cs_offset,
        )
        sin_4core = sin_1tile_tcm.clone(
            name=TN.Rope.sin_4core,
            addr=tmp_space_l[3].addr,
            loc=tmp_space_l[3].loc,
            strides=tcm_4core_strides_cs,
        )
        sin_dlt = sin_4core.clone(
            name='sin_dlt',
            shape=[1, 1, M_core, K_, K8],
            strides=cs_slice_strides,
        )
        sin_1core = sin_dlt.clone(
            name=TN.Rope.sin_1core,
            strides=None,
            addr=tmp_space_l[5].addr,
            loc=tmp_space_l[5].loc,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
            x_1core_trans.name: x_1core_trans,
            cos_1tile_tcm.name: cos_1tile_tcm,
            cos_4core.name: cos_4core,
            cos_1core.name: cos_1core,
            sin_1tile_tcm.name: sin_1tile_tcm,
            sin_4core.name: sin_4core,
            sin_1core.name: sin_1core,
            'cos_tnsr': cos_tnsr,
            cos_dlt.name: cos_dlt,
            sin_dlt.name: sin_dlt,
        }
        vars = []
        return load_tensors, vars

    def rope_store_1(self, tensor_list, tmp_space_l, mode='q', special_dlt=False):
        # rope q & k prefill
        # 2,1,1,M,8 -> 1,1,M,2,8 = 1,1,M,16 -> 1,4,M,16 or 1.M'.4,M16,2,8
        # 2,1,1,1,8 -> 1,1,1,2,8 = 1,1,1,16 -> 4 wdma -> 1,4,1,16
        sub_tnsr, out_data_tnsr, in_data_tnsr = tensor_list

        K16 = out_data_tnsr.shape[-1]
        K8 = K16 // 2
        if mode == 'q':
            M_out = out_data_tnsr.shape[2]
        elif mode == 'k':
            M_out = in_data_tnsr.shape[2]
        else:
            assert False, f'{mode} wrong mode!'
        M = in_data_tnsr.shape[2]
        K_ = in_data_tnsr.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num

        if special_dlt and K_core == 1:
            dlt_strides = [
                [2, 1, 1, 1],
                [2, 0, 0, 0],
            ]  # combine sub & add data 8*2 + 8*2, they were split by vector unit limit(32)
        else:
            dlt_strides = [
                [2, M_out, K_core, 1],
                [M * K_core, 1, M, 0],
            ]
        x_tcm_4core_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split([K_, M, K16], L2.CORE_STRIDE, core_num)

        if out_data_tnsr.strides is None:
            if mode == 'q':
                x_tcm_trans_strides = None
            elif mode == 'k':
                x_tcm_trans_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).trans_0213([1, K_, out_data_tnsr.shape[1], 16 * 16], 'dst')
            else:
                assert False, f'{mode} wrong mode!'
        else:
            x_tcm_trans_strides = out_data_tnsr.strides

        dlt_trans_in = sub_tnsr.clone(
            name=TN.Rope.dlt_trans_in,
            shape=[2, *sub_tnsr.shape],
            # shape=[2, *sub_tnsr.shape[:2], M_out, sub_tnsr.shape[3]],
            strides=dlt_strides,
        )  # 2,1,K_core,M_out,k8
        dlt_trans_out = dlt_trans_in.clone(
            name=TN.Rope.dlt_trans_out,
            shape=[
                dlt_trans_in.shape[1],
                dlt_trans_in.shape[2],
                dlt_trans_in.shape[3],
                dlt_trans_in.shape[0] * dlt_trans_in.shape[4],
            ],  # 1,K_core,M_out,2*K8
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        x_4core_pref = dlt_trans_out.clone(
            name=TN.Rope.x_4core_pref,
            shape=self.reshape.split_0(out_data_tnsr.shape, out_data_tnsr.tile_map.axis, out_data_tnsr.tile_map.tile_num),  # 1,4,M,K16
            strides=x_tcm_4core_strides,
        )
        x_1tile_pref = out_data_tnsr.clone(
            name=TN.Rope.x_1tile_pref,
            shape=x_4core_pref.shape,
            strides=x_tcm_trans_strides,
        )
        if K_core <= 4:
            x_shape = [
                64,
            ]
        else:
            x_shape = dlt_trans_out.shape
        x_1core_dcod = dlt_trans_out.clone(
            name=TN.Rope.x_1core_dcod,
            shape=x_shape,
        )
        x_1tile_dcod = out_data_tnsr.clone(
            name=TN.Rope.x_1tile_dcod,
            shape=x_1core_dcod.shape,
        )
        store_tensors = {
            dlt_trans_in.name: dlt_trans_in,
            dlt_trans_out.name: dlt_trans_out,
            x_4core_pref.name: x_4core_pref,
            x_1tile_pref.name: x_1tile_pref,
            x_1core_dcod.name: x_1core_dcod,
            x_1tile_dcod.name: x_1tile_dcod,
        }
        vars = []
        return store_tensors, vars

    def rope_store_2(self, tensor_list, tmp_space_l, mode='begin'):
        # rope k decode
        # 2,1,1,1,8 = 2,8 -> old 1,1,1,Ln+1,K16 -> 1,1,4,Ln+1,K16 -> old 1,L',4,L16,K16 or 1,L'+1,4,L16,K16
        dlt_concat_in, valid_tnsr, old_data_tnsr, out_data_tnsr = tensor_list

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]
        K_core = dlt_concat_in.shape[2]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        concat_out_strides = [
            [K16 * self.ele_bytes // L2.DLT_UNITS, K_core, 1, 1],
            [1, L16 * K16 * self.ele_bytes // L2.DLT_UNITS, 0, 0],
        ]
        old_x_tcm_4core_stirdes = [
            [K_core * L16 * K16 * self.ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]
        vars = []
        valid_len = valid_tnsr.var
        if mode == 'begin':
            old_data_addr = Var('old_data_addr', SHType.int64)
            old_data_addr.value = out_data_tnsr.addr + valid_len // 16 * K_ * 16 * 16 * self.ele_bytes
            vars.append(old_data_addr)
        elif mode == 'last':
            # valid_len = valid_tnsr.var%16
            old_data_addr = out_data_tnsr.addr
        else:
            assert False, f'{mode} wrong mode!'

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.slice_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,L',K',L16,K16 -> 1,1,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=old_x_tcm_4core_stirdes,
        )
        imm_gen_in = old_data_tnsr.clone(
            name=TN.Rope.imm_gen_in,
            shape=self.reshape.split_0(old_x_1tile_tcm.shape, 2, core_num),  # 1,1,K',L16,K16 -> 1,1,K'//CORE NUM,L16,K16
            addr=0,
            loc=BufferType.L2)
        imm_gen_out = imm_gen_in.clone(
            name=TN.Rope.imm_gen_out,
            addr=old_x_4core.addr,
            loc=old_x_4core.loc,
        )

        concat_addr = Var('concat_addr', SHType.int64)
        concat_addr.value = old_x_4core.addr + valid_len % 16 * 16 * self.ele_bytes
        vars.append(concat_addr)
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=concat_addr,
            strides=concat_out_strides,
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=old_x_1tile_tcm.shape,
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )
        store_tensors = {
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            imm_gen_in.name: imm_gen_in,
            imm_gen_out.name: imm_gen_out,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def rope_store_3(self, tensor_list, tmp_space_l, mode='q', special_dlt=False):
        # decode
        # 2,1,k_core,M,8 -> 1,k_core,M,2,8 = 1,k_core,M,16 -> 1,K',1,16 or 1.M'.K',M16,2,8
        # 2,1,k_core,1,8 -> 1,1,k_core,2,8 = 1,k_core,1,16 -> 4 wdma -> 1,K',1,16
        sub_tnsr, out_data_tnsr, in_data_tnsr = tensor_list

        K16 = out_data_tnsr.shape[-1]
        K8 = K16 // 2
        if mode == 'q':
            M_out = out_data_tnsr.shape[2]
        elif mode == 'k':
            M_out = in_data_tnsr.shape[2]
        else:
            assert False, f'{mode} wrong mode!'
        M = sub_tnsr.shape[2]
        K_core = sub_tnsr.shape[1]

        if special_dlt and K_core == 1:
            dlt_strides = [
                [2, 1, 1, 1],
                [2, 0, 0, 0],
            ]  # combine sub & add data 8*2 + 8*2, they were split by vector unit limit(32)
        else:
            dlt_strides = [
                [2, M_out, K_core, 1],
                [M * K_core, 1, M, 0],
            ]

        dlt_trans_in = sub_tnsr.clone(
            name=TN.Rope.dlt_trans_in,
            # shape=[2, *sub_tnsr.shape],
            shape=[2, *sub_tnsr.shape[:2], M_out, sub_tnsr.shape[3]],
            strides=dlt_strides,
        )  # 2,1,K_core,M_out,k8
        dlt_trans_out = dlt_trans_in.clone(
            name=TN.Rope.dlt_trans_out,
            shape=[
                dlt_trans_in.shape[1],
                dlt_trans_in.shape[2],
                dlt_trans_in.shape[3],
                dlt_trans_in.shape[0] * dlt_trans_in.shape[4],
            ],  # 1,K_core,M_out,2*K8
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )

        if K_core <= 4:
            x_shape = [
                64,
            ]
        else:
            x_shape = dlt_trans_out.shape
        x_1core_dcod = dlt_trans_out.clone(
            name=TN.Rope.x_1core_dcod,
            shape=x_shape,
        )
        x_1tile_dcod = out_data_tnsr.clone(
            name=TN.Rope.x_1tile_dcod,
            shape=x_1core_dcod.shape,
        )
        store_tensors = {
            dlt_trans_in.name: dlt_trans_in,
            dlt_trans_out.name: dlt_trans_out,
            x_1core_dcod.name: x_1core_dcod,
            x_1tile_dcod.name: x_1tile_dcod,
        }
        vars = []
        return store_tensors, vars

    def rope_store_4(self, tensor_list, tmp_space_l, mode='q', core_num=L2.CORE_NUM):
        # 2,K',M//4,8 -> M//4,K',16-> wdma -> M,K',16
        sub_tnsr, out_data_tnsr, in_data_tnsr = tensor_list

        K16 = out_data_tnsr.shape[-1]
        K8 = K16 // 2
        M = in_data_tnsr.shape[2]
        M_core = M // core_num
        M4 = 4
        K_ = in_data_tnsr.shape[1]
        ele_bytes = sub_tnsr.ele_bytes
        out_ele_bytes = out_data_tnsr.ele_bytes

        x_tcm_4core_strides = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]

        if mode == 'q':
            x_tcm_trans_strides = out_data_tnsr.strides
        else:
            x_tcm_trans_strides = [
                [16 * 16 * out_ele_bytes // L2.DMA_UNITS, M // 16, K_, 1],
                [1, K_ * 16 * 16 * out_ele_bytes // L2.DMA_UNITS, 16 * 16 * out_ele_bytes // L2.DMA_UNITS, 0],
            ]

        dlt_trans_in = sub_tnsr.clone(
            name=TN.Rope.dlt_trans_in,
            shape=[2, *sub_tnsr.shape],
        )  # 2,1,K_,M_core,k8
        dlt_trans_out = dlt_trans_in.clone(
            name=TN.Rope.dlt_trans_out,
            shape=[1, K_, M_core, K16],  # 1,K_,M_core,2*K8
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        x_4core_pref = dlt_trans_out.clone(
            name=TN.Rope.x_4core_pref,
            shape=self.reshape.split_0(out_data_tnsr.shape, out_data_tnsr.tile_map.axis, out_data_tnsr.tile_map.tile_num),  # 1,K',M,K16
            strides=x_tcm_4core_strides,
        )
        x_1tile_pref = out_data_tnsr.clone(
            name=TN.Rope.x_1tile_pref,
            shape=x_4core_pref.shape,
            strides=x_tcm_trans_strides,
        )

        store_tensors = {
            dlt_trans_in.name: dlt_trans_in,
            dlt_trans_out.name: dlt_trans_out,
            x_4core_pref.name: x_4core_pref,
            x_1tile_pref.name: x_1tile_pref,
        }
        vars = []
        return store_tensors, vars

    def rope_store_5(self, tensor_list, tmp_space_l):
        # rope k decode
        # 2,1,1,1,8 = 2,8 -> old 1,1,1,Ln+1,K16 -> 1,1,4,Ln+1,K16 -> old 1,L',4,L16,K16 or 1,L'+1,4,L16,K16
        dlt_concat_in, old_data_tnsr, out_data_tnsr, ctx = tensor_list
        valid_len = ctx.valid_len
        past_addr = ctx.past_addr
        loops_j = ctx.loops_key1
        M_core = dlt_concat_in.shape[2]
        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]

        # core_num = L2.CORE_NUM
        core_num = 1

        concat_out_strides = [
            [K16 * self.ele_bytes // L2.DLT_UNITS, K_, 1, 1],
            [1, L16 * K16 * self.ele_bytes // L2.DLT_UNITS, 0, 0],
        ]
        # concat_out_strides=[[dlt_concat_in.ele_bytes, K_*M_core, 1, 1],
        #              [1, dlt_concat_in.ele_bytes, 0, 0]]
        old_x_tcm_4core_stirdes = None

        vars = []
        old_data_addr = past_addr
        old_data_l2 = tmp_space_l[0].addr
        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.slice_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,L',K',L16,K16 -> 1,1,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            addr=old_data_l2 + loops_j * L2.L2_SIZE,
            loc=tmp_space_l[0].loc,
            strides=old_x_tcm_4core_stirdes,
        )
        imm_gen_in = old_data_tnsr.clone(
            name=TN.Rope.imm_gen_in,
            shape=self.reshape.split_0(old_x_1tile_tcm.shape, 2, core_num),  # 1,1,K',L16,K16 -> 1,1,K'//CORE NUM,L16,K16
            addr=0,
            loc=BufferType.L2)
        imm_gen_out = imm_gen_in.clone(
            name=TN.Rope.imm_gen_out,
            addr=old_data_l2,
            loc=old_x_4core.loc,
        )

        concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=concat_addr,
            strides=concat_out_strides,
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=old_x_1tile_tcm.shape,
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )
        store_tensors = {
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            imm_gen_in.name: imm_gen_in,
            imm_gen_out.name: imm_gen_out,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def rope_store_6(self, tensor_list, tmp_space_l, core_num=4):
        # rope k decode static
        # 2,1,1,1,8 = 2,8 -> old 1,1,1,Ln+1,K16 -> 1,1,4,Ln+1,K16 -> old 1,L',4,L16,K16 or 1,L'+1,4,L16,K16
        static = True
        dlt_concat_in, old_data_tnsr, out_data_tnsr, ctx = tensor_list
        if static:
            valid_len = 31
            past_addr = 0x13000000
            loops_j = 0
        else:
            valid_len = ctx.valid_len
            past_addr = ctx.past_addr
            loops_j = ctx.loops_key1

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]
        ele_bytes = out_data_tnsr.ele_bytes
        M = 16
        M_core = M // core_num

        concat_out_strides = [
            [K16 * self.ele_bytes // L2.DLT_UNITS, K_, 1, 1],
            [1, L16 * K16 * self.ele_bytes // L2.DLT_UNITS, 0, 0],
        ]
        old_x_tcm_4core_stirdes = [
            [M_core * K_ * L16 * K16 * ele_bytes // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        vars = []
        old_data_addr = past_addr
        old_data_l2 = tmp_space_l[0].addr

        M_128align = (M * 4 + 127) // 128 * 128
        old_ids_1tile_tcm = SHTensor(SHType.uint32, 0x12000000, BufferType.TCM, (M_128align,), None, 'old_ids_1tile_tcm', tcm_region=TCMRegion.Online)
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,1,K',L16,K16 -> 1,batch,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            addr=old_data_l2 + loops_j * L2.L2_SIZE,
            loc=tmp_space_l[0].loc,
            strides=old_x_tcm_4core_stirdes,
        )  # 1,batch,K',L16,K16 -> 1,batch/4,K',L16,K16

        dlt_ids_1tile_tcm = SHTensor(SHType.uint16, 0x12000000, BufferType.TCM, (
            M,
            K_,
        ), None, 'dlt_ids_1tile_tcm', tcm_region=TCMRegion.Online)
        dlt_ids_1core = dlt_ids_1tile_tcm.clone(
            name='dlt_ids_1core',
            addr=tmp_space_l[0].addr,
            loc=BufferType.L2,
            addr_generator=None,
            strides=None,  # broadcast 4 core
        )

        dlt_ids_lut = dlt_ids_1core.clone(
            name='dlt_ids_lut',
            shape=[
                M_core,
            ],
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=concat_addr,
            strides=concat_out_strides,  # TODO: scatter
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            # shape=[1,1,K_,L16,K16],
            shape=[1, M, K_, L16, K16],
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
            strides=old_x_tcm_4core_stirdes,  # TODO: scatter
        )
        store_tensors = {
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            dlt_ids_1tile_tcm.name: dlt_ids_1tile_tcm,
            dlt_ids_1core.name: dlt_ids_1core,
            dlt_ids_lut.name: dlt_ids_lut,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def rope_store_7(self, tensor_list, tmp_space_l, core_num=4, static=False):
        dlt_concat_in, old_data_tnsr, out_data_tnsr, past_addr_tnsr, past_valid_tnsr, ctx = tensor_list

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]
        ele_bytes = out_data_tnsr.ele_bytes
        tile = self.ctx.tile
        if static:
            M = 16
        else:
            M = out_data_tnsr.shape[1]
        M_core = M // core_num

        old_x_tcm_4core_stirdes = [
            [M_core * K_ * L16 * K16 * ele_bytes // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        vars = []
        old_data_addr = 0  # kv cache base addr
        old_data_l2 = tmp_space_l[1].addr

        # M_128align = (M + 31) // 32 * 32
        M_128align = M
        if static:
            old_ids_1tile_addr = 0x12000000
        else:
            old_ids_1tile_addr = past_addr_tnsr.var
        # offset = self.ctx.loops_i*tile*4
        offset = 0
        old_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            old_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'old_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen1,
            addr_generator=None,
        )
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.L2,
        )

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,1,K',L16,K16 -> 1,batch,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            # addr=old_data_l2 + loops_j*L2.L2_SIZE,
            addr=old_data_l2,
            loc=tmp_space_l[1].loc,
            strides=old_x_tcm_4core_stirdes,
        )  # 1,batch,K',L16,K16 -> 1,batch/4,K',L16,K16

        if static:
            dlt_ids_1tile_addr = 0x12000000
        else:
            dlt_ids_1tile_addr = past_valid_tnsr.var
        # offset = self.ctx.loops_i*(tile//L2.CORE_NUM)*K_*2
        offset = 0
        shape = (
            self.ctx.loops * tile,
            K_,
        )  # TILING M
        # shape = (M, self.ctx.loops*tile,)    # TILING K_
        # shape = (M, K_)
        tiling_k_strides = None
        # tiling_k_strides = [
        #     [tile*2//L2.DLT_UNITS, M_core, 1, 1],
        #     [1, K_*2//L2.DLT_UNITS, 0, 0],
        # ]
        dlt_ids_1tile_tcm = SHTensor(
            SHType.uint16,
            dlt_ids_1tile_addr + offset,
            BufferType.TCM,
            shape,
            None,
            'dlt_ids_1tile_tcm',
            tcm_region=past_valid_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen3,
        )
        dlt_ids_4core = dlt_ids_1tile_tcm.clone(
            name='dlt_ids_4core',
            addr=tmp_space_l[0].addr,
            loc=BufferType.L2,  # broadcast 4 core
        )
        dlt_ids_1core = dlt_ids_4core.clone(
            name='dlt_ids_1core',
            shape=[M_core, K_],
            strides=tiling_k_strides,
        )
        dlt_ids_lut = dlt_ids_1core.clone(
            name='dlt_ids_lut',
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        # concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_in.ele_bytes
        offset = 0
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=old_data_l2 - offset,
            # addr=old_data_l2,
            # shape=[M_core * K_, K16],
            shape=[M_core, K_, K16],
            # strides=[[dlt_concat_in.ele_bytes, K_, M_core, 1],
            #          [1, dlt_concat_in.ele_bytes, K_*L16*dlt_concat_in.ele_bytes,0]],
            strides=[[dlt_concat_in.ele_bytes, K_ * M_core, 1, 1], [1, dlt_concat_in.ele_bytes, 0, 0]],
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=[1, M, K_, L16, K16],
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )
        store_tensors = {
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            dlt_ids_1tile_tcm.name: dlt_ids_1tile_tcm,
            dlt_ids_4core.name: dlt_ids_4core,
            dlt_ids_1core.name: dlt_ids_1core,
            dlt_ids_lut.name: dlt_ids_lut,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def rope_store_8(self, tensor_list, tmp_space_l, core_num=4, static=False):
        dlt_concat_in, old_data_tnsr, out_data_tnsr, past_addr_tnsr, past_valid_tnsr, ctx = tensor_list

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[-3]
        ele_bytes = dlt_concat_in.ele_bytes
        out_ele_bytes = out_data_tnsr.ele_bytes
        tile = self.ctx.tile
        if static:
            M = 16
        else:
            M = out_data_tnsr.shape[1]
        M_core = M // core_num

        old_x_tcm_4core_stirdes = [
            [M_core * K_ * L16 * K16 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        vars = []
        old_data_addr = 0  # kv cache base addr
        old_data_l2 = tmp_space_l[1].addr

        # M_128align = (M + 31) // 32 * 32
        M_128align = M
        if static:
            old_ids_1tile_addr = 0x12000000
        else:
            old_ids_1tile_addr = past_addr_tnsr.addr
        offset = self.ctx.loops_i * tile * 4
        # offset = 0
        old_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            old_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'old_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen1,
            addr_generator=None,
        )
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.L2,
        )

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,1,K',L16,K16 -> 1,batch,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            # addr=old_data_l2 + loops_j*L2.L2_SIZE,
            addr=old_data_l2,
            loc=tmp_space_l[1].loc,
            strides=old_x_tcm_4core_stirdes,
        )  # 1,batch,K',L16,K16 -> 1,batch/4,K',L16,K16

        if static:
            dlt_ids_1tile_addr = 0x12000000
        else:
            dlt_ids_1tile_addr = past_valid_tnsr.addr
        offset = self.ctx.loops_i * tile * K_ * 2
        # offset = 0
        shape = (
            self.ctx.loops * tile,
            K_,
        )  # TILING M
        # shape = (M, self.ctx.loops*tile,)    # TILING K_
        # shape = (M, K_)
        tiling_k_strides = None
        # tiling_k_strides = [
        #     [tile*2//L2.DLT_UNITS, M_core, 1, 1],
        #     [1, K_*2//L2.DLT_UNITS, 0, 0],
        # ]
        dlt_ids_1tile_tcm = SHTensor(
            SHType.uint16,
            dlt_ids_1tile_addr + offset,
            BufferType.TCM,
            shape,
            None,
            'dlt_ids_1tile_tcm',
            tcm_region=past_valid_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen3,
        )
        dlt_ids_4core = dlt_ids_1tile_tcm.clone(
            name='dlt_ids_4core',
            addr=tmp_space_l[0].addr,
            loc=BufferType.L2,  # broadcast 4 core
        )

        dlt_ids = dlt_ids_4core.clone(
            name='dlt_ids',
            shape=[core_num, M_core * K_],
            addr=tmp_space_l[2].addr,
            strides=None,
        )
        lut_align = L2.DLT_UNITS // dlt_ids_4core.ele_bytes
        MK_pad = (M_core * K_ + (lut_align - 1)) // lut_align * lut_align
        dlt_ids_pad = dlt_ids.clone(
            name='dlt_ids_pad',
            shape=[core_num, MK_pad],
            addr=tmp_space_l[0].addr,
            strides=None,
        )
        dlt_ids_1core = dlt_ids_pad.clone(
            name='dlt_ids_1core',
            shape=[1, MK_pad],
            strides=tiling_k_strides,
        )
        dlt_ids_lut = dlt_ids_1core.clone(
            name='dlt_ids_lut',
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        # concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_in.ele_bytes
        offset = 0
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=old_data_l2 - offset,
            # addr=old_data_l2,
            # shape=[M_core * K_, K16],
            shape=[M_core, K_, K16],
            # strides=[[dlt_concat_in.ele_bytes, K_, M_core, 1],
            #          [1, dlt_concat_in.ele_bytes, K_*L16*dlt_concat_in.ele_bytes,0]],
            strides=[[dlt_concat_in.ele_bytes, K_ * M_core, 1, 1], [1, dlt_concat_in.ele_bytes, 0, 0]],
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=[1, M, K_, L16, K16],
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
            # dtype=SHType.bf16,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )
        store_tensors = {
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            dlt_ids_1tile_tcm.name: dlt_ids_1tile_tcm,
            dlt_ids.name: dlt_ids,
            dlt_ids_pad.name: dlt_ids_pad,
            dlt_ids_4core.name: dlt_ids_4core,
            dlt_ids_1core.name: dlt_ids_1core,
            dlt_ids_lut.name: dlt_ids_lut,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def rope_store_9(self, tensor_list, tmp_space_l, core_num=4, static=False):
        dlt_concat_in, old_data_tnsr, out_data_tnsr, past_addr_tnsr, past_valid_tnsr, ctx = tensor_list

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]
        ele_bytes = out_data_tnsr.ele_bytes
        tile = self.ctx.tile
        if static:
            M = 16
        else:
            M = out_data_tnsr.shape[1]
        M_core = M // core_num

        old_x_tcm_4core_stirdes = [
            [M_core * K_ * L16 * K16 * ele_bytes // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        vars = []
        old_data_addr = 0  # kv cache base addr
        old_data_l2 = tmp_space_l[1].addr

        # M_128align = (M + 31) // 32 * 32
        M_128align = M
        if static:
            old_ids_1tile_addr = 0x12000000
        else:
            old_ids_1tile_addr = past_addr_tnsr.var
        # offset = self.ctx.loops_i*tile*4
        offset = 0
        old_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            old_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'old_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen1,
            addr_generator=None,
        )
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.L2,
        )

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,1,K',L16,K16 -> 1,batch,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            # addr=old_data_l2 + loops_j*L2.L2_SIZE,
            addr=old_data_l2,
            loc=tmp_space_l[1].loc,
            strides=old_x_tcm_4core_stirdes,
        )  # 1,batch,K',L16,K16 -> 1,batch/4,K',L16,K16

        if static:
            dlt_ids_1tile_addr = 0x12000000
        else:
            dlt_ids_1tile_addr = past_valid_tnsr.var
        # offset = self.ctx.loops_i*(tile//L2.CORE_NUM)*K_*2
        # offset = 0
        shape = (
            self.ctx.loops * tile,
            K_,
        )  # TILING M
        # shape = (M, self.ctx.loops*tile,)    # TILING K_
        tiling_k_strides = None
        # tiling_k_strides = [
        #     [tile*2//L2.DLT_UNITS, M_core, 1, 1],
        #     [1, K_*2//L2.DLT_UNITS, 0, 0],
        # ]
        dlt_ids_1tile_tcm = SHTensor(
            SHType.uint16,
            dlt_ids_1tile_addr + offset,
            BufferType.TCM,
            shape,
            None,
            'dlt_ids_1tile_tcm',
            tcm_region=past_valid_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen3,
        )
        dlt_ids_4core = dlt_ids_1tile_tcm.clone(
            name='dlt_ids_4core',
            addr=tmp_space_l[0].addr,
            loc=BufferType.L2,  # broadcast 4 core
        )
        dlt_ids_1core = dlt_ids_4core.clone(
            name='dlt_ids_1core',
            shape=[M_core, K_],
            strides=tiling_k_strides,
        )
        dlt_ids_lut = dlt_ids_1core.clone(
            name='dlt_ids_lut',
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        dlt_ids_scalar = dlt_ids_4core.clone(
            name='dlt_ids_scalar',
            shape=[
                1,
            ],
            dtype=SHType,
            # scalar=self.ctx.loops_i*(tile//core_num)*K_*16,
            scalar=16,
        )
        dlt_ids_sub = dlt_ids_4core.clone(
            name='dlt_ids_sub',
            addr=tmp_space_l[2].addr,
            loc=tmp_space_l[2].loc,
        )

        # concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_in.ele_bytes
        offset = 0
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=old_data_l2 - offset,
            # addr=old_data_l2,
            # shape=[M_core * K_, K16],
            shape=[M_core, K_, K16],
            # strides=[[dlt_concat_in.ele_bytes, K_, M_core, 1],
            #          [1, dlt_concat_in.ele_bytes, K_*L16*dlt_concat_in.ele_bytes,0]],
            strides=[[dlt_concat_in.ele_bytes, K_ * M_core, 1, 1], [1, dlt_concat_in.ele_bytes, 0, 0]],
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=[1, M, K_, L16, K16],
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )

        store_tensors = {
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            dlt_ids_1tile_tcm.name: dlt_ids_1tile_tcm,
            dlt_ids_4core.name: dlt_ids_4core,
            dlt_ids_1core.name: dlt_ids_1core,
            dlt_ids_lut.name: dlt_ids_lut,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
            dlt_ids_sub.name: dlt_ids_sub,
            dlt_ids_scalar.name: dlt_ids_scalar,
        }
        return store_tensors, vars

    def rope_store_11(self, tensor_list, tmp_space_l, core_num=4, static=False):
        dlt_trans_in, out_data_tnsr, in_data_tnsr, past_addr_tnsr = tensor_list
        K16 = out_data_tnsr.shape[-1]
        M16 = out_data_tnsr.shape[-2]
        K_ = out_data_tnsr.shape[-3]
        M_core = dlt_trans_in.shape[1]
        M_ = (M_core * core_num) // M16
        M_core_ = M_core // M16
        ele_bytes = in_data_tnsr.ele_bytes

        x_tcm_4core_stirdes = [
            [M_core_ * K_ * M16 * K16 * ele_bytes // L2.DMA_UNITS, core_num, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        # M_128align = (M_ + 31) // 32 * 32
        M_128align = M_
        if static:
            old_ids_1tile_addr = 0x12000000
        else:
            old_ids_1tile_addr = past_addr_tnsr.addr
        tile = self.ctx.tile
        offset = self.ctx.loops_i * tile * 4

        # offset = 0
        old_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            old_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'old_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            addr_generator=None,
        )
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.L2,
        )

        dlt_trans_out = dlt_trans_in.clone(
            name=TN.Rope.dlt_trans_out,
            shape=[1, M_core_, K_, M16, K16],
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        x_4core = dlt_trans_out.clone(
            name=TN.Rope.x_4core,
            shape=[1, M_, K_, M16, K16],
            strides=x_tcm_4core_stirdes,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
        )
        store_tensors = {
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            dlt_trans_in.name: dlt_trans_in,
            dlt_trans_out.name: dlt_trans_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        vars = []
        return store_tensors, vars

    def rope_store_12(self, tensor_list, tmp_space_l, core_num=4, static=False):
        # new_addr_tnsr ,  clear new page 0
        dlt_concat_in, old_data_tnsr, out_data_tnsr, new_addr_tnsr, past_addr_tnsr, past_valid_tnsr, ctx = tensor_list

        L16 = out_data_tnsr.shape[-2]
        K16 = out_data_tnsr.shape[-1]
        K_ = out_data_tnsr.shape[2]
        ele_bytes = dlt_concat_in.ele_bytes
        out_ele_bytes = out_data_tnsr.ele_bytes
        tile = self.ctx.tile
        if static:
            M = 16
        else:
            M = out_data_tnsr.shape[1]
        M_core = M // core_num

        old_x_tcm_4core_stirdes = [
            [M_core * K_ * L16 * K16 * ele_bytes // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
        ]

        vars = []
        old_data_addr = 0  # kv cache base addr
        old_data_l2 = tmp_space_l[1].addr

        # M_128align = (M + 31) // 32 * 32
        M_128align = M
        if static:
            new_ids_1tile_addr = 0x13000000
            old_ids_1tile_addr = 0x12000000
        else:
            # new_ids_1tile_addr = new_addr_tnsr.var
            new_ids_1tile_addr = past_addr_tnsr.var
            old_ids_1tile_addr = past_addr_tnsr.var
        offset = self.ctx.loops_i * tile * 4
        new_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            new_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'new_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            addr_generator=None,
        )
        new_ids_1core = new_ids_1tile_tcm.clone(
            name='new_ids_1core',
            addr=0,
            loc=BufferType.L2,
        )

        old_ids_1tile_tcm = SHTensor(
            SHType.uint32,
            old_ids_1tile_addr + offset,
            BufferType.TCM,
            (M_128align,),
            None,
            'old_ids_1tile_tcm',
            tcm_region=past_addr_tnsr.tcm_region,
            addr_generator=None,
        )
        old_ids_1core = old_ids_1tile_tcm.clone(
            name='old_ids_1core',
            addr=0,
            loc=BufferType.Param_WDMA_Scatter,
        )

        old_x_1tile_tcm = old_data_tnsr.clone(
            name=TN.Rope.old_x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(
                old_data_tnsr.shape,
                old_data_tnsr.tile_map.axis,
                old_data_tnsr.tile_map.tile_num,
            ), 1, 1),  # 1,1,K',L16,K16 -> 1,batch,K',L16,K16
            addr=old_data_addr)
        old_x_4core = old_x_1tile_tcm.clone(
            name=TN.Rope.old_x_4core,
            # addr=old_data_l2 + loops_j*L2.L2_SIZE,
            addr=old_data_l2,
            loc=tmp_space_l[1].loc,
            strides=old_x_tcm_4core_stirdes,
            # dtype=SHType.bf16,
        )  # 1,batch,K',L16,K16 -> 1,batch/4,K',L16,K16

        if static:
            dlt_ids_1tile_addr = 0x12000000
        else:
            dlt_ids_1tile_addr = past_valid_tnsr.var
        offset = self.ctx.loops_i * tile * K_ * 2
        # offset = 0
        shape = (
            self.ctx.loops * tile,
            K_,
        )  # TILING M
        # shape = (M, self.ctx.loops*tile,)    # TILING K_
        # shape = (M, K_)
        tiling_k_strides = None
        # tiling_k_strides = [
        #     [tile*2//L2.DLT_UNITS, M_core, 1, 1],
        #     [1, K_*2//L2.DLT_UNITS, 0, 0],
        # ]
        dlt_ids_1tile_tcm = SHTensor(
            SHType.uint16,
            dlt_ids_1tile_addr + offset,
            BufferType.TCM,
            shape,
            None,
            'dlt_ids_1tile_tcm',
            tcm_region=past_valid_tnsr.tcm_region,
            #  addr_generator=self.ctx.rgen3,
        )
        dlt_ids_4core = dlt_ids_1tile_tcm.clone(
            name='dlt_ids_4core',
            addr=tmp_space_l[0].addr,
            loc=BufferType.L2,  # broadcast 4 core
        )

        dlt_ids = dlt_ids_4core.clone(
            name='dlt_ids',
            shape=[core_num, M_core * K_],
            addr=tmp_space_l[2].addr,
            strides=None,
        )
        lut_align = L2.DLT_UNITS // dlt_ids_4core.ele_bytes
        MK_pad = (M_core * K_ + (lut_align - 1)) // lut_align * lut_align
        dlt_ids_pad = dlt_ids.clone(
            name='dlt_ids_pad',
            shape=[core_num, MK_pad],
            addr=tmp_space_l[0].addr,
            strides=None,
        )
        dlt_ids_1core = dlt_ids_pad.clone(
            name='dlt_ids_1core',
            shape=[1, MK_pad],
            strides=tiling_k_strides,
        )
        dlt_ids_lut = dlt_ids_1core.clone(
            name='dlt_ids_lut',
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        # concat_addr = old_data_l2 + valid_len % 16 * 16 * self.ele_bytes
        # offset = self.ctx.loops_i*(self.ctx.tile//core_num)*16*16*K_*dlt_concat_in.ele_bytes
        offset = 0
        dlt_concat_out = dlt_concat_in.clone(
            name=TN.Rope.dlt_concat_out,
            addr=old_data_l2 - offset,
            # addr=old_data_l2,
            # shape=[M_core * K_, K16],
            shape=[M_core, K_, K16],
            # strides=[[dlt_concat_in.ele_bytes, K_, M_core, 1],
            #          [1, dlt_concat_in.ele_bytes, K_*L16*dlt_concat_in.ele_bytes,0]],
            strides=[[dlt_concat_in.ele_bytes, K_ * M_core, 1, 1], [1, dlt_concat_in.ele_bytes, 0, 0]],
        )

        x_4core = dlt_concat_out.clone(
            name=TN.Rope.x_4core,
            shape=[1, M, K_, L16, K16],
            strides=old_x_tcm_4core_stirdes,
            addr=old_x_4core.addr,
            # dtype=SHType.bf16,
        )
        x_tcm_concat = out_data_tnsr.clone(
            name=TN.Rope.x_tcm_concat,
            shape=x_4core.shape,
            addr=old_x_1tile_tcm.addr,
        )
        store_tensors = {
            new_ids_1tile_tcm.name: new_ids_1tile_tcm,
            new_ids_1core.name: new_ids_1core,
            old_ids_1tile_tcm.name: old_ids_1tile_tcm,
            old_ids_1core.name: old_ids_1core,
            old_x_1tile_tcm.name: old_x_1tile_tcm,
            old_x_4core.name: old_x_4core,
            dlt_ids_1tile_tcm.name: dlt_ids_1tile_tcm,
            dlt_ids.name: dlt_ids,
            dlt_ids_pad.name: dlt_ids_pad,
            dlt_ids_4core.name: dlt_ids_4core,
            dlt_ids_1core.name: dlt_ids_1core,
            dlt_ids_lut.name: dlt_ids_lut,
            dlt_concat_in.name: dlt_concat_in,
            dlt_concat_out.name: dlt_concat_out,
            x_4core.name: x_4core,
            x_tcm_concat.name: x_tcm_concat,
        }
        return store_tensors, vars

    def vconcat_pref_load_1(self, tensor_list, tmp_space_l, core_num=4):
        new_data_tnsr, out_data_tnsr = tensor_list
        K_ = new_data_tnsr.shape[1]
        M = new_data_tnsr.shape[2]
        tile = self.ctx.tile

        ele_bytes = new_data_tnsr.ele_bytes

        core_num = core_num
        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        x_1tile_tcm = new_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(
                new_data_tnsr.shape,
                new_data_tnsr.tile_map.axis,
                new_data_tnsr.tile_map.tile_num,
            ),
        )
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )

        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
        }
        vars = []
        return load_tensors, vars

    def vconcat_dcod_load_1(self, tensor_list, tmp_space_l):
        new_data_tnsr = tensor_list[0]
        # M = new_data_tnsr.shape[2]    # optimize modify
        M = 16
        K16 = new_data_tnsr.shape[-1]
        K_ = new_data_tnsr.shape[1]
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num

        tcm_4core_strides_x = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split([K_, M, K16], L2.CORE_STRIDE, core_num)
        rdma_trans = RemapCell(self.ele_bytes, L2.DLT_UNITS).slicer([K_core, M, 16], [K_core, 1, 16], 1)
        x_1tile_tcm = new_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(
                new_data_tnsr.shape,
                new_data_tnsr.tile_map.axis,
                new_data_tnsr.tile_map.tile_num,
            ),  # 64,K',M,K16 -> 1,K',M,16 -> 1,K'/4,M,16
            strides=None,
        )
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        dlt_concat_in = x_4core.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[1, 1, K_core, 1, 16],  # 1,K'/4,M,K16 -> 1,K'/4,1,K16
            strides=rdma_trans,
        )
        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            dlt_concat_in.name: dlt_concat_in,
        }
        vars = []
        return load_tensors, vars

    def vconcat_dcod_load_3(self, tensor_list, tmp_space_l):
        # decode
        #   x 1,K_,M,16 -> 1,K_/core_num,M,16 -> x1&x2 1,K_/core_num,M,8
        #   cos&sin 1,4,max,8 -> 128 X4 rdma -> 1,1,M,8
        in_data_tnsr, token_offset = tensor_list
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]

        K16 = in_data_tnsr.shape[-1]

        ele_bytes = in_data_tnsr.ele_bytes
        x_addr_offset = token_offset * K16 * self.ele_bytes
        if K_ < 4:
            core_num = K_
        else:
            core_num = L2.CORE_NUM
        K_core = K_ // core_num

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num), 1,
                                       core_num),  # 64,K',M,K16 -> 1,K'/core,M,K16
            addr=in_data_tnsr.addr + x_addr_offset,
        )
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )  # 1,K'.core,M,K16 -> 4core 1,K'/CORE_NUM,M,K16
        x_1core = x_4core.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[
                2,
                *self.reshape.split_0(self.reshape.slice_0(x_4core.shape, 2, 1), -1, 2),
            ],
            strides=[
                [2, 1, K_core, 1],
                [1, 2, M * 2, 0],
            ],  # 1,K'/CORE_NUM,M,K16 -> 1,K'/CORE_NUM,1,K16
        )
        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            x_1core.name: x_1core,
        }
        vars = []
        return load_tensors, vars

    def vconcat_dcod_load_4(self, tensor_list, tmp_space_l, core_num=L2.CORE_NUM):
        #   x 1,K_,M,16 -> 1,K_,M/4,16
        in_data_tnsr, valid_tnsr = tensor_list
        K_ = in_data_tnsr.shape[1]
        M = in_data_tnsr.shape[2]
        M4 = 4

        K16 = in_data_tnsr.shape[-1]
        ele_bytes = in_data_tnsr.ele_bytes
        x_addr_offset = 0

        M_core = M // core_num

        tcm_4core_strides_x = [
            [M_core * 16 * ele_bytes // L2.DMA_UNITS, core_num, K_, 1],
            [1, L2.CORE_STRIDE // L2.DMA_UNITS, M_core * 16 * ele_bytes // L2.DMA_UNITS, 0],
        ]
        rdma_trans = [[ele_bytes, K_, M_core, 1], [1, M_core * ele_bytes, ele_bytes, 0]]

        x_1tile_tcm = in_data_tnsr.clone(
            name=TN.Rope.x_1tile_tcm,
            shape=self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num),
            addr=in_data_tnsr.addr + x_addr_offset,
        )  # 64,K',M,K16 -> 4core 1,K',M,K16 -> 1,K',M//core_num,K16
        x_4core = x_1tile_tcm.clone(
            name=TN.Rope.x_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )

        dlt_concat_in = x_4core.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[1, K_, M_core, 16],
            strides=rdma_trans,  # K',M_CORE, K16 -> M_CORE, K', K16
        )
        load_tensors = {
            x_1tile_tcm.name: x_1tile_tcm,
            x_4core.name: x_4core,
            dlt_concat_in.name: dlt_concat_in,
        }
        vars = []
        return load_tensors, vars

    def vconcat_dcod_store(self, tensor_list, tmp_space_l, mode='begin'):
        return self.rope_store_2(tensor_list, tmp_space_l, mode)

    def embedding_load(self, tensor_list, tmp_space_l, mode='4core'):
        index_tnsr, in_data_tnsr = tensor_list
        M = index_tnsr.shape[1]
        axis = 1  # TODO: self.attrs['axis']
        if mode == "4core":
            tcm_4core_strides = [
                [(M * in_data_tnsr.shape[-1] * self.ele_bytes // L2.CORE_NUM) // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
            ]
        else:
            tcm_4core_strides = None
        ids_1tile_tcm = index_tnsr.clone(
            name='ids_1tile_tcm',
            shape=self.reshape.split_0(index_tnsr.shape, index_tnsr.tile_map.axis, index_tnsr.tile_map.tile_num),
        )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )
        data_1tile_tcm = in_data_tnsr.clone(
            name=TN.Embed.data_1tile_tcm,
            shape=self.reshape.slice_0(self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num), axis, M),
        )
        data_4core = data_1tile_tcm.clone(
            name=TN.Embed.data_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides,
            addr_generator=None,
        )
        load_tensors = {
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
            data_1tile_tcm.name: data_1tile_tcm,
            data_4core.name: data_4core,
        }
        vars = []
        return load_tensors, vars

    def embedding_dlt(self, tensor_list, tmp_space_l, mode='4core'):
        data_4core, out_data_tnsr = tensor_list
        M = data_4core.shape[1]
        if mode == "4core":
            M_ = M // L2.CORE_NUM
        else:
            M_ = M
        K_pad = data_4core.shape[-1]
        K_ = out_data_tnsr.shape[1]
        K16 = out_data_tnsr.shape[-1]

        depad_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).depad(
            [M_, K_pad // K16, K16],
            [M_, K_, K16],
        )
        dlt_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).trans_0213([1, M_, K_, K16], 'dst')
        data_1core = data_4core.clone(
            name=TN.Embed.data_1core,
            shape=[1, M_, K_, K16],
            strides=depad_strides,
        )
        dlt_1core = data_1core.clone(
            name=TN.Embed.dlt_1core,
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=dlt_strides,
        )
        dlt_tensors = {
            data_1core.name: data_1core,
            dlt_1core.name: dlt_1core,
        }
        vars = []
        return dlt_tensors, vars

    def embedding_store(self, tensor_list, tmp_space_l, mode='4core'):
        dlt_1core, out_data_tnsr = tensor_list
        axis = 1  # TODO
        M = out_data_tnsr.shape[2]
        if mode == '4core':
            tcm_4core_strides = [
                [(M * out_data_tnsr.shape[1] * out_data_tnsr.shape[-1] * self.ele_bytes // L2.CORE_NUM) // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
            ]
        else:
            tcm_4core_strides = None
        if out_data_tnsr.strides is None:
            if mode == '4core':
                out_trans_strides = RemapCell(self.ele_bytes,
                                              L2.DMA_UNITS).trans_0213([1, L2.CORE_NUM, L2.CORE_NUM, (M // L2.CORE_NUM) * out_data_tnsr.shape[3]],
                                                                       'dst')
            else:
                out_trans_strides = None
        else:
            out_trans_strides = out_data_tnsr.strides

        out_1tile_tcm = out_data_tnsr.clone(
            name=TN.Embed.out_1tile_tcm,
            addr=dlt_1core.addr,
            loc=dlt_1core.loc,
            shape=self.reshape.split_0(out_data_tnsr.shape, out_data_tnsr.tile_map.axis, out_data_tnsr.tile_map.tile_num),
            strides=tcm_4core_strides,
            addr_generator=None,
        )
        trans_1tile_tcm = out_data_tnsr.clone(
            name=TN.Embed.trans_1tile_tcm,
            shape=out_1tile_tcm.shape,
            strides=out_trans_strides,
        )

        store_tensors = {
            out_1tile_tcm.name: out_1tile_tcm,
            trans_1tile_tcm.name: trans_1tile_tcm,
        }
        vars = []
        return store_tensors, vars

    def gather_load(self, tensor_list, tmp_space_l, mode='4core'):
        index_tnsr, in_data_tnsr = tensor_list
        M = index_tnsr.shape[1]
        axis = 1  # TODO: self.attrs['axis']
        if mode == "4core":
            tcm_4core_strides = [
                [(M * in_data_tnsr.shape[-1] * self.ele_bytes // L2.CORE_NUM) // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
            ]
        else:
            tcm_4core_strides = None

        ids_1tile_tcm = index_tnsr.clone(
            name='ids_1tile_tcm',
            shape=self.reshape.split_0(index_tnsr.shape, index_tnsr.tile_map.axis, index_tnsr.tile_map.tile_num),
        )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Gather.ids_1core,
            addr=0,
            loc=BufferType.L2,
            addr_generator=None,
        )

        data_1tile_tcm = in_data_tnsr.clone(
            name=TN.Gather.data_1tile_tcm,
            shape=self.reshape.slice_0(self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num), axis, M),
        )

        data_1core = data_1tile_tcm.clone(
            name=TN.Gather.data_1core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides,
            addr_generator=None,
        )

        data_1tile_tcm.strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).gather(
            self.reshape.split_0(in_data_tnsr.shape, in_data_tnsr.tile_map.axis, in_data_tnsr.tile_map.tile_num), data_1tile_tcm.shape)
        load_tensors = {
            ids_1tile_tcm.name: ids_1tile_tcm,
            ids_1core.name: ids_1core,
            data_1tile_tcm.name: data_1tile_tcm,
            data_1core.name: data_1core,
        }
        vars = []
        return load_tensors, vars

    def gather_dlt(self, tensor_list, tmp_space_l, mode='4core'):
        data_4core, out_data_tnsr = tensor_list
        M = data_4core.shape[1]
        if mode == "4core":
            M_ = M // L2.CORE_NUM
        else:
            M_ = M
        K_pad = data_4core.shape[-1]
        K_ = out_data_tnsr.shape[1]
        K16 = out_data_tnsr.shape[-1]

        depad_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).depad(
            [M_, K_pad // K16, K16],
            [M_, K_, K16],
        )
        dlt_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).trans_0213([1, M_, K_, K16], 'dst')
        data_1core = data_4core.clone(
            name=TN.Embed.data_1core,
            shape=[1, M_, K_, K16],
            strides=depad_strides,
        )
        dlt_1core = data_1core.clone(
            name=TN.Embed.dlt_1core,
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=dlt_strides,
        )
        dlt_tensors = {
            data_1core.name: data_1core,
            dlt_1core.name: dlt_1core,
        }
        vars = []
        return dlt_tensors, vars

    def gather_store(self, tensor_list, tmp_space_l, mode='4core'):
        # data_1core, data_1core_ping,data_1core_pang, out_data_tnsr = tensor_list
        data_1core, out_data_tnsr = tensor_list
        axis = 2  # TODO
        M = out_data_tnsr.shape[2]
        if mode == '4core':
            tcm_4core_strides = [
                [(M * out_data_tnsr.shape[1] * out_data_tnsr.shape[-1] * self.ele_bytes // L2.CORE_NUM) // L2.DMA_UNITS, L2.CORE_NUM, 1, 1],
                [1, L2.CORE_STRIDE // L2.DMA_UNITS, 0, 0],
            ]
        else:
            tcm_4core_strides = None
        if out_data_tnsr.strides is None:
            if mode == '4core':
                out_trans_strides = RemapCell(self.ele_bytes,
                                              L2.DMA_UNITS).trans_0213([1, L2.CORE_NUM, L2.CORE_NUM, (M // L2.CORE_NUM) * out_data_tnsr.shape[3]],
                                                                       'dst')
            else:
                out_trans_strides = None
        else:
            out_trans_strides = out_data_tnsr.strides

        out_1core = out_data_tnsr.clone(
            name=TN.Gather.out_1core,
            addr=data_1core.addr,
            loc=data_1core.loc,
            shape=self.reshape.split_0(out_data_tnsr.shape, out_data_tnsr.tile_map.axis, out_data_tnsr.tile_map.tile_num),
            strides=tcm_4core_strides,
            addr_generator=None,
        )

        out_1tile_tcm = out_data_tnsr.clone(
            name=TN.Gather.out_1tile_tcm,
            shape=out_1core.shape,
            strides=out_trans_strides,
        )

        store_tensors = {
            out_1core.name: out_1core,
            out_1tile_tcm.name: out_1tile_tcm,
        }
        vars = []
        return store_tensors, vars

    def concat_load(self, tensor_list, tmp_space_l, core_num):
        load_tensors = {}
        l2_addr = tmp_space_l[0].addr
        for i in range(len(tensor_list)):
            new_data_tnsr = tensor_list[i]
            N = new_data_tnsr.shape[1]

            tcm_4core_strides_x = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split(new_data_tnsr.shape, L2.CORE_STRIDE, core_num)
            x_1tile_tcm = new_data_tnsr.clone(
                name=TN.Common.data_1tile_tcm + str(i),
            )
            load_tensors[x_1tile_tcm.name] = x_1tile_tcm
            x_4core = x_1tile_tcm.clone(
                name=TN.Common.data_4core + str(i),
                addr=l2_addr,
                loc=tmp_space_l[0].loc,
                strides=tcm_4core_strides_x,
            )
            load_tensors[x_4core.name] = x_4core
            dlt_concat_in = x_4core.clone(
                name=TN.Common.data_1core + str(i),
                strides=None,
            )
            load_tensors[dlt_concat_in.name] = dlt_concat_in
            l2_addr += ((x_4core.size + 15) // 16 *16)
        vars = []
        return load_tensors, vars

    def concat_dlt(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        dlt_tensors = {}
        axis = 1
        dlt_addr = tmp_space_l[0].addr
        for i in range(len(tensor_list[0].keys())):
            dlt_concat_in = tensor_list[0][TN.Common.data_1core + str(i)]
            dlt_tensors[dlt_concat_in.name] = dlt_concat_in

            concat_remap = RemapCell(self.ele_bytes, L2.DLT_UNITS).concat([
                np.prod(dlt_concat_in.shape[:axis]),
                np.prod(dlt_concat_in.shape[axis:]),
            ], [
                np.prod(dlt_concat_in.shape[:axis]),
                np.prod(out_tnsr.shape[axis:]),
            ])
            offset = np.prod(dlt_concat_in.shape[axis:]) * self.ele_bytes
            dlt_concat_out = dlt_concat_in.clone(
                name=TN.Common.dlt_1core + str(i),
                addr=dlt_addr,
                loc=tmp_space_l[0].loc,
                strides=concat_remap,
                addr_generator=None,
            )
            dlt_addr += offset
            dlt_tensors[dlt_concat_out.name] = dlt_concat_out

        vars = []
        return dlt_tensors, vars

    def concat_dlt_2(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        dlt_tensors = {}
        ax = self.ctx.attrs['axis']
        dlt_addr = tmp_space_l[0].addr
        for i in range(len(tensor_list[0].keys())):
            if 'concat_valid_len' in self.ctx.attrs:
                ori_c = self.ctx.attrs['concat_valid_len'][i]
                pad_shape = [self.ctx.in_list[i].shape[0], self.ctx.tensor_in_list[i].shape[ax], np.prod(self.ctx.tensor_in_list[i].shape[ax + 1:])]
                depad_shape = [self.ctx.in_list[i].shape[0], ori_c, np.prod(self.ctx.tensor_in_list[i].shape[ax + 1:])]
                depad_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).depad(pad_shape, depad_shape)
            else:
                ori_c = self.ctx.tensor_in_list[i].shape[ax]
                depad_shape = [self.ctx.in_list[i].shape[0], ori_c, np.prod(self.ctx.tensor_in_list[i].shape[ax + 1:])]
                pad_shape = depad_shape
                depad_strides = None
            dlt_concat_in = tensor_list[0][TN.Common.data_1core + str(i)].clone(
                name=TN.Common.data_1core + str(i),
                shape=depad_shape,
                strides=depad_strides,
            )
            dlt_tensors[dlt_concat_in.name] = dlt_concat_in

            concat_remap = RemapCell(self.ele_bytes, L2.DLT_UNITS).concat([
                np.prod(dlt_concat_in.shape[:1]),
                np.prod(dlt_concat_in.shape[1:]),
            ], 
            [
                np.prod(dlt_concat_in.shape[:1]),
                self.ctx.tensor_out_list[0].shape[ax]*np.prod(dlt_concat_in.shape[2:]),
            ]
            )
            offset = np.prod(dlt_concat_in.shape[1:]) * self.ele_bytes
            dlt_concat_out = dlt_concat_in.clone(
                name=TN.Common.dlt_1core + str(i),
                addr=dlt_addr,
                loc=tmp_space_l[0].loc,
                strides=concat_remap,
                addr_generator=None,
            )
            dlt_addr += offset
            dlt_tensors[dlt_concat_out.name] = dlt_concat_out

        vars = []
        return dlt_tensors, vars

    def concat_store(self, tensor_list, tmp_space_l):
        out_data_tnsr = tensor_list[0]
        N = out_data_tnsr.shape[1]
        # if N < 4:
        #     core_num = N
        # else:
        #     core_num = L2.CORE_NUM
        core_num = 1
        tcm_4core_strides_x = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split(out_data_tnsr.shape, L2.CORE_STRIDE, core_num)
        store_tensors = {}
        out_4core = out_data_tnsr.clone(
            name=TN.Common.out_4core,
            # shape=self.reshape.split_0(
            #     out_data_tnsr.shape,
            #     out_data_tnsr.tile_map.axis,
            #     out_data_tnsr.tile_map.tile_num,
            # ),
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            addr_generator=None,
        )
        store_tensors[out_4core.name] = out_4core
        out_1tile_tcm = out_data_tnsr.clone(
            name=TN.Common.out_1tile_tcm,
            shape=out_4core.shape,
        )
        store_tensors[out_1tile_tcm.name] = out_1tile_tcm
        vars = []
        return store_tensors, vars

    def resize_load(self, tensor_list, tmp_space_l):
        load_tensors = {}
        new_data_tnsr = tensor_list[0]
        N = new_data_tnsr.shape[1]
        if N < 4:
            core_num = N
        else:
            core_num = L2.CORE_NUM

        tcm_4core_strides_x = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split(new_data_tnsr.shape, L2.CORE_STRIDE, core_num)
        x_1tile_tcm = new_data_tnsr.clone(
            name=TN.Common.data_1tile_tcm,
            shape=self.reshape.split_0(
                new_data_tnsr.shape,
                new_data_tnsr.tile_map.axis,
                new_data_tnsr.tile_map.tile_num,
            ),
        )
        load_tensors[x_1tile_tcm.name] = x_1tile_tcm
        x_4core = x_1tile_tcm.clone(
            name=TN.Common.data_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        load_tensors[x_4core.name] = x_4core

        vars = []
        return load_tensors, vars

    def resize_dlt(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        dlt_tensors = {}
        data_4core = tensor_list[0][TN.Common.data_4core]
        dlt_in = data_4core.clone(
            name=TN.Common.data_1core,
            shape=[out_tnsr.shape[0] // out_tnsr.tile_map.tile_num, *out_tnsr.shape[2:]],
            strides=None,
        )
        dlt_tensors[dlt_in.name] = dlt_in
        src_strides, dst_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).resize_near_hc0wc16([1, *data_4core.shape[2:]], [1, *out_tnsr.shape[2:]])
        dlt_in.strides = src_strides
        if self.ele_bytes == 2:
            ele_strides = dst_strides
        else:
            ele_strides = None

        dlt_out = dlt_in.clone(
            name=TN.Common.dlt_1core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=ele_strides,
            addr_generator=None,
        )
        dlt_tensors[dlt_out.name] = dlt_out
        vars = []
        return dlt_tensors, vars

    def resize_store(self, tensor_list, tmp_space_l):
        out_data_tnsr = tensor_list[0]
        N = out_data_tnsr.shape[1]
        if N < 4:
            core_num = N
        else:
            core_num = L2.CORE_NUM
        tcm_4core_strides_x = RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split(out_data_tnsr.shape, L2.CORE_STRIDE, core_num)
        store_tensors = {}
        out_4core = out_data_tnsr.clone(
            name=TN.Common.out_4core,
            shape=self.reshape.split_0(
                out_data_tnsr.shape,
                out_data_tnsr.tile_map.axis,
                out_data_tnsr.tile_map.tile_num,
            ),
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
            addr_generator=None,
        )
        store_tensors[out_4core.name] = out_4core
        out_1tile_tcm = out_data_tnsr.clone(
            name=TN.Common.out_1tile_tcm,
            shape=out_4core.shape,
        )
        store_tensors[out_1tile_tcm.name] = out_1tile_tcm
        vars = []
        return store_tensors, vars

    def pad_load(self, tensor_list, tmp_space_l):
        load_tensors = {}
        new_data_tnsr = tensor_list[0]
        # core_num = L2.CORE_NUM
        core_num = 1

        tcm_4core_strides_x = None
        # RemapCell(self.ele_bytes, L2.DMA_UNITS).tcm_core_split(new_data_tnsr.shape, L2.CORE_STRIDE, core_num)
        x_1tile_tcm = new_data_tnsr.clone(name=TN.Common.data_1tile_tcm,)
        load_tensors[x_1tile_tcm.name] = x_1tile_tcm
        x_4core = x_1tile_tcm.clone(
            name=TN.Common.data_4core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=tcm_4core_strides_x,
        )
        load_tensors[x_4core.name] = x_4core

        vars = []
        return load_tensors, vars

    def pad_dlt(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        data_4core = tensor_list[0][TN.Common.data_4core]
        dlt_tensors = {}
        dlt_in = data_4core.clone(
            name=TN.Common.data_1core,
            strides=None,
        )
        dlt_tensors[dlt_in.name] = dlt_in

        dst_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).pad(dlt_in.shape, out_tnsr.shape)
        dlt_out = dlt_in.clone(
            name=TN.Common.dlt_1core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=dst_strides,
            addr_generator=None,
        )
        dlt_tensors[dlt_out.name] = dlt_out

        immgen_shape = [dlt_in.shape[0], out_tnsr.shape[1] - dlt_in.shape[1], dlt_in.shape[2]]
        immgen_in = data_4core.clone(
            name=TN.Rope.imm_gen_in,
            shape=immgen_shape,
            strides=None,
        )
        dlt_tensors[immgen_in.name] = immgen_in
        imm_dst_len, imm_dst_str, offset = RemapCell(self.ele_bytes, L2.DLT_UNITS).imm_gen(self.ctx.in_list[0].shape, self.ctx.out_list[0].shape)
        immgen_out = immgen_in.clone(
            name=TN.Rope.imm_gen_out,
            addr=dlt_out.addr + offset[0],
            loc=dlt_out.loc,
            strides=[imm_dst_len, imm_dst_str],
            addr_generator=None,
        )
        dlt_tensors[immgen_out.name] = immgen_out
        vars = []
        return dlt_tensors, vars

    def pad_dlt_2(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        data_4core = tensor_list[0][TN.Common.data_4core]
        dlt_tensors = {}
        dlt_in = data_4core.clone(
            name=TN.Common.data_1core,
            strides=None,
        )
        dlt_tensors[dlt_in.name] = dlt_in

        dst_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).pad(dlt_in.shape, out_tnsr.shape)
        dlt_out = dlt_in.clone(
            name=TN.Common.dlt_1core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=dst_strides,
            addr_generator=None,
        )
        dlt_tensors[dlt_out.name] = dlt_out

        immgen_shape = [dlt_in.shape[0], out_tnsr.shape[1] - dlt_in.shape[1], dlt_in.shape[2]]
        immgen_in = data_4core.clone(
            name=TN.Rope.imm_gen_in,
            shape=immgen_shape,
            strides=None,
        )
        dlt_tensors[immgen_in.name] = immgen_in
        imm_dst_len, imm_dst_str, offset = RemapCell(self.ele_bytes, L2.DLT_UNITS).imm_gen(dlt_in.shape, out_tnsr.shape)
        immgen_out = immgen_in.clone(
            name=TN.Rope.imm_gen_out,
            addr=dlt_out.addr + offset[0],
            loc=dlt_out.loc,
            strides=[imm_dst_len, imm_dst_str],
            addr_generator=None,
        )
        dlt_tensors[immgen_out.name] = immgen_out
        vars = []
        return dlt_tensors, vars

    def pad_dlt_3(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        data_4core = tensor_list[0][TN.Common.data_4core]
        dlt_tensors = {}
        dlt_in = data_4core.clone(
            name=TN.Common.data_1core,
            strides=None,
        )
        dlt_tensors[dlt_in.name] = dlt_in

        dlt_out = dlt_in.clone(
            name=TN.Common.dlt_1core,
            addr_generator=None,
        )
        dlt_tensors[dlt_out.name] = dlt_out

        immgen_shape = [dlt_in.shape[0], out_tnsr.shape[1] - dlt_in.shape[1], dlt_in.shape[2]]
        imm_dst_len, imm_dst_str, offset = RemapCell(self.ele_bytes,
                                                     L2.DLT_UNITS).imm_gen(dlt_in.shape,
                                                                           [dlt_in.shape[0], dlt_in.shape[1] + immgen_shape[1], dlt_in.shape[1]])
        immgen_in = data_4core.clone(
            name=TN.Rope.imm_gen_in,
            shape=immgen_shape,
            strides=None,
        )
        dlt_tensors[immgen_in.name] = immgen_in
        immgen_out = immgen_in.clone(
            name=TN.Rope.imm_gen_out,
            addr=dlt_out.addr + self.ctx.rest * dlt_in.shape[2] * dlt_in.ele_bytes,
            loc=dlt_out.loc,
            addr_generator=None,
            strides=[imm_dst_len, imm_dst_str],
        )
        dlt_tensors[immgen_out.name] = immgen_out
        vars = []
        return dlt_tensors, vars

    def pad_store(self, tensor_list, tmp_space_l):
        out_data_tnsr = tensor_list[0]
        dlt_out_tnsr = tensor_list[1]
        core_num = 1
        tcm_4core_strides_x = None
        # RemapCell(self.ele_bytes,L2.DMA_UNITS).tcm_core_split(out_data_tnsr.shape, L2.CORE_STRIDE, core_num)
        store_tensors = {}
        out_4core = out_data_tnsr.clone(
            name=TN.Common.out_4core,
            addr=dlt_out_tnsr.addr,
            loc=dlt_out_tnsr.loc,
            strides=tcm_4core_strides_x,
            addr_generator=None,
        )
        store_tensors[out_4core.name] = out_4core
        out_1tile_tcm = out_data_tnsr.clone(
            name=TN.Common.out_1tile_tcm,
            shape=out_4core.shape,
        )
        store_tensors[out_1tile_tcm.name] = out_1tile_tcm
        vars = []
        return store_tensors, vars

    def depad_load(self, tensor_list, tmp_space_l):
        return self.pad_load(tensor_list, tmp_space_l)

    def depad_dlt(self, tensor_list, tmp_space_l):
        out_tnsr = tensor_list[1]
        data_4core = tensor_list[0][TN.Common.data_4core]
        dlt_tensors = {}
        src_strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).depad(data_4core.shape, out_tnsr.shape)
        dlt_in = data_4core.clone(
            name=TN.Common.data_1core,
            shape=out_tnsr.shape,
            strides=src_strides,
        )
        dlt_tensors[dlt_in.name] = dlt_in
        dlt_out = dlt_in.clone(
            name=TN.Common.dlt_1core,
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
            addr_generator=None,
        )
        dlt_tensors[dlt_out.name] = dlt_out
        vars = []
        return dlt_tensors, vars

    def depad_store(self, tensor_list, tmp_space_l):
        return self.pad_store(tensor_list, tmp_space_l)


class TensorManager(object):

    def __init__(self, ctx) -> None:
        # yapf: disable
        self.ctx    = ctx
        self.block  = TensorBlock()
        self.ts_gen = TensorGenerator(self.ctx.in_list[0].ele_bytes, self.ctx)
        # yapf: enable


class RopeQPrefTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.cos_tnsr       = self.ctx.in_list[1]
        self.sin_tnsr       = self.ctx.in_list[2]
        self.valid_tnsr     = self.ctx.in_list[0].clone(name='tmp_tnsr')
        self.valid_tnsr.var = 0
        self.token_offset   = 0
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.store_mode     = 'q'
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num
        if self.ctx.prefill_mode in ['M5']:
            load_tensors, vars_ = self.ts_gen.rope_load_13(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        elif self.ctx.prefill_mode in ['M6']:
            load_tensors, vars_ = self.ts_gen.rope_load_12(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        elif self.ctx.prefill_mode in ['M7']:
            load_tensors, vars_ = self.ts_gen.rope_load_16(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        elif self.ctx.prefill_mode in ['M8']:
            load_tensors, vars_ = self.ts_gen.rope_load_17(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        else:
            assert False
        self.block.set_load(load_tensors, vars_)

        if self.ctx.prefill_mode in ['M5', 'M6', 'M7', 'M8']:
            x_1core = load_tensors[TN.Rope.x_1core]
            cos_1core = load_tensors[TN.Rope.cos_1core]
            sin_1core = load_tensors[TN.Rope.sin_1core]

            compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
                [x_1core, cos_1core, sin_1core],
                tmp_space_l,
            )
        else:
            x1_1core = load_tensors[TN.Rope.x1_1core]
            x2_1core = load_tensors[TN.Rope.x2_1core]
            cos_1core = load_tensors[TN.Rope.cos_1core]
            sin_1core = load_tensors[TN.Rope.sin_1core]

            compute_tensors, vars_ = self.ts_gen.rope_compute(
                [x1_1core, x2_1core, cos_1core, sin_1core],
                tmp_space_l,
            )
        self.block.set_compute(compute_tensors, vars_)

        if self.ctx.prefill_mode in ['M5', 'M6', 'M7', 'M8']:
            rope_compute = compute_tensors[TN.Rope.rope_compute]
            K_ = rope_compute.shape[-2]
            M_core = rope_compute.shape[-3]
            K2 = 2
            K8 = 8
            ele_bytes = rope_compute.ele_bytes

            trans_strides = [
                [
                    K8 * ele_bytes // L2.DLT_UNITS,
                    K2,
                    M_core,
                    K_,
                ],
                [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
            ]
            dlt_concat_in = rope_compute.clone(
                name=TN.Rope.dlt_concat_in,
                shape=[1, M_core, K_, 8],
                strides=trans_strides,
            )
            store_tensors, vars_ = self.ts_gen.rope_store_4([dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr], [tmp_space_l[1], tmp_space_l[2]],
                                                            self.store_mode, core_num)
        else:
            sub_tnsr = compute_tensors[TN.Rope.sub]
            store_tensors, vars_ = self.ts_gen.rope_store_1(
                [sub_tnsr, self.out_data_tnsr, self.in_data_tnsr],
                tmp_space_l,
                self.store_mode,
                core_num
            )
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeQDcodTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.batch          = True
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.cos_tnsr       = self.ctx.in_list[1]
        self.sin_tnsr       = self.ctx.in_list[2]
        if 'rope_batch' in self.ctx.attrs:
            if self.ctx.attrs['rope_batch'] == 0 or self.ctx.attrs['rope_batch'] >= 4:
                self.token_offset   = 0
            else:
                self.token_offset   = self.ctx.in_list[-3].var
        else:
            self.token_offset   = self.ctx.in_list[-3].var
        self.valid_tnsr     = self.ctx.in_list[-2]
        self.stage_tnsr     = self.ctx.in_list[-1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.store_mode     = 'q'
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        self.ctx.tile = self.in_data_tnsr.shape[2]
        self.ctx.loops = 1
        self.ctx.loops_i = 0
        self.ctx.rgen0 = None
        self.ctx.rgen1 = None
        self.ctx.rgen2 = None
        self.ctx.rgen3 = None
        special_dlt = False
        if self.ctx.decode_mode == 'M5':
            load_tensors, vars_ = self.ts_gen.rope_load_10(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
            )
        elif self.ctx.decode_mode == 'M6':
            load_tensors, vars_ = self.ts_gen.rope_load_12(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
            )
        elif self.ctx.decode_mode == 'M13':
            load_tensors, vars_ = self.ts_gen.rope_load_16(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                self.ctx.core_num,
            )
        else:
            assert False, f"{self.ctx.decode_mode} is wrong!"
        self.block.set_load(load_tensors, vars_)

        if self.ctx.decode_mode in ['M5', 'M6', 'M13']:
            x_1core = load_tensors[TN.Rope.x_1core]
            cos_1core = load_tensors[TN.Rope.cos_1core]
            sin_1core = load_tensors[TN.Rope.sin_1core]

            compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
                [x_1core, cos_1core, sin_1core],
                tmp_space_l,
            )
            self.block.set_compute(compute_tensors, vars_)
        else:
            x1_1core = load_tensors[TN.Rope.x1_1core]
            x2_1core = load_tensors[TN.Rope.x2_1core]
            cos_1core = load_tensors[TN.Rope.cos_1core]
            sin_1core = load_tensors[TN.Rope.sin_1core]

            compute_tensors, vars_ = self.ts_gen.rope_compute(
                [x1_1core, x2_1core, cos_1core, sin_1core],
                tmp_space_l,
            )
            self.block.set_compute(compute_tensors, vars_)
            sub_tnsr = compute_tensors[TN.Rope.sub]

        if self.ctx.decode_mode == 'M4':
            sub_tnsr = compute_tensors[TN.Rope.sub]
            K_ = sub_tnsr.shape[1]
            M_core = sub_tnsr.shape[-2]
            K2 = 2
            dlt_strides = [
                [K2, M_core * K_, 1, 1],
                [M_core * K_, 1, 0, 0],
            ]
            dlt_trans_in = sub_tnsr.clone(
                name=TN.Rope.dlt_trans_in,
                strides=dlt_strides,
            )
            store_tensors, vars_ = self.ts_gen.rope_store_4(
                [dlt_trans_in, self.out_data_tnsr, self.in_data_tnsr],
                [tmp_space_l[6], tmp_space_l[7]],
            )
        elif self.ctx.decode_mode in ['M5', 'M6', 'M13']:
            rope_compute = compute_tensors[TN.Rope.rope_compute]
            K_ = rope_compute.shape[-2]
            M_core = rope_compute.shape[-3]
            K8 = rope_compute.shape[-1]
            K2 = 2
            ele_bytes = rope_compute.ele_bytes
            trans_strides = [
                [
                    K8 * ele_bytes // L2.DLT_UNITS,
                    K2,
                    M_core,
                    K_,
                ],
                [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
            ]
            dlt_concat_in = rope_compute.clone(
                name=TN.Rope.dlt_concat_in,
                shape=[1, M_core, K_, 8],
                strides=trans_strides,
            )
            core_num = self.ctx.core_num
            store_tensors, vars_ = self.ts_gen.rope_store_4(
                [dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr],
                [tmp_space_l[1], tmp_space_l[2]],
                core_num=core_num,
            )
        else:
            # store_tensors, vars_ = self.ts_gen.rope_store_1(
            #     [sub_tnsr, self.out_data_tnsr, self.in_data_tnsr],
            #     tmp_space_l,
            #     self.store_mode,
            #     special_dlt
            # )
            store_tensors, vars_ = self.ts_gen.rope_store_3([sub_tnsr, self.out_data_tnsr, self.in_data_tnsr], [tmp_space_l[6], tmp_space_l[7]],
                                                            self.store_mode, special_dlt)
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeKTokenPrefTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.cos_tnsr       = self.ctx.in_list[1]
        self.sin_tnsr       = self.ctx.in_list[2]
        if self.ctx.prefill_mode in ['M9', 'M10']:
            self.valid_tnsr = self.ctx.in_list[-2]
        else:
            self.valid_tnsr     = self.ctx.in_list[0].clone(name='tmp_tnsr')
            self.valid_tnsr.var = 0
        self.past_addr_tnsr = self.ctx.in_list[-4]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.store_mode     = 'k'
        self.token_offset   = 0
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num
        if self.ctx.prefill_mode in ['M7']:
            load_tensors, vars_ = self.ts_gen.rope_load_13(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[6],
                    tmp_space_l[2],
                    tmp_space_l[4],
                    tmp_space_l[1],
                    tmp_space_l[3],
                ],
                core_num,
            )
        elif self.ctx.prefill_mode in ['M8']:
            load_tensors, vars_ = self.ts_gen.rope_load_12(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
                static=False,
            )
        elif self.ctx.prefill_mode in ['M9']:
            load_tensors, vars_ = self.ts_gen.rope_load_16(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        elif self.ctx.prefill_mode in ['M10']:
            load_tensors, vars_ = self.ts_gen.rope_load_17(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
                static=False,
            )
        self.block.set_load(load_tensors, vars_)

        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        K_ = rope_compute.shape[-2]
        M_core = rope_compute.shape[-3]
        M16 = 16
        M_core_ = M_core // M16
        K2 = 2
        K8 = 8
        ele_bytes = rope_compute.ele_bytes

        trans_strides = [
            [K2, M16, K_, M_core_],
            [
                M_core * K_ * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS,
                M16 * K_ * K8 * ele_bytes // L2.DLT_UNITS
            ],
        ]  # [K2,M_core,K_,8] -> [1,M_core',K_,M16,K16]
        dlt_trans_in = rope_compute.clone(
            name=TN.Rope.dlt_trans_in,
            shape=[2, M_core, K_, 8],
            strides=trans_strides,
        )
        self.ctx.tile = self.ctx.tile // M16
        store_tensors, vars_ = self.ts_gen.rope_store_11(
            [
                dlt_trans_in,
                self.out_data_tnsr,
                self.in_data_tnsr,
                self.past_addr_tnsr,
            ],
            [tmp_space_l[3], tmp_space_l[7]],
            core_num,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeKDcodTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.new_data_tnsr  = self.ctx.in_list[0]
        self.cos_tnsr       = self.ctx.in_list[1]
        self.sin_tnsr       = self.ctx.in_list[2]
        self.old_data_tnsr  = self.ctx.in_list[3]
        self.token_offset   = 0
        self.store_mode     = 'begin'
        self.valid_tnsr     = self.ctx.in_list[-2]
        self.stage_tnsr     = self.ctx.in_list[-1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.old_data_tnsr.ele_bytes
        # yapf: enable


    def make_batch(self):
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.rope_load_9(
            [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
            [tmp_space_l[0], tmp_space_l[1], tmp_space_l[2], tmp_space_l[3], tmp_space_l[4], tmp_space_l[5], tmp_space_l[6], tmp_space_l[7]], 1)

        self.block.set_load(load_tensors, vars_)

        x1_1core = load_tensors[TN.Rope.x1_1core]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute(
            [x1_1core, x2_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)
        sub_tnsr = compute_tensors[TN.Rope.sub]

        M_core = sub_tnsr.shape[2]
        K8 = sub_tnsr.shape[-1]
        K_ = sub_tnsr.shape[1]
        K2 = 2
        ele_bytes = sub_tnsr.ele_bytes
        loops_i = self.ctx.loops_key0

        new_x_concat_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                K_,
                1,
            ],
            [
                1,
                M_core * K_ * K8 * ele_bytes // L2.DLT_UNITS,
                M_core * K8 * ele_bytes // L2.DLT_UNITS,
                0,
            ],
        ]
        dlt_concat_in = sub_tnsr.clone(
            name=TN.Rope.dlt_concat_in,
            addr=sub_tnsr.addr + loops_i * K8 * ele_bytes,
            shape=[K2, *sub_tnsr.shape[:2], 1, *sub_tnsr.shape[3:]],
            strides=new_x_concat_strides,
        )
        K_shape = [self.new_data_tnsr.shape[0], 1, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        store_tensors, vars_ = self.ts_gen.rope_store_5(
            [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.ctx],
            [tmp_space_l[6]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block

    def make_static(self):
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        self.valid_tnsr.addr = self.ctx.var_dict[self.valid_tnsr.var.label]
        load_tensors, vars_ = self.ts_gen.rope_load_9(
            [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
            [tmp_space_l[6], tmp_space_l[1], tmp_space_l[0], tmp_space_l[3], tmp_space_l[7], tmp_space_l[5], tmp_space_l[2], tmp_space_l[4]],
            L2.CORE_NUM, True)

        self.block.set_load(load_tensors, vars_)

        x1_1core = load_tensors[TN.Rope.x1_1core]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute(
            [x1_1core, x2_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)
        sub_tnsr = compute_tensors[TN.Rope.sub]
        M_core = sub_tnsr.shape[2]
        K8 = sub_tnsr.shape[-1]
        K_ = sub_tnsr.shape[1]
        K2 = 2
        ele_bytes = sub_tnsr.ele_bytes
        loops_i = self.ctx.loops_key0

        new_x_concat_strides = [
            [
                K2,
                K_,
                1,
                1,
            ],
            [
                M_core * K_,
                M_core,
                0,
                0,
            ],
        ]
        dlt_concat_in = sub_tnsr.clone(
            name=TN.Rope.dlt_concat_in,
            addr=sub_tnsr.addr + loops_i * K8 * ele_bytes,
            shape=[K2, *sub_tnsr.shape[:2], 1, *sub_tnsr.shape[3:]],
            strides=new_x_concat_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_6([dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.ctx], [tmp_space_l[6]],
                                                        L2.CORE_NUM)
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeKBatchDcodTensors(TensorManager):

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
        self.ele_bytes          = self.old_data_tnsr.ele_bytes
        self.token_offset       = 0
        self.store_mode         = 'last'
        # yapf: enable

    def make_(self):
        static = False
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.rope_load_9(
            [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
            [tmp_space_l[6], tmp_space_l[1], tmp_space_l[0], tmp_space_l[3], tmp_space_l[7], tmp_space_l[5], tmp_space_l[2], tmp_space_l[4]],
            L2.CORE_NUM,
            static,
        )

        self.block.set_load(load_tensors, vars_)

        x1_1core = load_tensors[TN.Rope.x1_1core]
        x2_1core = load_tensors[TN.Rope.x2_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute(
            [x1_1core, x2_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)
        sub_tnsr = compute_tensors[TN.Rope.sub]
        M = self.new_data_tnsr.shape[2]
        M_core = sub_tnsr.shape[2]
        K8 = sub_tnsr.shape[-1]
        K_ = sub_tnsr.shape[1]
        K2 = 2
        ele_bytes = sub_tnsr.ele_bytes

        K_shape = [self.new_data_tnsr.shape[0], M, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        new_x_concat_strides = [
            [
                K2,
                K_,
                M_core,
                1,
            ],
            [
                M_core * K_,
                M_core,
                1,
                0,
            ],
        ]

        dlt_concat_in = sub_tnsr.clone(
            name=TN.Rope.dlt_concat_in,
            addr=sub_tnsr.addr,
            shape=[K2, *sub_tnsr.shape],
            strides=new_x_concat_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_7(
            [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
            [tmp_space_l[6], tmp_space_l[7]],
            L2.CORE_NUM,
            static,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block

    def make(self):
        static = False
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.rope_load_10(
            [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
            [
                tmp_space_l[0],
                tmp_space_l[1],
                tmp_space_l[2],
                tmp_space_l[3],
            ],
        )

        self.block.set_load(load_tensors, vars_)

        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)

        rope_compute = compute_tensors[TN.Rope.rope_compute]
        M = self.new_data_tnsr.shape[2]
        M_core = rope_compute.shape[3]
        K8 = rope_compute.shape[-1]
        K_ = rope_compute.shape[2]
        K2 = 2
        ele_bytes = rope_compute.ele_bytes

        K_shape = [self.new_data_tnsr.shape[0], M, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        new_x_concat_strides = [
            [K2, K_ * M_core, 1, 1],
            [K_ * M_core, 1, 0, 0],
        ]

        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            # shape=[K2, *sub_tnsr.shape],
            strides=new_x_concat_strides,
            addr=rope_compute.addr,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_7(
            [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
            [tmp_space_l[7], tmp_space_l[4]],
            L2.CORE_NUM,
            static,
        )

        self.block.set_store(store_tensors, vars_)
        return self.block

    def make2(self):
        static = False
        tmp_space_l = self.ctx.tmp_space_l
        K_ = self.new_data_tnsr.shape[1]
        # cos sin MAX,K',K8
        if self.ctx.decode_mode in ['M5', 'M11']:
            load_tensors, vars_ = self.ts_gen.rope_load_11(
                [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[2],
                    tmp_space_l[3],
                    tmp_space_l[4],
                    tmp_space_l[5],
                ],
            )
        elif self.ctx.decode_mode in ['M6', 'M12']:
            load_tensors, vars_ = self.ts_gen.rope_load_12(
                [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
            )
        elif self.ctx.decode_mode in ['M13']:
            load_tensors, vars_ = self.ts_gen.rope_load_16([
                self.new_data_tnsr,
                self.cos_tnsr,
                self.sin_tnsr,
            ], [
                tmp_space_l[0],
                tmp_space_l[1],
                tmp_space_l[2],
                tmp_space_l[3],
                tmp_space_l[4],
                tmp_space_l[5],
            ], self.ctx.core_num)
        self.block.set_load(load_tensors, vars_)

        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]
        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)

        rope_compute = compute_tensors[TN.Rope.rope_compute]
        M = self.new_data_tnsr.shape[2]
        M_core = rope_compute.shape[-3]
        K8 = rope_compute.shape[-1]
        K_ = rope_compute.shape[-2]
        K2 = 2
        ele_bytes = rope_compute.ele_bytes

        K_shape = [self.new_data_tnsr.shape[0], M, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        new_x_concat_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                K_ * M_core,
                1,
            ],
            [
                1,
                M_core * K_ * K8 * ele_bytes // L2.DLT_UNITS,
                K8 * ele_bytes // L2.DLT_UNITS,
                0,
            ],
        ]

        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            # shape=[K2, *sub_tnsr.shape],
            strides=new_x_concat_strides,
            addr=rope_compute.addr,
        )
        if self.ctx.decode_mode in ['M5', 'M6', 'M13']:
            store_tensors, vars_ = self.ts_gen.rope_store_8(
                [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
                [tmp_space_l[7], tmp_space_l[4], tmp_space_l[6]],
                self.ctx.core_num,
                static,
            )
        elif self.ctx.decode_mode in ['M11', 'M12']:
            new_addr_tnsr = self.ctx.in_list[-5]
            store_tensors, vars_ = self.ts_gen.rope_store_12(
                [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, new_addr_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
                [tmp_space_l[7], tmp_space_l[4], tmp_space_l[6]],
                L2.CORE_NUM,
                static,
            )
        self.block.set_store(store_tensors, vars_)
        return self.block

    def make3(self):
        # sub kernel
        static = False
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.rope_load_10(
            [self.new_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.valid_tnsr, self.token_offset],
            [
                tmp_space_l[0],
                tmp_space_l[1],
                tmp_space_l[2],
                tmp_space_l[3],
            ],
        )

        self.block.set_load(load_tensors, vars_)

        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)

        rope_compute = compute_tensors[TN.Rope.rope_compute]
        M = self.new_data_tnsr.shape[2]
        M_core = rope_compute.shape[3]
        K8 = rope_compute.shape[-1]
        K_ = rope_compute.shape[2]
        K2 = 2
        ele_bytes = rope_compute.ele_bytes

        K_shape = [self.new_data_tnsr.shape[0], M, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        new_x_concat_strides = [
            [K2, K_ * M_core, 1, 1],
            [K_ * M_core, 1, 0, 0],
        ]

        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            # shape=[K2, *sub_tnsr.shape],
            strides=new_x_concat_strides,
            addr=rope_compute.addr,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_9(
            [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
            [tmp_space_l[2], tmp_space_l[4], tmp_space_l[3]],
            L2.CORE_NUM,
            static,
        )

        self.block.set_store(store_tensors, vars_)
        return self.block


class VTransTokenTensors(TensorManager):

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.block = TensorBlock()
        self.ts_gen = TensorGenerator(self.ctx.in_list[0].ele_bytes, self.ctx)
        self.in_data_tnsr = self.ctx.in_list[0]
        self.out_data_tnsr = self.ctx.out_list[0]
        self.past_addr_tnsr = self.ctx.in_list[-4]
        self.ele_bytes = self.in_data_tnsr.ele_bytes

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num
        load_tensors, vars_ = self.ts_gen.vconcat_pref_load_1([
            self.in_data_tnsr,
            self.out_data_tnsr,
        ], [
            tmp_space_l[0],
        ], core_num)

        self.block.set_load(load_tensors, vars_)

        x_4core = load_tensors[TN.Rope.x_4core]
        K_ = x_4core.shape[-3]
        M = x_4core.shape[-2]
        M_core = M // core_num
        M16 = 16
        M_core_ = M_core // M16
        K16 = 16
        ele_bytes = x_4core.ele_bytes
        trans_strides = [
            [K16 * ele_bytes // L2.DLT_UNITS, M16, K_, M_core_],
            [1, K16 * ele_bytes // L2.DLT_UNITS, M_core * K16 * ele_bytes // L2.DLT_UNITS, M16 * K16 * ele_bytes // L2.DLT_UNITS],
        ]  # [1,K_,M_core,K16] -> [1,M_core',K_,M16,K16]
        dlt_trans_in = x_4core.clone(
            name=TN.Rope.dlt_trans_in,
            shape=[K_, M_core, K16],
            strides=trans_strides,
        )
        self.ctx.tile = self.ctx.tile // M16
        store_tensors, vars_ = self.ts_gen.rope_store_11(
            [
                dlt_trans_in,
                self.out_data_tnsr,
                self.in_data_tnsr,
                self.past_addr_tnsr,
            ],
            [tmp_space_l[3], tmp_space_l[5]],
            core_num,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class VConcatTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.new_data_tnsr  = self.ctx.in_list[0]
        self.old_data_tnsr  = self.ctx.in_list[1]
        if 'rope_batch' in self.ctx.attrs:
            if self.ctx.attrs['rope_batch'] == 0:
                self.token_offset = 0
                self.store_mode = 'begin'
            else:
                self.token_offset = self.ctx.in_list[-3].var
                self.store_mode = 'last'
        else:
            self.store_mode = 'last'
            self.token_offset = self.ctx.in_list[-3].var
        self.valid_tnsr     = self.ctx.in_list[-2]
        self.stage_tnsr     = self.ctx.in_list[-1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.old_data_tnsr.ele_bytes
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        if 'rope_batch' in self.ctx.attrs:
            if self.ctx.attrs['rope_batch'] == 0:
                load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_1(
                    [self.new_data_tnsr],
                    tmp_space_l,
                )
            else:
                load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_3(
                    [self.new_data_tnsr, self.token_offset],
                    tmp_space_l,
                )
        else:
            load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_3(
                [self.new_data_tnsr, self.token_offset],
                tmp_space_l,
            )
        self.block.set_load(load_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.vconcat_dcod_store(
            [load_tensors[TN.Rope.dlt_concat_in], self.valid_tnsr, self.old_data_tnsr, self.out_data_tnsr], [tmp_space_l[1]], self.store_mode)
        self.block.set_store(store_tensors, vars_)
        return self.block


class VBatchConcatTensors(TensorManager):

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
        self.store_mode         = 'last'
        self.token_offset       = 0
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_4(
            [
                self.new_data_tnsr,
                self.valid_tnsr,
            ],
            [
                tmp_space_l[0],
            ],
            L2.CORE_NUM,
        )

        self.block.set_load(load_tensors, vars_)

        K_shape = [self.new_data_tnsr.shape[0], self.new_data_tnsr.shape[2], self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape

        store_tensors, vars_ = self.ts_gen.rope_store_7(
            [load_tensors[TN.Rope.dlt_concat_in], self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
            [tmp_space_l[1], tmp_space_l[2]],
            L2.CORE_NUM,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block

    def make2(self):
        tmp_space_l = self.ctx.tmp_space_l
        # cos sin MAX,K',K8
        load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_4(
            [
                self.new_data_tnsr,
                self.valid_tnsr,
            ],
            [
                tmp_space_l[0],
            ],
            L2.CORE_NUM,
        )
        self.block.set_load(load_tensors, vars_)

        K_shape = [self.new_data_tnsr.shape[0], self.new_data_tnsr.shape[2], self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        if self.ctx.decode_mode in ['M11']:
            new_addr_tnsr = self.ctx.in_list[-5]
            store_tensors, vars_ = self.ts_gen.rope_store_12(
                [
                    load_tensors[TN.Rope.dlt_concat_in], self.old_data_tnsr, self.out_data_tnsr, new_addr_tnsr, self.past_addr_tnsr,
                    self.past_valid_tnsr, self.ctx
                ],
                [tmp_space_l[7], tmp_space_l[4], tmp_space_l[6]],
                L2.CORE_NUM,
            )
        else:
            store_tensors, vars_ = self.ts_gen.rope_store_8(
                [load_tensors[TN.Rope.dlt_concat_in], self.old_data_tnsr, self.out_data_tnsr, self.past_addr_tnsr, self.past_valid_tnsr, self.ctx],
                [tmp_space_l[7], tmp_space_l[1], tmp_space_l[6]],
                L2.CORE_NUM,
            )
        self.block.set_store(store_tensors, vars_)
        return self.block

    def make3(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.vconcat_dcod_load_4(
            [
                self.new_data_tnsr,
                self.valid_tnsr,
            ],
            [
                tmp_space_l[0],
            ],
            1,
        )
        self.block.set_load(load_tensors, vars_)

        sub_tnsr = load_tensors[TN.Rope.dlt_concat_in]

        M_core = sub_tnsr.shape[2]
        K16 = 16
        K_ = sub_tnsr.shape[1]
        K2 = 2
        ele_bytes = sub_tnsr.ele_bytes
        loops_i = self.ctx.loops_key0
        new_x_concat_strides = [
            [
                K16 * ele_bytes // L2.DLT_UNITS,
                1,
                K_,
                1,
            ],
            [
                1,
                K16 * ele_bytes // L2.DLT_UNITS,
                M_core * K16 * ele_bytes // L2.DLT_UNITS,
                0,
            ],
        ]  # K',M_CORE,K16 -> K'1,K16
        dlt_concat_in = sub_tnsr.clone(
            name=TN.Rope.dlt_concat_in,
            addr=sub_tnsr.addr + loops_i * K16 * ele_bytes,
            shape=[K2, 1, K_, 1, 8],
            strides=new_x_concat_strides,
        )
        K_shape = [self.new_data_tnsr.shape[0], 1, self.new_data_tnsr.shape[1], 16, 16]
        self.old_data_tnsr.shape = K_shape
        self.out_data_tnsr.shape = K_shape
        store_tensors, vars_ = self.ts_gen.rope_store_5(
            [dlt_concat_in, self.old_data_tnsr, self.out_data_tnsr, self.ctx],
            [tmp_space_l[4]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class EmbeddingTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.index_tnsr     = self.ctx.in_list[1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.mode           = self.ctx.core_mode
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.embedding_load(
            [self.index_tnsr, self.in_data_tnsr],
            tmp_space_l,
            self.mode,
        )
        self.block.set_load(load_tensors, vars_)
        dlt_tensors, vars_ = self.ts_gen.embedding_dlt(
            [load_tensors[TN.Embed.data_4core], self.out_data_tnsr],
            tmp_space_l,
            self.mode,
        )
        self.block.set_dlt(dlt_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.embedding_store(
            [dlt_tensors[TN.Embed.dlt_1core], self.out_data_tnsr],
            tmp_space_l,
            self.mode,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class GatherTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.index_tnsr     = self.ctx.in_list[1]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.mode           = self.ctx.core_mode
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.gather_load(
            [self.index_tnsr, self.in_data_tnsr],
            tmp_space_l,
            self.mode,
        )
        self.block.set_load(load_tensors, vars_)
        # dlt_tensors, vars_ = self.ts_gen.gather_dlt(
        #     [load_tensors[TN.Gather.data_4core], self.out_data_tnsr],
        #     tmp_space_l,
        #     self.mode,
        # )
        # self.block.set_dlt(dlt_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.gather_store(
            [load_tensors[TN.Gather.data_1core], self.out_data_tnsr],
            tmp_space_l,
            self.mode,
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class ConcatTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.data_tnsr_l    = self.ctx.in_list
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        self.ctx.core_num = 1   # TODO
        load_tensors, vars_ = self.ts_gen.concat_load(
            self.data_tnsr_l,
            tmp_space_l,
            self.ctx.core_num,
        )
        self.block.set_load(load_tensors, vars_)
        data_1core_dic = {}
        for i in range(len(self.data_tnsr_l)):
            data_1core_dic[TN.Common.data_1core + str(i)] = load_tensors[TN.Common.data_1core + str(i)]
        dlt_tensors, vars_ = self.ts_gen.concat_dlt(
            [data_1core_dic, self.out_data_tnsr],
            [tmp_space_l[2]],
        )
        self.block.set_dlt(dlt_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.concat_store(
            [self.out_data_tnsr],
            [tmp_space_l[2]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class ConcatPadTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.data_tnsr_l    = self.ctx.in_list
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        self.ctx.core_num = 1
        load_tensors, vars_ = self.ts_gen.concat_load(
            self.data_tnsr_l,
            tmp_space_l,
            self.ctx.core_num,
        )
        self.block.set_load(load_tensors, vars_)
        data_1core_dic = {}
        for i in range(len(self.data_tnsr_l)):
            data_1core_dic[TN.Common.data_1core + str(i)] = load_tensors[TN.Common.data_1core + str(i)]
        dlt_tensors, vars_ = self.ts_gen.concat_dlt_2([data_1core_dic, self.out_data_tnsr], [tmp_space_l[1]])
        self.block.set_dlt(dlt_tensors, vars_)
        pad_dic = {}
        concat_axis = 0
        concat_pad_axis = 0
        axis = self.ctx.attrs['axis']
        for i in range(len(self.data_tnsr_l)):
            concat_axis += self.ctx.attrs['concat_valid_len'][i]
            concat_pad_axis += self.ctx.tensor_in_list[i].shape[axis]
        tnsr = load_tensors[TN.Common.data_1core + str(0)]
        pad_in_tnsr = tnsr.clone(name=TN.Rope.imm_gen_in,
                                shape=[tnsr.shape[0], concat_pad_axis, np.prod(self.ctx.tensor_in_list[i].shape[axis + 1:])],
                                strides=None,
                                addr=0)
        pad_dic[pad_in_tnsr.name]=pad_in_tnsr
        pad_out_tnsr = pad_in_tnsr.clone(
            name=TN.Rope.imm_gen_out,
            strides=None,
            addr=tmp_space_l[1].addr,
        )
        pad_dic[pad_out_tnsr.name]=pad_out_tnsr
        self.block.pad_tensors = {}
        self.block.set_block(pad_dic, vars_, self.block.pad_tensors)
        store_tensors, vars_ = self.ts_gen.concat_store(
            [self.out_data_tnsr],
            [tmp_space_l[1]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class ResizeTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.resize_load(
            [self.in_data_tnsr],
            tmp_space_l,
        )
        self.block.set_load(load_tensors, vars_)
        dlt_tensors, vars_ = self.ts_gen.resize_dlt(
            [load_tensors, self.out_data_tnsr],
            [tmp_space_l[1]],
        )
        self.block.set_dlt(dlt_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.resize_store(
            [self.out_data_tnsr],
            [tmp_space_l[1]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class PadTensors(TensorManager):

    def __init__(self, ctx) -> None:
        # yapf: disable
        super().__init__(ctx)
        self.in_data_tnsr   = self.ctx.in_list[0]
        self.out_data_tnsr  = self.ctx.out_list[0]
        self.ele_bytes      = self.out_data_tnsr.ele_bytes
        # yapf: enable

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.pad_load(
            [self.in_data_tnsr],
            tmp_space_l,
        )
        self.block.set_load(load_tensors, vars_)
        if 'tiling_mode' in self.ctx.attrs and 'tiling_y' in self.ctx.attrs['tiling_mode']:
            dlt_tensors, vars_ = self.ts_gen.pad_dlt_3(
                [load_tensors, self.out_data_tnsr],
                [tmp_space_l[0]],
            )
        else:
            dlt_tensors, vars_ = self.ts_gen.pad_dlt(
                [load_tensors, self.out_data_tnsr],
                [tmp_space_l[1]],
            )
        self.block.set_dlt(dlt_tensors, vars_)
        store_tensors, vars_ = self.ts_gen.pad_store(
            [self.out_data_tnsr, dlt_tensors[TN.Common.dlt_1core]],
            [tmp_space_l[1]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class DepadTensors(PadTensors):

    def __init__(self, ctx) -> None:
        super().__init__(ctx)

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        load_tensors, vars_ = self.ts_gen.depad_load(
            [self.in_data_tnsr],
            tmp_space_l,
        )
        self.block.set_load(load_tensors, vars_)
        dlt_tensors, vars_ = self.ts_gen.depad_dlt(
            [load_tensors, self.out_data_tnsr],
            [tmp_space_l[1]],
        )
        store_tensors, vars_ = self.ts_gen.depad_store(
            [self.out_data_tnsr],
            [tmp_space_l[1]],
        )
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeTensors(TensorManager):
    """
    输入张量：
        [0] input_tensor: (tile_num, K_pie, M, 16) - Query或Key数据
        [1] cos_cache: (tile_num, MAX, K_pad, 8) - 预计算的cos值
        [2] sin_cache: (tile_num, MAX, K_pad, 8) - 预计算的sin值
        [3] position_id: (tile_num, M) - 每个token的位置索引
  
    M是动态变量，表示合并后的总token数量。
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.in_data_tnsr = self.ctx.in_list[0]
        self.cos_tnsr = self.ctx.in_list[1]
        self.sin_tnsr = self.ctx.in_list[2]
        self.position_id_tnsr = self.ctx.in_list[3]
        self.out_data_tnsr = self.ctx.out_list[0]
        self.ele_bytes = self.in_data_tnsr.ele_bytes
        self.store_mode = 'q'

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num

        if self.ctx.rope_mode in ['M7']:
            # M8模式：K_ 8对齐，直接position_id进行gather加载
            load_tensors, vars_ = self.ts_gen.rope_load_11(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                    self.position_id_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
            x_1core_trans = load_tensors["x_1core_trans"]
            K_ = x_1core_trans.shape[-3]
            M_core = x_1core_trans.shape[-2]
            K8 = x_1core_trans.shape[-1]
            load_tensors[TN.Rope.x_1core].shape = [1, 2, M_core, K_, K8]
            load_tensors[TN.Rope.cos_1core].shape = [1, 1, M_core, K_, K8]
            load_tensors[TN.Rope.sin_1core].shape = [1, 1, M_core, K_, K8]
        elif self.ctx.rope_mode in ['M8']:
            # M8模式：K_未对齐到8（如K_=1,2），使用position_id进行gather后需要DLT slice
            load_tensors, vars_ = self.ts_gen.rope_load_12(
                [self.in_data_tnsr, self.cos_tnsr, self.sin_tnsr, self.position_id_tnsr],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[4],
                    tmp_space_l[5],
                    tmp_space_l[2],
                    tmp_space_l[3],
                ],
                core_num,
            )
        else:
            assert False, f"Unsupported rope_mode: {self.ctx.rope_mode}"
        self.block.set_load(load_tensors, vars_)

        # 计算tensors
        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)

        # 存储tensors
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        K_ = rope_compute.shape[-2]
        M_core = rope_compute.shape[-3]
        K2 = 2
        K8 = 8
        ele_bytes = rope_compute.ele_bytes

        trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[1, M_core, K_, 8],
            strides=trans_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_4([dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr], [tmp_space_l[1], tmp_space_l[2]],
                                                        self.store_mode, core_num)
        self.block.set_store(store_tensors, vars_)
        return self.block


class RopeOnlineTensors(TensorManager):
    """
    输入张量：
        [0] input_tensor: (tile_num, K_pie, M, 16) - Query或Key数据
        [1] cos: (tile_num, M, K_pad, 8) - 预计算的cos值
        [2] sin: (tile_num, M, K_pad, 8) - 预计算的sin值
    """

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.in_data_tnsr = self.ctx.in_list[0]
        self.cos_tnsr = self.ctx.in_list[1]
        self.sin_tnsr = self.ctx.in_list[2]
        self.out_data_tnsr = self.ctx.out_list[0]
        self.ele_bytes = self.in_data_tnsr.ele_bytes
        self.store_mode = 'q'

    def make(self):
        tmp_space_l = self.ctx.tmp_space_l
        core_num = self.ctx.core_num

        if self.ctx.rope_mode in ['M7']:
            # M7模式：K_ 8对齐，直接RDMA加载
            load_tensors, vars_ = self.ts_gen.rope_load_13(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[2],
                    tmp_space_l[3],
                    tmp_space_l[4],
                    tmp_space_l[5],
                ],
                core_num,
            )
        elif self.ctx.rope_mode in ['M8']:
            # M8模式：K_未对齐到8，需要DLT slice从K_pad中提取K_
            load_tensors, vars_ = self.ts_gen.rope_load_17(
                [
                    self.in_data_tnsr,
                    self.cos_tnsr,
                    self.sin_tnsr,
                ],
                [
                    tmp_space_l[0],
                    tmp_space_l[1],
                    tmp_space_l[2],
                    tmp_space_l[3],
                    tmp_space_l[4],
                    tmp_space_l[5],
                ],
                core_num,
            )
        else:
            assert False, f"Unsupported rope_mode: {self.ctx.rope_mode}"
        self.block.set_load(load_tensors, vars_)

        # 计算tensors
        x_1core = load_tensors[TN.Rope.x_1core]
        cos_1core = load_tensors[TN.Rope.cos_1core]
        sin_1core = load_tensors[TN.Rope.sin_1core]

        compute_tensors, vars_ = self.ts_gen.rope_compute_fused(
            [x_1core, cos_1core, sin_1core],
            tmp_space_l,
        )
        self.block.set_compute(compute_tensors, vars_)

        # 存储tensors - 与RopeQPrefTensors M7/M8模式一致
        rope_compute = compute_tensors[TN.Rope.rope_compute]
        K_ = rope_compute.shape[-2]
        M_core = rope_compute.shape[-3]
        K2 = 2
        K8 = 8
        ele_bytes = rope_compute.ele_bytes

        trans_strides = [
            [
                K8 * ele_bytes // L2.DLT_UNITS,
                K2,
                M_core,
                K_,
            ],
            [1, K_ * M_core * K8 * ele_bytes // L2.DLT_UNITS, K_ * K8 * ele_bytes // L2.DLT_UNITS, K8 * ele_bytes // L2.DLT_UNITS],
        ]
        dlt_concat_in = rope_compute.clone(
            name=TN.Rope.dlt_concat_in,
            shape=[1, M_core, K_, 8],
            strides=trans_strides,
        )
        store_tensors, vars_ = self.ts_gen.rope_store_4(
            [dlt_concat_in, self.out_data_tnsr, self.in_data_tnsr],
            [tmp_space_l[1], tmp_space_l[2]],
            self.store_mode,
            core_num
        )
        self.block.set_store(store_tensors, vars_)
        return self.block