# yapf: disable
class Name(object):
    ...

class TensorName(Name):

    class Common(object):
        data_1tile_tcm  = 'data_1tile_tcm'
        data_4core      = 'data_4core'
        data_1core      = 'data_1core'
        dlt_1core       = 'dlt_1core'
        out_4core       = 'out_4core'
        out_1tile_tcm   = 'out_1tile_tcm'
    class Rope(object):
        x_1tile_tcm     = 'x_1tile_tcm'
        x_4core         = 'x_4core'
        x_1core         = 'x_1core'
        x_1core_1       = 'x_1core_1'
        x_1core_2       = 'x_1core_2'
        x1_1core        = 'x1_1core'
        x2_1core        = 'x2_1core'
        x_1core         = 'x_1core'

        x1_1tile_tcm    = 'x1_1tile_tcm'
        x2_1tile_tcm    = 'x2_1tile_tcm'
        x1_4core        = 'x1_4core'
        x2_4core        = 'x2_4core'

        x_4core_pref    = 'x_4core_pref'
        x_1tile_pref    = 'x_1tile_pref'
        x_tcm_concat    = 'x_tcm_concat'
        x_1core_dcod    = 'x_1core_dcod'
        x_1tile_dcod    = 'x_1tile_dcod'

        cos_1tile_tcm   = 'cos_1tile_tcm'
        cos_4core       = 'cos_4core'
        cos_1core       = 'cos_1core'
        sin_1tile_tcm   = 'sin_1tile_tcm'
        sin_4core       = 'sin_4core'
        sin_1core       = 'sin_1core'
        rope_compute    = 'rope_compute'

        old_x_1tile_tcm = 'old_x_1tile_tcm'
        old_x_4core     = 'old_x_4core'

        imm_gen_in      = 'imm_gen_in'
        imm_gen_out     = 'imm_gen_out'

        mul_l_1         = 'mul_l_1_tsnr'
        mul_l_2         = 'mul_l_2_tsnr'
        mul_r_1         = 'mul_r_1_tsnr'
        mul_r_2         = 'mul_r_2_tsnr'
        sub             = 'sub_tsnr'
        add             = 'add_tsnr'

        dlt_trans_in    = 'dlt_trans_in'
        dlt_trans_out   = 'dlt_trans_out'
        dlt_concat_in   = 'dlt_concat_in'
        dlt_concat_out  = 'dlt_concat_out'

    class Embed(object):
        data_1tile_tcm  = 'data_1tile_tcm'
        data_4core      = 'data_4core'
        data_1core      = 'data_1core'
        ids_1tile_tcm   = 'ids_1tile_tcm'
        ids_1core       = 'ids_1core'
        ids_lut         = 'ids_lut'
        dlt_1core       = 'dlt_1core'
        out_1tile_tcm   = 'out_1tile_tcm'
        trans_1tile_tcm = 'trans_1tile_tcm'

    class Gather(object):
        data_1tile_tcm  = 'data_1tile_tcm'
        data_1core      = 'data_1core'
        data_1core_ping = 'data_1core_ping'
        data_1core_pang = 'data_1core_pang'
        ids_1tile_tcm   = 'ids_1tile_tcm'
        ids_1core       = 'ids_1core'
        ids_lut         = 'ids_lut'
        out_1core       = 'out_1core'
        out_1core_ping  = 'out_1core_ping'
        out_1core_pang  = 'out_1core_pang'
        out_1tile_tcm   = 'out_1tile_tcm'


class KernelName(Name):

    class Common(object):
        rdma_x          = 'rdma_x'
        dlt             = 'dlt'
        wdma            = 'wdma'

    class Rope(object):
        rdma_x          = 'rdma_x'
        rdma_cos        = 'rdma_cos'
        rdma_sin        = 'rdma_sin'
        rdma_old_data   = 'rdma_old_data'

        rope_compute    = 'rope_compute'

        wdma_x_core0    = 'wdma_x_core0'
        wdma_x_core1    = 'wdma_x_core1'
        wdma_x_core2    = 'wdma_x_core2'
        wdma_x_core3    = 'wdma_x_core3'
        rdma_x_core0    = 'rdma_x_core0'
        rdma_x_core1    = 'rdma_x_core1'
        rdma_x_core2    = 'rdma_x_core2'
        rdma_x_core3    = 'rdma_x_core3'
        rdma_x1_core    = 'rdma_x1_core'
        rdma_x1_core0   = 'rdma_x1_core0'
        rdma_x1_core1   = 'rdma_x1_core1'
        rdma_x1_core2   = 'rdma_x1_core2'
        rdma_x1_core3   = 'rdma_x1_core3'
        rdma_x2_core    = 'rdma_x2_core'
        rdma_x2_core0   = 'rdma_x2_core0'
        rdma_x2_core1   = 'rdma_x2_core1'
        rdma_x2_core2   = 'rdma_x2_core2'
        rdma_x2_core3   = 'rdma_x2_core3'
        rdma_cos_core   = 'rdma_cos_core'
        rdma_cos_core0  = 'rdma_cos_core0'
        rdma_cos_core1  = 'rdma_cos_core1'
        rdma_cos_core2  = 'rdma_cos_core2'
        rdma_cos_core3  = 'rdma_cos_core3'
        rdma_cos_core4  = 'rdma_cos_core4'
        rdma_cos_core5  = 'rdma_cos_core5'
        rdma_cos_core6  = 'rdma_cos_core6'
        rdma_cos_core7  = 'rdma_cos_core7'
        rdma_sin_core   = 'rdma_sin_core'
        rdma_sin_core0  = 'rdma_sin_core0'
        rdma_sin_core1  = 'rdma_sin_core1'
        rdma_sin_core2  = 'rdma_sin_core2'
        rdma_sin_core3  = 'rdma_sin_core3'
        rdma_sin_core4  = 'rdma_sin_core4'
        rdma_sin_core5  = 'rdma_sin_core5'
        rdma_sin_core6  = 'rdma_sin_core6'
        rdma_sin_core7  = 'rdma_sin_core7'

        dlt_x           = 'dlt_x'
        dlt_x1          = 'dlt_x1'
        dlt_x2          = 'dlt_x2'
        dlt_cos         = 'dlt_cos'
        dlt_sin         = 'dlt_sin'
        dlt_trans       = 'dlt_trans'
        dlt_concat      = 'dlt_concat'
        dlt_pad         = 'dlt_pad'
        pad_imm_0       = 'pad_imm_0'

        mul_l_1         = 'mul_l_1'
        mul_l_2         = 'mul_l_2'
        mul_r_1         = 'mul_r_1'
        mul_r_2         = 'mul_r_2'
        sub             = 'sub'
        add             = 'add'

        wdma_x          = 'wdma_x'
        wdma_x_pref     = 'wdma_x_pref'

    class Embed(object):
        rdma_ids        = 'rdma_ids'
        rdma_gather     = 'rdma_gather'
        dlt             = 'dlt'
        wdma            = 'wdma'

    class Gather(object):
        rdma_ids        = 'rdma_ids'
        dlt_ids         = 'dlt_ids'
        rdma_gather     = 'rdma_gather'
        wdma            = 'wdma'
        rdma_gather_ping= 'rdma_gather_ping'
        rdma_gather_pang= 'rdma_gather_pang'
        wdma_ping       = 'wdma_ping'
        wdma_pang       = 'wdma_pang'
