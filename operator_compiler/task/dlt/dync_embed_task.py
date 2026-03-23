from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, ReshapeTools, L2, Var, NodeType, RemapCell
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, KlDLT
from AGOPS.operator_compiler.task.dlt.schedule import BufManager
from AGOPS.utility import TensorName as TN


class DyncEmbedTask(DLTTask):
    """ Dynic Embed

    Support:
        M=1: 64,MAX,K -> RDMA gather -> 64,1,K -> WDMA -> 64,1,K

    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.in_data_tnsr   = self.tensor_in_list[0]
        self.index_tnsr     = self.tensor_in_list[1]
        self.out_data_tnsr  = self.tensor_out_list[0]
        self.ele_bytes      = self.in_data_tnsr.ele_bytes
        self.reshape        = ReshapeTools(self.ele_bytes)
        self.node_type      = NodeType.DyncEmbed
        self.init_context()
    # yapf: enable

    def M1(self):
        ids = Var('ids', self.index_tnsr.dtype, 0)
        axis = self.attrs['axis']
        buf_limit = 4 * L2.L2_GROUP_SIZE
        tmp_space_l = BufManager(buf_limit).alloc_space_seq(2)
        """ gen tensor"""
        ids_1tile_tcm = self.index_tnsr.clone(
            name='ids_1tile_tcm',
            shape=self.reshape.split_0(self.index_tnsr.shape, self.index_tnsr.tile_map.axis, self.index_tnsr.tile_map.tile_num),
        )
        ids_1core = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            addr_generator=None,
        )
        ids_lut = ids_1tile_tcm.clone(
            name=TN.Embed.ids_1core,
            addr=0,
            addr_generator=None,
        )
        data_1tile_tcm = self.in_data_tnsr.clone(
            name='data_1tile_tcm',
            shape=self.reshape.split_0(self.in_data_tnsr.shape, self.in_data_tnsr.tile_map.axis, self.in_data_tnsr.tile_map.tile_num),
            strides=None,
        )
        data_4core = data_1tile_tcm.clone(
            name='data_4core',
            addr=tmp_space_l[0].addr,
            loc=tmp_space_l[0].loc,
            strides=None,
        )
        dlt_shape = self.out_data_tnsr.shape[1:]
        data_1core = data_4core.clone(
            name='data_1core',
            addr=data_4core.addr,
            loc=data_4core.loc,
            shape=dlt_shape,
            strides=RemapCell(self.ele_bytes, L2.DLT_UNITS).gather([dlt_shape[0], data_4core.shape[self.attrs['axis']], dlt_shape[2]], dlt_shape),
        )
        dlt_1core = data_1core.clone(
            name='dlt_1core',
            addr=tmp_space_l[1].addr,
            loc=tmp_space_l[1].loc,
            strides=None,
        )
        out_1tile_tcm = self.out_data_tnsr.clone(
            name='out_1tile_tcm',
            shape=dlt_1core.shape,
        )
        """ gen kernel """
        rdma_table = KlRDMA('RDMA_TABLE')
        rdma_table.construct(
            [ids_1tile_tcm],
            [ids_1core],
            {},
        )
        lut_table = KlDLT('LUT')
        lut_table.construct(
            [ids_1core],
            [ids_lut],
            {
                'dlt_mode': 'lut',
            },
        )
        lut_table.set_core_id([0])
        rdma_kn = KlRDMA('RDMA')
        rdma_kn.construct(
            [data_1tile_tcm],
            [data_4core],
            {},
        )
        dlt_kn = KlDLT('DLT')
        dlt_kn.construct(
            [data_1core],
            [dlt_1core],
            {
                'dlt_mode': 'gather',
                'axis': self.attrs['axis'],
            },
        )
        dlt_kn.set_core_id([0])
        wdma_kn = KlWDMA('WDMA')
        wdma_kn.construct(
            [dlt_1core],
            [out_1tile_tcm],
            {},
        )
        kn_list = [rdma_table, lut_table, rdma_kn, dlt_kn, wdma_kn]
        """ set barrier """
        kn_list[0].set_sbarrier([1])
        kn_list[1].set_wbarrier([1])
        kn_list[1].set_sbarrier([2])
        kn_list[2].set_wbarrier([2])
        kn_list[2].set_sbarrier([3])
        kn_list[3].set_wbarrier([3])
        kn_list[3].set_sbarrier([4])
        kn_list[4].set_wbarrier([4])
        if self.sbarrier is not None:
            kn_list[-1].set_sbarrier(self.sbarrier)
        """gen jobs"""
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        job._addr_init(ids, self.index_tnsr.addr, reg_region=self.index_tnsr.tcm_region)
        job._fn(rdma_table)
        job._fn(lut_table)
        job._fn(rdma_kn)
        job._fn(dlt_kn)
        job._fn(wdma_kn)
        return job

    def lower(self):
        """ single tile lowering """
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.M1())
        return job
