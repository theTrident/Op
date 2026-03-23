from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, ReshapeTools
from AGOPS.operator_compiler.task.dlt.schedule import BufManager
from AGOPS.operator_compiler.kernel import KlTDMA


class MoveTask(DLTTask):
    """ Move data
        TCM 1 -> TCM 2
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Move
        self.init_context()
        self.ele_bytes      = self.tensor_out_list[0].ele_bytes
        self.ctx.limit      = 4 * L2.L2_GROUP_SIZE
    # yapf: enable

    def move_tcm(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        data_in_tnsr = self.ctx.in_list[0].clone(
            name='data_in_tensor',
            shape=ReshapeTools(self.ele_bytes).split_0(
                self.ctx.in_list[0].shape,
                self.ctx.in_list[0].tile_map.axis,
                self.ctx.in_list[0].tile_map.tile_num,
            ),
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

    def lower(self):
        # self.shape_norm()
        """ alloc L2 space """
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.move_tcm())
        return job
