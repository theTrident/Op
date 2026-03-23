from AGOPS.utility import SHJob, NodeType
from AGOPS.operator_compiler.task.dlt.transpose_task import TransposeTask
from AGOPS.operator_compiler.kernel import KlTDMA


class LlamaTransTask(TransposeTask):
    """ Transpose
        prefill: copy.
        decode: (0, 2, 1, 3):  (64, TOKEN_LEN, 4, 16) -> (64, 4, TOKEN_LEN, 16)
        Generalization & big shape is not supported now.
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.LlamaTrans
    # yapf: enable

    def copy_tdma(self):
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
            strides=None,
        )
        data_out_tnsr = self.out_data_tnsr.clone(
            name='data_out_tnsr',
            shape=data_in_tnsr.shape,
        )
        """ kernel_gernerator """
        tdma_data = KlTDMA('tdma_copy')
        tdma_data.construct([data_in_tnsr], [data_out_tnsr], {})
        """ barrier manager """
        if self.sbarrier is not None:
            tdma_data.set_sbarrier(self.sbarrier)
        """ gen jobs """
        job = SHJob()
        job._fn(tdma_data)
        return job

    def lower(self):
        stage_flag = self.tensor_in_list[-1].var
        self.ctx.perm = [0, 2, 1, 3]
        """ single tile lowering """
        """ gen jobs """
        job = SHJob()
        if self.wbarrier is not None:
            job.scalar_wait(False, self.wbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        with job._if(stage_flag == 0):
            job._job(self.copy_tdma())
        with job._if(stage_flag == 1):
            job._job(self.trans())
        return job
