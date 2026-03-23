from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, ReshapeManager, RemapCell, L2, ReshapeTools
from AGOPS.operator_compiler.kernel import KlTDMA


class SliceTask(DLTTask):
    """ Slice
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.ele_bytes      = self.tensor_in_list[0].ele_bytes
        self.reshape        = ReshapeTools(self.ele_bytes)
        self.node_type      = NodeType.Slice
        self.init_context()
    # yapf: enable

    def slice(self):
        """ alloc L2 space """
        # TCM -TCM, dosn't neet L2 space
        """ gen tensors """
        ### (X,Yin,Z) -> (X,Yout,Z)
        # X = self.tensor_in_list[0].shape[0]
        # Yi = self.tensor_in_list[0].shape[1]
        # Yo = self.tensor_out_list[0].shape[1]
        # Z = self.tensor_in_list[0].shape[2]
        # slice_src_strides = [
        #     [Z*Yo*self.ele_bytes//L2.DMA_UNITS, X, 1, 1,],
        #     [1, Z*Yi*self.ele_bytes//L2.DMA_UNITS, 0, 0,],
        # ]   # starts=0, steps=1
        slice_src_strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).slicer(self.tensor_in_list[0].shape, self.tensor_out_list[0].shape, 1)
        data_in_tnsr = self.tensor_in_list[0].clone(
            name='data_in_tensor',
            addr=self.tensor_in_list[0].addr + self.attrs['starts'][0] * self.tensor_in_list[0].shape[-1] * self.tensor_in_list[0].ele_bytes,
            shape=self.tensor_out_list[0].shape,
            strides=slice_src_strides,
        )
        data_out_tnsr = self.tensor_out_list[0].clone(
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

    def shape_norm(self):
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).slice([self.tensor_in_list[0].shape[1:]], [self.tensor_out_list[0].shape[1:]],
                                                                  self.attrs['axis'][0] - 1)
        self.tensor_in_list[0].reshape(ishape_l[0])
        self.tensor_out_list[0].reshape(oshape_l[0])

    def lower(self):
        """ single tile lowering """
        self.shape_norm()
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._job(self.slice())
        return job
