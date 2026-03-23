from AGOPS.utility import NodeType, ReshapeManager
from AGOPS.operator_compiler.task.dlt.slice_task import SliceTask


class BatchSliceTask(SliceTask):
    """ Batch Slice
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.BatchSlice
    # yapf: enable

    def shape_norm(self):
        batch = self.attrs['batch']
        axis = self.attrs['axis'][0]
        in_shape = [
            *self.tensor_in_list[0].shape[:axis], batch, self.tensor_in_list[0].shape[axis] // batch, *self.tensor_in_list[0].shape[axis + 1:]
        ]
        out_shape = [
            *self.tensor_out_list[0].shape[:axis], batch, self.tensor_out_list[0].shape[axis] // batch, *self.tensor_out_list[0].shape[axis + 1:]
        ]
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).slice([in_shape[1:]], [out_shape[1:]], axis)
        self.tensor_in_list[0].reshape(ishape_l[0])
        self.tensor_out_list[0].reshape(oshape_l[0])
