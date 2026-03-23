from AGOPS.operator_compiler.task.dlt.concat_task import ConcatTask
from AGOPS.utility import NodeType, ReshapeManager
import copy


class BatchConcatTask(ConcatTask):
    """ Batch Concat
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.BatchConcat
        self.ele_bytes      = self.tensor_out_list[0].ele_bytes
    # yapf: enable

    def shape_norm(self):
        axis = self.attrs['axis']
        batch = self.attrs['batch']
        tensor_in_shapes = []
        for i in range(len(self.tensor_in_list)):
            in_shape = [
                *self.tensor_in_list[i].shape[1:axis], batch, self.tensor_in_list[i].shape[axis] // batch, *self.tensor_in_list[i].shape[axis + 1:]
            ]
            tensor_in_shapes.append(in_shape)
        out_shape = [
            *self.tensor_out_list[0].shape[1:axis], batch, self.tensor_out_list[0].shape[axis] // batch, *self.tensor_out_list[0].shape[axis + 1:]
        ]
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes).concat(tensor_in_shapes, [out_shape], axis)
        self.ctx.tensor_in_list = copy.deepcopy(self.tensor_in_list)  # keep ori shape info
        self.ctx.tensor_out_list = copy.deepcopy(self.tensor_out_list)
        for i in range(len(ishape_l)):
            self.tensor_in_list[i].reshape(ishape_l[i])
            self.ctx.in_list[i] = self.tensor_in_list[i]
        self.tensor_out_list[0].reshape(oshape_l[0])
        self.ctx.out_list[0] = self.tensor_out_list[0]
