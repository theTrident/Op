from AGOPS.operator_compiler.task.dlt.transpose_task import TransposeTask
from AGOPS.utility import NodeType


class DitTransposeTask(TransposeTask):
    """ DitTranspose
        (tile, batch, h, c', w, c16)--> (tile, c', batch, h, w, c16) = (tile, c', batch*h*w, c16)
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.DitTranspose
        self.attrs['perm']  = [0, 3, 1, 2, 4, 5]
    # yapf: enable
