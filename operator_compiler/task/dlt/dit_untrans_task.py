from AGOPS.operator_compiler.task.dlt.transpose_task import TransposeTask
from AGOPS.utility import NodeType


class DitUnTransposeTask(TransposeTask):
    """ DitUnTranspose
        (tile, p*p*c', batch*h*w, c16) = (tile, p, p, c', batch, h, w, c16) --> (tile, batch, h, p, c', w, p, c16) = (tile, batch, h*p, c', w*p, c16)
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.DitUnTranspose
    # yapf: enable

    def shape_norm_(self):
        # (tile, p*p*c', batch*h*w, c16) = (tile, p, p, c', batch, h, w, c16) --> (tile, batch, p, h, c', p, w, c16) = (tile, batch, p*h, c', p*w, c16)
        self.ctx.perm = [0, 4, 1, 5, 3, 2, 6, 7]
        self.B = self.out_data_tnsr.shape[1]
        self.C_ = self.out_data_tnsr.shape[3]
        self.P = int((self.in_data_tnsr.shape[1] // self.C_)**0.5)
        self.H = self.out_data_tnsr.shape[2] // self.P
        self.W = self.out_data_tnsr.shape[4] // self.P
        self.C16 = self.in_data_tnsr.shape[-1]

    def shape_norm(self):
        # (tile, p*p*c', batch*h*w, c16) = (tile, p, p, c', batch, h, w, c16) --> (tile, batch, h, p, c', w, p, c16) = (tile, batch, h*p, c', w*p, c16)
        # self.ctx.perm = [0, 4, 5, 1, 3, 6, 2, 7]    # shape0==1
        self.ctx.perm = [3, 4, 0, 2, 5, 1, 6]
        B = self.out_data_tnsr.shape[1]
        C_ = self.out_data_tnsr.shape[3]
        P = int((self.in_data_tnsr.shape[1] // C_)**0.5)
        H = self.out_data_tnsr.shape[2] // P
        W = self.out_data_tnsr.shape[4] // P
        C16 = self.in_data_tnsr.shape[-1]
        self.in_data_tnsr = self.ctx.in_list[0].clone(name=self.in_data_tnsr.name, shape=[
            P,
            P,
            C_,
            B,
            H,
            W,
            C16,
        ])
        self.out_data_tnsr = self.ctx.out_list[0].clone(name=self.out_data_tnsr.name,
                                                        shape=[
                                                            self.in_data_tnsr.shape[3],
                                                            self.in_data_tnsr.shape[4],
                                                            self.in_data_tnsr.shape[0],
                                                            self.in_data_tnsr.shape[2],
                                                            self.in_data_tnsr.shape[5],
                                                            self.in_data_tnsr.shape[1],
                                                            self.in_data_tnsr.shape[6],
                                                        ])
        self.in_data_tnsr.tile_map.tile_num = 1
        self.out_data_tnsr.tile_map.tile_num = 1
