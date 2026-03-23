from AGOPS.operator_compiler.task.dlt.depad_task import DepadTask
from AGOPS.operator_compiler.task.dlt.move_task import MoveTask
from AGOPS.utility import SHJob, NodeType, Var, SHType
from AGOPS.operator_compiler.task.dlt.schedule import BufManager


class Depad1TIleTask(DepadTask):
    """ Depad One TIle
        (X, Y, Z) -> (X, Y_depad, Z)
    """

    # yapf: disable
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.Depad1TIle
        self.move           = MoveTask(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
    # yapf: enable

    def lower(self):
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(2)
        if 'execute_tile_id' in self.attrs:
            tile_id = self.attrs['execute_tile_id']
        else:
            tile_id = self.tensor_in_list[0].tile_map.tile_num - 1
        self.ctx.in_list[0] = self.tensor_in_list[0].clone(name=self.tensor_in_list[0].name + '_reshape',
                                                           shape=[1, *self.tensor_in_list[0].shape[1:]])
        self.ctx.out_list[0] = self.tensor_out_list[0].clone(name=self.tensor_out_list[0].name + '_reshape',
                                                             shape=[1, *self.tensor_out_list[0].shape[1:]])
        self.tensor_in_list[0] = self.ctx.in_list[0]
        self.tensor_out_list[0] = self.ctx.out_list[0]
        self.shape_norm()
        """ gen jobs """
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        lid = Var("lid", SHType.int32)
        with job._if(lid == tile_id):
            job._job(self.depad())
        with job._if(lid != tile_id):
            job._job(self.move.move_tcm())
        return job
