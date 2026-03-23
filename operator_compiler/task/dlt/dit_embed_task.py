from AGOPS.operator_compiler.task.dlt.embeding_task import DLTTask
from AGOPS.operator_compiler.task.dlt.move_task import MoveTask
from AGOPS.operator_compiler.task.dlt.embeding_task import EmbedTask
from AGOPS.utility import NodeType, SHJob


class DitEmbedTask(DLTTask):
    """ qwen25-vl language, prefill:copy, decode:embedding
        stage = tensor_in_list[-1].var
        stage == 0: Move ids(2bf16->uint32) -> output
        stage == 1: Embedding
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type = NodeType.DitEmbed
        self.init_context()
        self.embedding = EmbedTask(name + '_embed', tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        move_in_tensor = tensor_in_list[1].clone(
            name=tensor_in_list[1].name + "_reshape",
            dtype=tensor_out_list[0].dtype,
            shape=tensor_out_list[0].shape,
        )
        self.move = MoveTask(name + '_move', [move_in_tensor], tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        """ gen jobs """
        stage_flag = self.tensor_in_list[-1].var
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)

        with job._if(stage_flag == 0):
            job._job(self.move.move_tcm())
        with job._if(stage_flag == 1):
            job._job(self.embedding.task_jobs())
        return job
