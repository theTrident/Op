from typing import List
from AGOPS.operator_compiler.base import Context
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.base.context import Context
from AGOPS.utility import SHJob
from AGOPS.operator_compiler.task.tensor.attention.attention_context import AttentionContext


class AttentionTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    """Split specified axis according to the tile_map.

    Parameters
    ----------
    None
        
    Returns
    -------
    None:
    """

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def lower(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        attention_job = SHJob()
        if 'tile_num' not in self.attrs:
            self.attrs['tile_num'] = self.tensor_in_list[0].shape[0]
        self.tile_split()
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            # unique_vars_list = []
            # '''remove redundant variable'''
            # [unique_vars_list.append(item) for item in original_vars_list if item not in unique_vars_list]
            attention_job.loading_variable(original_vars_list, self.vars_address)
        context = AttentionContext(self.tensor_in_list, self.tensor_out_list, self.attrs, self.sbarrier, self.wbarrier)
        job = context.implement()
        attention_job._job(job)

        return attention_job

    def schedule(self, M_list) -> Context:
        ...
