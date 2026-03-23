from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob


class FakeTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def lower(self):
        self.tile_split()
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.scalar_set(self.sbarrier)
        return job
