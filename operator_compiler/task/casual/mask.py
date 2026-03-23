from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import L2, SHJob, ParallelDataMap, BufferType
from AGOPS.operator_compiler.kernel import KlTDMA
import copy


class MaskTask(SHTask):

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
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            job.loading_variable(original_vars_list, self.vars_address)
        job.scalar_wait(False, self.wbarrier)
        L = self.tensor_in_list[0].shape[-1]
        nop_tensor = self.tensor_in_list[0].clone(name='nop',
                                                  shape=(1, L),
                                                  core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                                  loc=BufferType.L2,
                                                  addr=0,
                                                  strides=None)

        t2_l2 = self.tensor_in_list[0].clone(name='t2_tile',
                                             shape=(1, L),
                                             core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                             loc=BufferType.L2,
                                             addr=L2.L2_GROUP_SIZE * 2,
                                             strides=None)

        mask_kernel = KlTDMA('generate_mask')
        mask_kernel.construct([nop_tensor], [copy.deepcopy(t2_l2)], {'valid_length': self.tensor_in_list[1].var})
        mask_kernel.set_core_id([0])
        mask_kernel.set_sbarrier(self.sbarrier)
        job._fn(mask_kernel)

        return job
