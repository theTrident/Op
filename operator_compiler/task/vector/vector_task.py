from typing import List
from AGOPS.operator_compiler.base import SHTask

from AGOPS.utility import SHJob, AddrGenerator, L2, SHTensor


class VecTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.job = SHJob()

    def tile_parallel(self) -> List[SHTensor]:
        tensor_list = []
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                tile_map = t.tile_map
                _shape = list(t.shape)
                _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num
                _name = self.tensor_in_list[0].name + '_single_tile'
                tensor_list.append(t.clone(_name, shape=_shape))
            else:
                tensor_list.append(t)

        return tensor_list

    def _set_addr_generator(self, engine_type, id, addr, len_0, str_0):
        addr_gen = AddrGenerator(engine_type, id, addr, 1, [len_0], [str_0])
        self.job.set_addr_generator(addr_gen)
        return addr_gen

    def load(self):
        ...

    def store(self):
        ...

    def vec_compute(self):
        ...

    def prod(self, shape):
        temp = 1
        for t in shape:
            temp = t * temp
        return temp

    def get_stride_4_core(self, length):
        return [[4, length * 4 // 128, 0, 0], [L2.L2_SIZE // 128, 1, 1, 1]]

    def up_align_128B(self, num):
        return (num + 127) // 128 * 128

    def DEBUG_print_barrier(self, k_list):
        for k in k_list:
            print(f'sbarrier : {k.sbarrier}\n')
            print(f'wbarrier : {k.wbarrier}\n')
