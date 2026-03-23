
import math
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.base import SHTask

class AddTask(SHTask):
    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)
        self.attrs["vvv_op"] = "Add"

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute element-wise addition: TC = TA + TB."""
        tilling_sz = 2 * 32 * 1024 # 2 Group
        tilling_num = tilling_sz // 2
        ta = l.reshape(TA, [52, 4, math.prod(TA.shape[2:])])
        tb = l.reshape(TB, [52, 4, math.prod(TB.shape[2:])])
        tc = l.reshape(TC, [52, 4, math.prod(TC.shape[2:])])

        with l.parallel([ta, tb, tc], axis=[0, 0, 0]) as t:  # tile view: (4, 256 * 256)
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c: # core view: (256 * 256)
                l.synchronize(None, sb=15, wb=-1)
                for i in range(ta.shape[2] // tilling_num):
                    tile_a = l.subview(c[0], [i * tilling_num], [tilling_num])
                    tile_b = l.subview(c[1], [i * tilling_num], [tilling_num])
                    tile_c = l.subview(c[2], [i * tilling_num], [tilling_num])

                    l_a = l.load(0, tile_a)
                    l_b = l.load(2 * 32 * 1024, tile_b)
                    l.synchronize(l_a, sb=-1, wb=15)
                    l.synchronize(l_b, sb=1, wb=-1)
                    l_c = l.add(4 * 32 * 1024, l_a, l_b)
                    l.synchronize(l_c, sb=2, wb=1)
                    res = l.store(l_c, 4 * 32 * 1024, tile_c)
                    l.synchronize(res, sb=15, wb=2)

                if ta.shape[2] % tilling_num != 0:
                    offset = (ta.shape[2] // tilling_num) * tilling_num
                    rem_num = ta.shape[2] % tilling_num
                    tile_a = l.subview(c[0], [offset], [rem_num])
                    tile_b = l.subview(c[1], [offset], [rem_num])
                    tile_c = l.subview(c[2], [offset], [rem_num])

                    l_a = l.load(0, tile_a)
                    l_b = l.load(2 * 32 * 1024, tile_b)
                    l.synchronize(l_a, sb=-1, wb=15)
                    l.synchronize(l_b, sb=1, wb=-1)
                    l_c = l.add(4 * 32 * 1024, l_a, l_b)
                    l.synchronize(l_c, sb=2, wb=1)
                    res = l.store(l_c, 4 * 32 * 1024, tile_c)
                    l.synchronize(res, sb=15, wb=2)

    def lower(self):
        self.job = self.compute(self.tensor_in_list[0], self.tensor_in_list[1], self.tensor_out_list[0])
        self.job.loading_variable(self.search_vars(), self.vars_address)
        return self.job
