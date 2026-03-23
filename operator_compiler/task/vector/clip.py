from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2
from AGOPS.operator_compiler.kernel import ClipKernel


class ClipTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def shape_norm(self):
        sch = VecSchedule()
        _shape = (1, self.prod(self.tensor_in_list[0].shape[1:]))
        self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], _shape)
        self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], _shape)

    def alloc(self):
        self.block0 = [i * L2.L2_GROUP_SIZE for i in range(4)]
        self.block1 = [(i + 4) * L2.L2_GROUP_SIZE for i in range(4)]

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc()
        sch = VecSchedule()
        s_in_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        k_l_in, t_l_in = sch.load_pattern(self.tensor_in_list[0], self.block0[0], s_in_info)
        k_clip, t_clip = sch.compute(ClipKernel, [t_l_in], self.block1[0], attrs=self.attrs)
        k_store, _ = sch.store_pattern(t_clip, self.tensor_out_list[0].addr, s_in_info)
        _exec = [k_l_in, k_clip, k_store]

        for i, k in enumerate(_exec):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])

        _exec[0].set_wbarrier(self.wbarrier)
        _exec[-1].set_sbarrier(self.sbarrier)

        for k in _exec:
            self.job._fn(k)

        return self.job
