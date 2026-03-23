from AGOPS.operator_compiler.task.vector.vvv_task_old import VVVTaskOld
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2
from AGOPS.operator_compiler.kernel import ReduceMaxKernel


class ReduceMaxTask(VVVTaskOld):

    def alloc_l2(self):
        self.in_block = [L2.L2_GROUP_SIZE * i for i in range(6)]
        self.out_block = [L2.L2_GROUP_SIZE * (i + 6) for i in range(2)]

    def shape_norm(self):
        sch = VecSchedule()
        _shape = self.tensor_in_list[0].shape
        self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], (1, _shape[-1]))
        self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], (1, _shape[-1]))

    def lower(self):
        self.alloc_l2()
        self.shape_norm()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        sch = VecSchedule()
        s_in = SplitInfo(LayoutKind.ELEMENT_WISE)
        k_load_in, t_load_in = sch.load_pattern(self.tensor_in_list[0], self.in_block[0], split_info=s_in)

        k_max, t_max = sch.reduce(ReduceMaxKernel, [t_load_in], self.out_block[0])
        k_store, _ = sch.store_pattern(t_max, self.tensor_out_list[0].addr, s_in)

        _exec = [k_load_in, k_max, k_store]
        for i, k in enumerate(_exec):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])

        _exec[0].set_wbarrier(self.wbarrier)
        _exec[-1].set_sbarrier(self.sbarrier)

        for k in _exec:
            self.job._fn(k)

        return self.job
