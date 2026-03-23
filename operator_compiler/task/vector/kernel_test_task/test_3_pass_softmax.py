from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.utility import L2

from AGOPS.operator_compiler.kernel import (ReduceMaxKernel, SoftmaxP1Kernel, MulKernel)


class SoftmaxTask3Pass(VecTask):

    def alloc_l2(self):
        self.block_1 = [i * L2.L2_GROUP_SIZE for i in range(4)]
        self.block_2 = [(i + 4) * L2.L2_GROUP_SIZE for i in range(4)]

    def shape_norm(self):
        sch = VecSchedule()
        _shape = (1, 1, *self.tensor_in_list[0].shape[1:])
        self.tensor_in_list[0] = sch.reshape(self.tensor_in_list[0], _shape)
        self.tensor_out_list[0] = sch.reshape(self.tensor_out_list[0], _shape)

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.alloc_l2()
        self.shape_norm()
        sch = VecSchedule()
        s_i_info = SplitInfo(LayoutKind.K16, [2])
        s_o_info = SplitInfo(LayoutKind.K16, [2])
        softmax_attrs = {'softmax_pipe': 1}
        k_load, t_in = sch.load_pattern(self.tensor_in_list[0], self.block_1[0], s_i_info)
        k_p1, t_p1 = sch.reduce(ReduceMaxKernel, [t_in], self.block_2[0], attrs=softmax_attrs)
        k_p2, t_p2 = sch.compute(SoftmaxP1Kernel, [t_in], self.block_1[0], attrs=softmax_attrs)
        k_p3, t_p3 = sch.compute(MulKernel, [t_p2, t_p1], self.block_2[0])  # t_p1 is placeholder
        k_store, _ = sch.store_pattern(t_p3, self.block_2[0], s_o_info)

        _exec = [k_load, k_p1, k_p2, k_p3, k_store]
        for i, k in enumerate(_exec):
            k.set_wbarrier([i])
            k.set_sbarrier([(i + 1) % 14])
        k_load.set_wbarrier(self.wbarrier)
        k_store.set_sbarrier(self.sbarrier)

        self.job._fn(k_load)
        self.job._fn(k_p1)
        self.job._fn(k_p2)
        self.job.scalar_wait(False, k_p2.sbarrier)
        self.job.scalar_set(self.sbarrier)
        # for k in _exec:
        #     self.job._fn(k)

        return self.job
