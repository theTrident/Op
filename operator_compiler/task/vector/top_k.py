from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2, SHType
from AGOPS.operator_compiler.kernel import (KTop16)


class TopKTask(VecTask):

    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE]
        self.block_1 = [L2.L2_GROUP_SIZE * 2, L2.L2_GROUP_SIZE * 3]
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]

    def shape_norm(self):
        s = self.tensor_in_list[0].shape
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, 4, s[-1] // 4))

    def lower(self):
        # schedule
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()
        l_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        s_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        t1 = self.tensor_in_list[0]
        k_load, t_in = sch.load_pattern(t1, self.block_0[0], l_info)
        k_top16, t_top16 = sch.compute(KTop16, [t_in], self.block_2[0], attrs=self.attrs, dst_dtype=SHType.fp32)
        t_top16 = sch.reshape(t_top16, (2, 16))
        k_pad, t_pad = sch.pad(t_top16, 1, 32, self.block_3[0], fack=False)
        tl = sch.split(t_pad, 0, 1)
        k_s_v, _ = sch.store_pattern(tl[0], self.tensor_out_list[0].addr, split_info=s_info)
        tl_idx = tl[1].clone(dtype=SHType.int32)
        k_s_i, _ = sch.store_pattern(tl_idx, self.tensor_out_list[1].addr, split_info=s_info)

        # sync
        k_load.set_wbarrier(self.wbarrier)
        k_load.set_sbarrier([1])
        k_top16.set_wbarrier([1])
        k_top16.set_sbarrier([2])
        k_pad.set_wbarrier([2])
        k_pad.set_sbarrier([3])
        k_s_v.set_wbarrier([3])
        k_s_v.set_sbarrier([4])
        k_s_i.set_wbarrier([4])
        k_s_i.set_sbarrier(self.sbarrier)

        # lower
        self.job._fn(k_load)
        self.job._fn(k_top16)
        self.job._fn(k_pad)
        self.job._fn(k_s_v)
        self.job._fn(k_s_i)

        return self.job
