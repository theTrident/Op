from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.operator_compiler.kernel.vector.exp_kernel import ExpKernel
from AGOPS.utility import L2


class ExpTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.c_kernel = None

    def alloc_l2(self):
        self.input_space = [0]
        self.output_space = [L2.L2_GROUP_SIZE * 4]

    def shape_norm(self):
        """Flatten to 1D: (tile_num, ...) -> (1, total)"""
        total = self.prod(self.tensor_in_list[0].shape[1:])
        target_shape = (1, total)
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def lower(self):
        """Single-pass load -> compute -> store, no tilling."""
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()

        sch = VecSchedule()
        res_dtype = self.tensor_out_list[0].dtype
        t_in = self.tensor_in_list[0]
        t_out = self.tensor_out_list[0]

        s_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        o_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1],
                          tcm_region=self.tensor_out_list[0].tcm_region)

        k_load, t_l2 = sch.load_pattern(t_in, self.input_space[0], s_info)
        k_c, t_c = sch.compute(ExpKernel, [t_l2], self.output_space[0], dst_dtype=res_dtype)
        k_store, _ = sch.store_pattern(t_c, t_out.addr, o_info)

        # barrier: wbarrier[14] -> Load -> [0] -> Compute -> [1] -> Store -> sbarrier[14]
        for i, k in enumerate([k_load, k_c, k_store]):
            k.set_sbarrier([i + 1])
            k.set_wbarrier([i])
        k_load.set_wbarrier([14])
        k_store.set_sbarrier([14])

        # single pass
        self.job.scalar_set([14])
        for k in [k_load, k_c, k_store]:
            self.job._fn(k)
        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)

        return self.job
