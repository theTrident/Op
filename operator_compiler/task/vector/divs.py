from AGOPS.operator_compiler.task.vector.vs_task import VSTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.utility import L2
from AGOPS.operator_compiler.kernel import DivsKernel


class DivsTask(VSTask):
    """Divs Task with 4D dynamic shape support.

    Key: Flatten to 1D and avoid sch.tilling() to preserve Var/Expr.
    """

    def shape_norm(self):
        """Flatten 4D to 1D: (tile_num, k1, M, K16) -> (1, total)

        total = prod(shape[1:]) to preserve Var/Expr
        """
        original_shape = self.tensor_in_list[0].shape
        # Flatten completely: prod(shape[1:]) to preserve Var
        total = self.prod(original_shape[1:])
        target_shape = (1, total)

        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def lower(self):
        """Simplified lower without tilling to preserve dynamic shape."""
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()

        sch = VecSchedule()
        res_dtype = self.tensor_out_list[0].dtype

        t_in = self.tensor_in_list[0]
        t_out = self.tensor_out_list[0]

        # Simple mode: do not use addr_gen
        s_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1])
        o_info = SplitInfo(LayoutKind.ELEMENT_WISE, [1],
                          tcm_region=self.tensor_out_list[0].tcm_region)

        k_load, t_l2 = sch.load_pattern(t_in, self.input_space[0], s_info)
        scalar = self.tensor_out_list[0].clone(scalar=self.scalar)
        k_c, t_c = sch.compute(DivsKernel, [t_l2, scalar], self.output_space[0], dst_dtype=res_dtype)
        # Key fix: directly pass the actual address t_out.addr, do not use addr_gen
        k_store, _ = sch.store_pattern(t_c, t_out.addr, o_info)

        # sync
        for i, k in enumerate([k_load, k_c, k_store]):
            k.set_sbarrier([i + 1])
            k.set_wbarrier([i])
        k_load.set_wbarrier([14])
        k_store.set_sbarrier([14])

        # lower
        self.job.scalar_set([14])
        for k in [k_load, k_c, k_store]:
            self.job._fn(k)
        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)

        return self.job
