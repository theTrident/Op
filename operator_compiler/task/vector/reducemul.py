from AGOPS.operator_compiler.task.vector.vvv_task_old import VVVTaskOld
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.utility import L2
from AGOPS.operator_compiler.kernel import ReduceMulKernel


class ReduceMulTask(VVVTaskOld):

    def alloc_l2(self):
        self.in1_space = [L2.L2_GROUP_SIZE * i for i in range(6)]
        self.out_space = [L2.L2_GROUP_SIZE * (i + 6) for i in range(2)]

    def lower(self):
        self.alloc_l2()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        # tile tile_axis.
        tensors = []
        tile_map = self.tensor_in_list[0].tile_map
        _shape = list(self.tensor_in_list[0].shape)
        _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num
        tensors.append(self.tensor_in_list[0].clone(self.tensor_in_list[0].name + '_single_tile', shape=_shape))
        tensors.append(self.tensor_out_list[0].clone(self.tensor_out_list[0].name + '_single_tile', shape=_shape))
        # schedule.
        vec = VecSchedule()
        k_load_in1, in1 = vec.load(tensors[0], self.in1_space[0], 1, 1)
        k_reduce_sum, t_reduce_sum = vec.reduce(ReduceMulKernel, in1.clone(strides=None), self.out_space[0], attrs={"axis": -2})
        k_store, _ = vec.store(tensors[-1], self.out_space[0], 4, 1)
        # alloc barrier.
        k_load_in1.set_wbarrier(self.wbarrier)
        k_load_in1.set_sbarrier([1])
        k_reduce_sum.set_wbarrier([1])
        k_reduce_sum.set_sbarrier([2])
        k_store.set_wbarrier([2])
        k_store.set_sbarrier(self.sbarrier)
        # lower.
        self.job._fn(k_load_in1)
        self.job._fn(k_reduce_sum)
        self.job._fn(k_store)

        return self.job
