from AGOPS.operator_compiler.task.vector.vvv_task_old import VVVTaskOld
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.utility import L2
from AGOPS.operator_compiler.kernel import MulsAddKernel


class MulsAddTask(VVVTaskOld):

    def alloc_l2(self):
        self.in1_space = [L2.L2_GROUP_SIZE * i for i in range(2)]
        self.in2_space = [L2.L2_GROUP_SIZE * (i + 2) for i in range(2)]
        self.out_space = [L2.L2_GROUP_SIZE * (i + 4) for i in range(2)]

    def lower(self):
        self.alloc_l2()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        # tile tile axis.
        tensors = []
        tile_map = self.tensor_in_list[0].tile_map
        _shape = list(self.tensor_in_list[0].shape)
        _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num
        tensors.append(self.tensor_in_list[0].clone(self.tensor_in_list[0].name + '_single_tile', shape=_shape))
        tensors.append(self.tensor_in_list[1].clone(self.tensor_in_list[1].name + '_single_tile', shape=_shape))
        tensors.append(self.tensor_out_list[0].clone(self.tensor_out_list[0].name + '_single_tile', shape=_shape))
        scalar = self.tensor_out_list[0].clone(scalar=self.attrs['scalar'])
        # schedule.
        vec = VecSchedule()
        k_load_in1, in1 = vec.load(tensors[0], self.in1_space[0], 4, 1)
        k_load_in2, in2 = vec.load(tensors[1], self.in2_space[0], 4, 1)
        k_muls_add, res_l2 = vec.compute(MulsAddKernel, [in1.clone(strides=None), in2.clone(strides=None), scalar],
                                         self.out_space[0],
                                         dst_dtype=self.tensor_out_list[0].dtype)
        k_store, _ = vec.store(tensors[-1], self.out_space[0], 4, 1)
        # alloc barrier.
        k_load_in1.set_wbarrier(self.wbarrier)
        k_load_in1.set_sbarrier([1])
        k_load_in2.set_wbarrier([1])
        k_load_in2.set_sbarrier([2])
        k_muls_add.set_wbarrier([2])
        k_muls_add.set_sbarrier([3])
        k_store.set_wbarrier([3])
        k_store.set_sbarrier(self.sbarrier)
        # lower.
        self.job._fn(k_load_in1)
        self.job._fn(k_load_in2)
        self.job._fn(k_muls_add)
        self.job._fn(k_store)

        return self.job
