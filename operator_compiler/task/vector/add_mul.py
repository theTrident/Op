from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import K16Shape

from AGOPS.utility import L2, ParallelDataMap
from AGOPS.operator_compiler.kernel import (AddMulKernel)


class AddMulTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.tile_num = 0

    def alloc_l2(self):
        self.input_space = [i * L2.L2_GROUP_SIZE for i in range(3)]
        self.output_space = [(i + 5) * L2.L2_GROUP_SIZE for i in range(3)]

    def shape_norm(self):
        self.tile_num = self.tensor_in_list[0].shape[0]
        tile_map = self.tensor_in_list[0].tile_map
        split_tile_axis = self.tensor_in_list[0].shape[tile_map.axis] // tile_map.tile_num
        target_shape = K16Shape(split_tile_axis, *self.tensor_in_list[0].shape[tile_map.axis + 1:])
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=target_shape)
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=target_shape)

    def lower(self):
        self.alloc_l2()
        sch = VecSchedule()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        all_core_map = ParallelDataMap(0, 1, [i for i in range(1)])
        tensor_list = self.tile_parallel()
        _, h, w = tensor_list[0].shape
        k_load_in1, t_in1_l2 = sch.load(tensor_list[0], self.input_space[0], 1, 0, dst_strides=None)
        k_load_in2, t_in2_l2 = sch.load(tensor_list[1], self.input_space[1], 1, 0, dst_strides=None)
        k_load_in3, t_in3_l3 = sch.load(tensor_list[2], self.input_space[2], 1, 0, dst_strides=None)
        k_load_in1.tensor_out_list[0].strides = None
        k_load_in2.tensor_out_list[0].strides = None
        k_load_in3.tensor_out_list[0].strides = None
        k_muladd, t_addscale = sch.compute(AddMulKernel, [
            t_in1_l2.clone(shape=(h, w), strides=None, core_map=all_core_map),
            t_in2_l2.clone(shape=(h, w), strides=None, core_map=all_core_map),
            t_in3_l3.clone(shape=(h, 1), strides=None, core_map=all_core_map)
        ],
                                           self.output_space[0],
                                           dst_dtype=self.tensor_out_list[0].dtype)
        k_store, _ = sch.store(tensor_list[-1], self.output_space[0], 1, 0)
        k_store.tensor_in_list[0].strides = None
        # sync
        pip = [k_load_in1, k_load_in2, k_load_in3, k_muladd, k_store]
        for i, k in enumerate(pip):
            k.set_sbarrier([(i + 1) % 14])
            k.set_wbarrier([(i % 14)])

        pip[0].set_wbarrier(self.wbarrier)
        pip[-1].set_sbarrier(self.sbarrier)

        # lower
        for k in pip:
            self.job._fn(k)

        return self.job
