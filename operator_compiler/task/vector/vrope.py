from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
import copy
from AGOPS.utility import BufferType, L2, ParallelDataMap
from AGOPS.operator_compiler.kernel import KlRDMA, VROPEKernel, KlWDMA


class VROPETask(VecTask):

    def lower(self):
        sch = VecSchedule()
        self.job.loading_variable(self.search_vars(), self.vars_address)
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]
        t4 = self.tensor_out_list[0]

        t1_tile = t1.clone(name='t1_tile', shape=(1, *t1.shape[1:]))
        t2_tile = t2.clone(name='t2_tile', shape=(1, *t2.shape[1:]))
        t3_tile = t3.clone(name='t3_tile', shape=(1, *t3.shape[1:]))
        t4_tile = t4.clone(name='t4_tile', shape=(1, *t4.shape[1:]))

        t1_l2 = t1_tile.clone(name='t1_l2', loc=BufferType.L2, addr=0, core_map=ParallelDataMap(1, 1, [0]))
        t2_l2 = t2_tile.clone(name='t2_l2', loc=BufferType.L2, addr=L2.L2_GROUP_SIZE * 2)
        t3_l2 = t3_tile.clone(name='t3_l2', loc=BufferType.L2, addr=L2.L2_GROUP_SIZE * 4)
        t4_l2 = t4_tile.clone(name='t4_l2', loc=BufferType.L2, addr=L2.L2_GROUP_SIZE * 6)

        k_load_1 = KlRDMA('read_data1')
        k_load_1.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t1_l2)], {})
        k_load_1.set_sbarrier([1])
        self.job._fn(k_load_1)

        k_load_2 = KlRDMA('read_data2')
        k_load_2.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_l2)], {})
        k_load_2.set_wbarrier([1])
        k_load_2.set_sbarrier([2])
        self.job._fn(k_load_2)

        k_load_3 = KlRDMA('read_data3')
        k_load_3.construct([copy.deepcopy(t3_tile)], [copy.deepcopy(t3_l2)], {})
        k_load_3.set_wbarrier([2])
        k_load_3.set_sbarrier([3])
        self.job._fn(k_load_3)

        normal_ropeq = VROPEKernel('ropeq')
        normal_ropeq.construct([copy.deepcopy(t1_l2), copy.deepcopy(t2_l2), copy.deepcopy(t3_l2)], [copy.deepcopy(t4_l2)], {})
        normal_ropeq.set_wbarrier([3])
        normal_ropeq.set_sbarrier([4])

        if t1.shape[-2] >= 8:
            self.job._fn(normal_ropeq)
        else:
            ropeq = VROPEKernel('ropeq_c1')
            ropeq.construct([copy.deepcopy(t1_l2), copy.deepcopy(t2_l2), copy.deepcopy(t3_l2)], [copy.deepcopy(t4_l2)], {'split_n': True})
            ropeq.set_wbarrier([3])
            ropeq.set_sbarrier([4])

            with self.job._if(t1.shape[-3] * t1.shape[-2] * t1.shape[-1] >= 256):
                self.job._fn(ropeq)
            with self.job._else():
                self.job._fn(normal_ropeq)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t4_l2)], [copy.deepcopy(t4_tile)], {})
        k_store_data.set_wbarrier([4])
        k_store_data.set_sbarrier(self.sbarrier)
        self.job._fn(k_store_data)

        return self.job
