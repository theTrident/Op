from AGOPS.utility import SHJob, L2, BufferType, ParallelDataMap
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, AddsKernel

from AGOPS.operator_compiler.task.vector.vvv_task_old import VVVTaskOld


class DerivAddTask(VVVTaskOld):

    def lower(self):
        # self.tile_split()
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_out_list[0]
        t3 = self.tensor_out_list[1]

        shape1 = t1.shape[1]
        shape2 = t1.shape[2]
        shape3 = t1.shape[3]

        t1_tile = t1.clone(name='t1_tile', shape=(shape1, shape2, shape3))
        t2_tile = t2.clone(name='t2_tile', shape=(shape1, shape2, shape3))
        t3_tile = t3.clone(name='t3_tile', shape=(shape1, shape2, shape3))

        t1_l2 = t1.clone(name='t1_l2', shape=(shape1, shape2, shape3), core_map=ParallelDataMap(0, 1, [0]), loc=BufferType.L2, addr=0, strides=None)

        job = SHJob()

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([t1_tile], [(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        k_store_data = KlWDMA('store_data_t2')
        k_store_data.construct([t1_l2.clone()], [t2_tile], {})
        k_store_data.set_wbarrier([1])
        k_store_data.set_sbarrier([2])
        job._fn(k_store_data)

        t1_l2_fp32 = t1_l2.clone(addr=L2.L2_GROUP_SIZE * 4, dtype=t3.dtype)

        bf16_fp32_muls_kernel = AddsKernel("bf16_fp32")
        bf16_fp32_muls_kernel.construct([t1_l2.clone(strides=None), t1_l2.clone(strides=None, scalar=0)], [t1_l2_fp32.clone(strides=None)], {})
        bf16_fp32_muls_kernel.set_wbarrier([2])
        bf16_fp32_muls_kernel.set_sbarrier([3])
        job._fn(bf16_fp32_muls_kernel)

        k_store_data = KlWDMA('store_data_t3')
        k_store_data.construct([t1_l2_fp32.clone()], [t3_tile], {})
        k_store_data.set_wbarrier([3])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
