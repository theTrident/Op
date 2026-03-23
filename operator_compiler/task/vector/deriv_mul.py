from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.kernel import MulKernel
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel
import copy


class DerivMulTask(VecTask):

    def lower(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]

        t4 = self.tensor_out_list[0]
        t5 = self.tensor_out_list[1]

        tile_num, k_prime, M, K16 = t1.shape

        t1_tile = t1.clone(name='t1_tile', shape=(k_prime, M, K16))
        t2_tile = t2.clone(name='t2_tile', shape=(k_prime, M, K16))
        t3_tile = t3.clone(name='t3_tile', shape=(k_prime, M, K16))
        t4_tile = t4.clone(name='t4_tile', shape=(k_prime, M, K16))
        t5_tile = t5.clone(name='t5_tile', shape=(k_prime, M, K16))
        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        v_tensor_sz_per_core = k_prime * M * K16 // 4

        # single core
        t1_l2 = t1.clone(name='t1_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=0,
                         strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        t2_l2 = t2.clone(name='t2_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 2,
                         strides=[[v_tensor_sz_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        t3_l2 = t3.clone(name='t3_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 5,
                         strides=[[v_tensor_sz_per_core * t3.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        job = SHJob()

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([t1_tile], [(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([t3_tile], [(t3_l2.clone())], {})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        mul_cal_1 = MulKernel('mul_1')
        mul_cal_1.construct(
            [copy.deepcopy(t1_l2.clone(strides=None)), copy.deepcopy(t3_l2.clone(strides=None))], [copy.deepcopy(t2_l2.clone(strides=None))], {})
        mul_cal_1.set_wbarrier([2])
        mul_cal_1.set_sbarrier([3])
        job._fn(mul_cal_1)

        k_store_data1 = KlWDMA('store_data')
        k_store_data1.construct([copy.deepcopy(t2_l2.clone())], [copy.deepcopy(t4_tile)], {})
        k_store_data1.set_wbarrier([3])
        k_store_data1.set_sbarrier([4])
        job._fn(k_store_data1)

        in_load_data = KlRDMA('read_data_t3')
        in_load_data.construct([t2_tile], [(t2_l2.clone())], {})
        in_load_data.set_wbarrier([4])
        in_load_data.set_sbarrier([5])
        job._fn(in_load_data)

        t2_l2_bf16 = t5.clone(name='t2_l2_bf16',
                              shape=(k_prime, M, K16),
                              core_map=all_core_map,
                              loc=BufferType.L2,
                              addr=L2.L2_GROUP_SIZE * 5,
                              strides=[[v_tensor_sz_per_core * t5.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        mul_cal_2 = MulKernel('mul_2')
        mul_cal_2.construct(
            [copy.deepcopy(t1_l2.clone(strides=None)), copy.deepcopy(t2_l2.clone(strides=None))], [copy.deepcopy(t2_l2_bf16.clone(strides=None))], {})
        mul_cal_2.set_wbarrier([5])
        mul_cal_2.set_sbarrier([6])
        job._fn(mul_cal_2)

        k_store_data2 = KlWDMA('store_data')
        k_store_data2.construct([copy.deepcopy(t2_l2_bf16.clone())], [copy.deepcopy(t5_tile)], {})
        k_store_data2.set_wbarrier([6])
        k_store_data2.set_sbarrier([15])
        job._fn(k_store_data2)

        return job
