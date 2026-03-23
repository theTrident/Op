from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, LutKernel
import copy


class DerivGeluTask(VecTask):

    def backward(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]
        t4 = self.tensor_out_list[0]

        batch_size = t1.shape[1]
        m_var = t1.shape[2]
        job = SHJob()
        t1_tile = t1.clone(name='t1_tile', shape=(batch_size, m_var))
        t2_tile = t2.clone(name='t2_tile', shape=(batch_size, m_var))
        t3_tile = t3.clone(name='t3_tile', shape=(1280,))
        t4_tile = t4.clone(name='t4_tile', shape=(batch_size, m_var))

        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])

        # 4 core
        t1_l2 = t1.clone(name='t1_l2',
                         shape=(1, batch_size, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=0,
                         strides=[[batch_size * m_var * t1.ele_bytes // 4 / 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        t2_l2 = t2.clone(name='t2_l2',
                         shape=(1, batch_size, m_var),
                         core_map=all_core_map,
                         strides=[[batch_size * m_var * t2.ele_bytes // 4 / 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE)
        t3_lut = t3_tile.clone(addr=0, loc=BufferType.LUT)

        t4_l2 = t4.clone(
            name='t4_l2',
            shape=(1, batch_size, m_var),
            core_map=all_core_map,
            loc=BufferType.L2,
            addr=L2.L2_GROUP_SIZE * 3,
            strides=[[batch_size * m_var * t4.ele_bytes // 4 / 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
        )

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t3')
        in_load_data.construct([copy.deepcopy(t3_tile)], [copy.deepcopy(t3_lut.clone())], {"rdma_mode": "broadcast"})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        lut_kernel = LutKernel("lut")
        lut_kernel.construct([t1_l2.clone(strides=None)], [t4_l2.clone(strides=None)], {})
        lut_kernel.set_wbarrier([2])
        lut_kernel.set_sbarrier([3])
        job._fn(lut_kernel)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_l2.clone())], {})
        in_load_data.set_wbarrier([3])
        in_load_data.set_sbarrier([4])
        job._fn(in_load_data)

        mul_kernel = MulKernel("mul ")
        mul_kernel.construct(
            [copy.deepcopy(t2_l2.clone(strides=None)), copy.deepcopy(t4_l2.clone(strides=None))], [copy.deepcopy(t1_l2.clone(strides=None))], {})
        mul_kernel.set_wbarrier([4])
        mul_kernel.set_sbarrier([5])
        job._fn(mul_kernel)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t1_l2.clone())], [copy.deepcopy(t4_tile)], {})
        k_store_data.set_wbarrier([5])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
