from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, SubKernel
import copy


class dSwitchTask(VecTask):

    def backward(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_out_list[0]
        t4 = self.tensor_out_list[1]

        batch_size = t1.shape[1]
        m_var = t1.shape[2]
        job = SHJob()
        # job.loading_variable([t1_addr_var, t2_addr_var, t3_addr_var], var_address)
        # job.scalar_wait(False,self.wbarrier)
        # v_m_per_core = job._var_init('m_per_core', SHType.int32, m_var // 4)
        v_m_per_core = m_var // 4
        # v_tensor_sz_per_core = job._var_init('tensor_size_per_core', SHType.int32, v_m_per_core * batch_size * t1.ele_bytes)
        # # breakpoint()
        # v_tensor_sz_per_core_bf16 = job._var_init('tensor_size_per_core_bf16', SHType.int32, v_m_per_core * m_var * 2)
        t1_tile = t1.clone(name='t1_tile', shape=(batch_size, m_var))
        t2_tile = t2.clone(name='t2_tile', shape=(batch_size, m_var))
        t3_tile = t3.clone(name='t3_tile', shape=(batch_size, m_var))
        t4_tile = t4.clone(name='t4_tile', shape=(batch_size, m_var))

        t1_l2 = t1.clone(name='t1_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                         loc=BufferType.L2,
                         strides=[[batch_size * v_m_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         addr=0)

        t2_l2 = t2.clone(name='t2_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                         loc=BufferType.L2,
                         strides=[[batch_size * v_m_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         addr=L2.L2_GROUP_SIZE)

        t3_l2 = t3.clone(name='t3_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                         loc=BufferType.L2,
                         strides=[[batch_size * v_m_per_core * t3.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         addr=L2.L2_GROUP_SIZE * 2)

        t4_l2 = t4.clone(name='t4_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                         loc=BufferType.L2,
                         strides=[[batch_size * v_m_per_core * t4.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         addr=L2.L2_GROUP_SIZE * 3)

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([t1_tile.clone()], [t1_l2], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([t2_tile], [t2_l2], {})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        mul_kernel = MulKernel("mul_1")
        mul_kernel.construct([copy.deepcopy(t1_l2.clone(strides=None)), copy.deepcopy(t2_l2.clone(strides=None))], [t3_l2.clone(strides=None)], {})
        mul_kernel.set_wbarrier([2])
        mul_kernel.set_sbarrier([3])
        job._fn(mul_kernel)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([t3_l2], [t3_tile], {})
        k_store_data.set_wbarrier([3])
        k_store_data.set_sbarrier([4])
        job._fn(k_store_data)

        mul_kernel = SubKernel("sub")
        mul_kernel.construct([t2_l2.clone(strides=None), t3_l2.clone(strides=None)], [t4_l2.clone(strides=None)], {})
        mul_kernel.set_wbarrier([4])
        mul_kernel.set_sbarrier([5])
        job._fn(mul_kernel)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([t4_l2], [t4_tile], {})
        k_store_data.set_wbarrier([5])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
