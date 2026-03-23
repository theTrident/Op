from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, ReduceSumKernel, SubKernel
import copy


class DerivLayerNormTask(VecTask):

    def backward(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]
        t4 = self.tensor_in_list[3]
        t5 = self.tensor_out_list[0]

        batch_size = t1.shape[1]
        m_var = t1.shape[2]

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        t1_tile = t1.clone(name='t1_tile', shape=(batch_size, m_var))
        t2_tile = t2.clone(name='t2_tile', shape=(batch_size, m_var))
        t3_tile = t3.clone(name='t3_tile', shape=(batch_size, m_var))
        t4_tile = t4.clone(name='t4_tile', shape=(batch_size, m_var))
        t5_tile = t5.clone(name='t5_tile', shape=(batch_size, m_var))
        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        v_tensor_sz_per_core = batch_size * m_var // 4

        # single core
        t1_l2 = t1.clone(name='t1_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=0,
                         strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        t2_l2 = t2.clone(name='t2_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE,
                         strides=[[v_tensor_sz_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        t3_l2 = t3.clone(name='t3_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 2,
                         strides=[[v_tensor_sz_per_core * t3.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        t4_l2 = t4.clone(name='t4_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 3,
                         strides=[[v_tensor_sz_per_core * t4.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        t5_l2 = t5.clone(name='t5_l2',
                         shape=(4, batch_size // 4, m_var),
                         core_map=all_core_map,
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 4,
                         strides=[[v_tensor_sz_per_core * t5.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        dx_normalized = t1.clone(name='dx_normalized',
                                 shape=(4, batch_size // 4, m_var),
                                 core_map=all_core_map,
                                 loc=BufferType.L2,
                                 addr=L2.L2_GROUP_SIZE * 5,
                                 strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        dx_normalized_redeucesum = t1.clone(name='dx_normalized_reducesum',
                                            shape=(4, batch_size // 4, 1),
                                            core_map=all_core_map,
                                            loc=BufferType.L2,
                                            addr=L2.L2_GROUP_SIZE * 6,
                                            strides=[[batch_size // 4 * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        dx_normalized_shape_l2 = t1.clone(name='dx_normalized_shape_l2',
                                          shape=(4, batch_size // 4, m_var),
                                          core_map=all_core_map,
                                          loc=BufferType.L2,
                                          addr=L2.L2_GROUP_SIZE * 7,
                                          strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t1_l2)], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_l2)], {})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t3')
        in_load_data.construct([copy.deepcopy(t3_tile)], [copy.deepcopy(t3_l2)], {})
        in_load_data.set_wbarrier([2])
        in_load_data.set_sbarrier([3])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t4')
        in_load_data.construct([copy.deepcopy(t4_tile)], [copy.deepcopy(t4_l2)], {})
        in_load_data.set_wbarrier([3])
        in_load_data.set_sbarrier([4])
        job._fn(in_load_data)

        mul_kernel = MulKernel("mul")
        mul_kernel.construct(
            [copy.deepcopy(t1_l2.clone(strides=None)), copy.deepcopy(t3_l2.clone(strides=None))], [copy.deepcopy(dx_normalized.clone(strides=None))],
            {})
        mul_kernel.set_wbarrier([4])
        mul_kernel.set_sbarrier([5])
        job._fn(mul_kernel)

        sub_kernelsum_kernel = ReduceSumKernel("reducesum")
        sub_kernelsum_kernel.construct([copy.deepcopy(dx_normalized.clone(strides=None))],
                                       [copy.deepcopy(dx_normalized_redeucesum.clone(strides=None))], {})
        sub_kernelsum_kernel.set_wbarrier([5])
        sub_kernelsum_kernel.set_sbarrier([6])
        job._fn(sub_kernelsum_kernel)

        sub_kernel = SubKernel("sub_1")
        sub_kernel.construct([copy.deepcopy(dx_normalized.clone(strides=None)),
                              copy.deepcopy(dx_normalized_redeucesum.clone(strides=None))], [copy.deepcopy(t3_l2.clone(strides=None))],
                             attrs={'broadcast': 'm_packed'})
        sub_kernel.set_wbarrier([6])
        sub_kernel.set_sbarrier([7])
        job._fn(sub_kernel)

        mul_kernel_scale2 = MulKernel("mul2")
        mul_kernel_scale2.construct([copy.deepcopy(dx_normalized.clone(strides=None)),
                                     copy.deepcopy(t2_l2.clone(strides=None))], [copy.deepcopy(dx_normalized_shape_l2.clone(strides=None))], {})
        mul_kernel_scale2.set_wbarrier([7])
        mul_kernel_scale2.set_sbarrier([8])
        job._fn(mul_kernel_scale2)

        sub_kernelsum_kernel = ReduceSumKernel("reducesum")
        sub_kernelsum_kernel.construct([copy.deepcopy(dx_normalized_shape_l2.clone(strides=None))],
                                       [copy.deepcopy(dx_normalized_redeucesum.clone(strides=None))], {})
        sub_kernelsum_kernel.set_wbarrier([8])
        sub_kernelsum_kernel.set_sbarrier([9])
        job._fn(sub_kernelsum_kernel)

        mul_kernel_t1_grad = MulKernel("mul_x_norm_sum")
        mul_kernel_t1_grad.construct([copy.deepcopy(t2_l2.clone(strides=None)),
                                      copy.deepcopy(dx_normalized_redeucesum.clone(strides=None))], [copy.deepcopy(t5_l2.clone(strides=None))],
                                     attrs={'broadcast': 'm_packed'})
        mul_kernel_t1_grad.set_wbarrier([9])
        mul_kernel_t1_grad.set_sbarrier([10])
        job._fn(mul_kernel_t1_grad)

        sub_kernel = SubKernel("sub_f")
        sub_kernel.construct(
            [copy.deepcopy(t3_l2.clone(strides=None)), copy.deepcopy(t5_l2.clone(strides=None))], [copy.deepcopy(dx_normalized.clone(strides=None))],
            attrs={})
        sub_kernel.set_wbarrier([10])
        sub_kernel.set_sbarrier([11])
        job._fn(sub_kernel)

        mul_kernel_t1_grad = MulKernel("mul_rstd")
        mul_kernel_t1_grad.construct([copy.deepcopy(dx_normalized.clone(strides=None)),
                                      copy.deepcopy(t4_l2.clone(strides=None))], [copy.deepcopy(t5_l2.clone(strides=None))], {})
        mul_kernel_t1_grad.set_wbarrier([11])
        mul_kernel_t1_grad.set_sbarrier([12])
        job._fn(mul_kernel_t1_grad)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t5_l2.clone())], [copy.deepcopy(t5_tile)], {})
        k_store_data.set_wbarrier([12])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)
        return job
