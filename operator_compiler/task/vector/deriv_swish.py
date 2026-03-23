from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, LutKernel, AddsKernel, KlDLT
import copy


class DerivSwishTask(VecTask):

    def lower(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]
        t4 = self.tensor_out_list[0]

        tile_num, k_prime, M, K16 = t1.shape
        job = SHJob()
        t1_tile = t1.clone(name='t1_tile', shape=(k_prime, M, K16))
        t2_tile = t2.clone(name='t2_tile', shape=(k_prime, M, K16))
        t3_tile = t3.clone(name='t3_tile', shape=(t3.shape[-1],))
        t4_tile = t4.clone(name='t4_tile', shape=(k_prime, M, K16))
        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])

        v_tensor_sz_per_core = k_prime * M * K16 // 4
        # 4 core

        t3_lut = t3_tile.clone(addr=0, loc=BufferType.LUT)
        t1_l2 = t1.clone(name='t1_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=0)
        t2_l2 = t2.clone(name='t2_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 3)
        t4_l2 = t4.clone(name='t4_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t4.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 5)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t3')
        in_load_data.construct([copy.deepcopy(t3_tile)], [copy.deepcopy(t3_lut.clone())], {"rdma_mode": "broadcast"})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        lut_kernel = LutKernel("lut")
        lut_kernel.construct([t2_l2.clone(strides=None)], [copy.deepcopy(t4_l2.clone(strides=None))], {})
        lut_kernel.set_wbarrier([2])
        lut_kernel.set_sbarrier([3])
        job._fn(lut_kernel)

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t1_l2.clone())], {})
        in_load_data.set_wbarrier([3])
        in_load_data.set_sbarrier([5])
        job._fn(in_load_data)

        fp32_bf16_muls_kernel = AddsKernel("fp32_bf16")
        fp32_bf16_muls_kernel.construct([t1_l2.clone(strides=None), t1_l2.clone(strides=None, scalar=0)], [t2_l2.clone(strides=None)], {})
        fp32_bf16_muls_kernel.set_wbarrier([5])
        fp32_bf16_muls_kernel.set_sbarrier([6])
        job._fn(fp32_bf16_muls_kernel)

        t1_l2_bf16 = t2_l2.clone(addr=0)
        mul_kernel = MulKernel("mul")
        mul_kernel.construct(
            [copy.deepcopy(t2_l2.clone(strides=None)), copy.deepcopy(t4_l2.clone(strides=None))], [copy.deepcopy(t1_l2_bf16.clone(strides=None))], {})
        mul_kernel.set_wbarrier([6])
        mul_kernel.set_sbarrier([8])
        job._fn(mul_kernel)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t1_l2_bf16.clone(shape=(k_prime, M, K16)))], [copy.deepcopy(t4_tile)], {})
        k_store_data.set_wbarrier([8])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job

    def lower_old(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_in_list[2]
        t4 = self.tensor_out_list[0]

        tile_num, k_prime, M, K16 = t1.shape
        job = SHJob()
        t1_tile = t1.clone(name='t1_tile', shape=(k_prime, M, K16))
        t2_tile = t2.clone(name='t2_tile', shape=(k_prime, M, K16))
        t3_tile = t3.clone(name='t3_tile', shape=(t3.shape[-1],))
        t4_tile = t4.clone(name='t4_tile', shape=(k_prime, M, K16))
        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])

        v_tensor_sz_per_core = k_prime * M * K16 // 4
        # 4 core

        t3_lut = t3_tile.clone(addr=0, loc=BufferType.LUT)
        t1_l2 = t1.clone(name='t1_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE)
        t2_l2 = t2.clone(name='t2_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 3)
        t4_l2 = t4.clone(name='t4_l2',
                         shape=(k_prime, M, K16),
                         core_map=all_core_map,
                         strides=[[v_tensor_sz_per_core * t4.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE * 5)

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t3')
        in_load_data.construct([copy.deepcopy(t3_tile)], [copy.deepcopy(t3_lut.clone())], {"rdma_mode": "broadcast"})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        lut_kernel = LutKernel("lut")
        lut_kernel.construct([t2_l2.clone(strides=None)], [copy.deepcopy(t4_l2.clone(strides=None))], {})
        lut_kernel.set_wbarrier([2])
        lut_kernel.set_sbarrier([3])
        job._fn(lut_kernel)

        DLT_DST_core_strides = [[2, M // 4, k_prime, 1], [1, k_prime * 2, 2, 0]]
        dlt_src_shape = (1, k_prime, M // 4, K16)
        dlt_dst_shape = (1, M // 4, k_prime, K16)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t2_l2.clone())], {})
        in_load_data.set_wbarrier([3])
        in_load_data.set_sbarrier([5])
        job._fn(in_load_data)

        trans_dlt = KlDLT("transpose_in_lut")
        trans_dlt.construct([copy.deepcopy(t4_l2.clone(shape=dlt_src_shape, strides=None))],
                            [copy.deepcopy(t1_l2.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))], {})
        trans_dlt.set_wbarrier([5])
        trans_dlt.set_sbarrier([6])
        job._fn(trans_dlt)

        trans_dlt = KlDLT("transpose_in_grad")
        trans_dlt.construct([copy.deepcopy(t2_l2.clone(shape=dlt_src_shape, strides=None))],
                            [copy.deepcopy(t4_l2.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))], {})
        trans_dlt.set_wbarrier([6])
        trans_dlt.set_sbarrier([7])
        job._fn(trans_dlt)

        mul_kernel = MulKernel("mul")
        mul_kernel.construct(
            [copy.deepcopy(t1_l2.clone(shape=(M, k_prime * K16), strides=None)),
             copy.deepcopy(t4_l2.clone(shape=(M, k_prime * K16), strides=None))], [copy.deepcopy(t2_l2.clone(strides=None))], {})
        mul_kernel.set_wbarrier([7])
        mul_kernel.set_sbarrier([8])
        job._fn(mul_kernel)

        trans_dlt = KlDLT("transpose_out")
        trans_dlt.construct([copy.deepcopy(t2_l2.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))],
                            [copy.deepcopy(t4_l2.clone(shape=dlt_src_shape, strides=None))], {})
        trans_dlt.set_wbarrier([8])
        trans_dlt.set_sbarrier([3])
        job._fn(trans_dlt)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t4_l2.clone(shape=(k_prime, M, K16)))], [copy.deepcopy(t4_tile)], {})
        k_store_data.set_wbarrier([3])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
