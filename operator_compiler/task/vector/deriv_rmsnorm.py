from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, SHType, L2, SHJob, Var
from AGOPS.operator_compiler.kernel import KlTDMA, KlWDMA, KlRDMA, MulsKernel, MulKernel, ReduceSumKernel, SubKernel, KlDLT
import copy


class DerivRMSNormTask(VecTask):

    def lower(self):
        t1_grad = self.tensor_in_list[0]
        t2_hold = self.tensor_in_list[1]
        t2_x = self.tensor_in_list[2]
        t3_weight = self.tensor_in_list[3]
        t4_scalar = self.tensor_in_list[4]
        t5_drms_out = self.tensor_out_list[0]

        TILE_NUM, k1, m, k16 = t1_grad.shape
        src_input_shape = [k1, m, k16]
        src_input_mul_mn_shape = [m, k1 * k16]

        src_input_inv_rms_pad_shape = [1, m * 2, 1]
        src_input_inv_rms_shape = [4, m // 4, 1]

        src_pad_input_weight_shape = [k1, 1, k16 * 2]
        src_input_weight_shape = [k1, 1, k16]

        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        one_core_map = ParallelDataMap(0, 4, [0])
        all_strides = [[k1 * m * k16 * t1_grad.ele_bytes // 4 // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        all_strides_m2 = [[m * k16 * t1_grad.ele_bytes // 4 // 128, 4, k1, 1], [1, L2.L2_SIZE // 128, m * k16 * t1_grad.ele_bytes // 4 // 128, 0]]
        weight_all_strides = [[k1 * k16 * 2 * t3_weight.ele_bytes // 4 // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
        inv_rms_all_strides = [[2 * m * t4_scalar.ele_bytes // 128, 1, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]

        t1_l2 = t1_grad.clone(name='t1_l2', shape=src_input_shape, core_map=all_core_map, loc=BufferType.L2, addr=0, strides=all_strides)
        t3_weight_l2 = t3_weight.clone(name="t3_weight_l2",
                                       shape=src_pad_input_weight_shape,
                                       core_map=all_core_map,
                                       loc=BufferType.L2,
                                       addr=L2.L2_GROUP_SIZE * 1,
                                       strides=weight_all_strides)
        t2_x_l2 = t2_x.clone(name='t2_x_l2',
                             shape=src_input_shape,
                             core_map=all_core_map,
                             loc=BufferType.L2,
                             addr=L2.L2_GROUP_SIZE * 3,
                             strides=all_strides)
        t4_inv_rms_l2 = t4_scalar.clone(name="t4_inv_rms",
                                        shape=src_input_inv_rms_pad_shape,
                                        core_map=one_core_map,
                                        loc=BufferType.L2,
                                        addr=L2.L2_GROUP_SIZE * 4,
                                        strides=inv_rms_all_strides)

        t5_tile_out = t5_drms_out.clone(name="t5_tile_out", shape=src_input_shape)
        t1_weight_mul = t1_grad.clone(name='t1_weight_mul',
                                      shape=src_input_shape,
                                      core_map=all_core_map,
                                      loc=BufferType.L2,
                                      addr=L2.L2_GROUP_SIZE * 2,
                                      strides=all_strides)

        lid = Var('lid', SHType.int32)
        job = SHJob()
        job.set_inter_barrier_semaphore(7, TILE_NUM - 1)
        job.set_inter_barrier_semaphore(6, TILE_NUM - 1)

        job.scalar_wait(False, self.wbarrier)
        in_load_data = KlRDMA('read_data_grad')
        in_load_data.construct([copy.deepcopy(t1_grad.clone(shape=src_input_shape))], [copy.deepcopy(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_weight')
        in_load_data.construct([copy.deepcopy(t3_weight.clone(shape=src_pad_input_weight_shape))], [copy.deepcopy(t3_weight_l2.clone())], {})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        mul_kernel_t1_weight = MulKernel("grad_weight_part1")
        mul_kernel_t1_weight.construct(
            [copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None)),
             copy.deepcopy(t3_weight_l2.clone(shape=(1, 1, k16 * 2), strides=None))],
            [copy.deepcopy(t1_weight_mul.clone(shape=(1, m, k16), strides=None))],
            attrs={'broadcast': 'n'})
        mul_kernel_t1_weight.set_wbarrier([2])
        mul_kernel_t1_weight.set_sbarrier([3])
        job._fn(mul_kernel_t1_weight)

        mul_kernel_t1_weight = MulKernel("grad_weight_part2")
        mul_kernel_t1_weight.construct([
            copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None, addr=m * k16 * 4)),
            copy.deepcopy(t3_weight_l2.clone(shape=(1, 1, k16 * 2), strides=None, addr=k16 * 2 * 4 + L2.L2_GROUP_SIZE))
        ], [copy.deepcopy(t1_weight_mul.clone(shape=(1, m, k16), strides=None, addr=m * k16 * 4 + L2.L2_GROUP_SIZE * 2))],
                                       attrs={'broadcast': 'n'})
        mul_kernel_t1_weight.set_wbarrier([3])
        mul_kernel_t1_weight.set_sbarrier([4])
        job._fn(mul_kernel_t1_weight)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t2_x.clone(shape=src_input_shape))], [copy.deepcopy(t2_x_l2.clone())], {})
        in_load_data.set_wbarrier([4])
        in_load_data.set_sbarrier([5])
        job._fn(in_load_data)

        mul_kernel_dxnorm_xnorm = MulKernel("mul_dxnorm_xnorm")
        mul_kernel_dxnorm_xnorm.construct(
            [copy.deepcopy(t2_x_l2.clone(strides=None)), copy.deepcopy(t1_weight_mul.clone(strides=None))],
            [copy.deepcopy(t1_l2.clone(strides=None))], {})
        mul_kernel_dxnorm_xnorm.set_wbarrier([5])
        mul_kernel_dxnorm_xnorm.set_sbarrier([6])
        job._fn(mul_kernel_dxnorm_xnorm)

        resuce_sum_1_l2 = t1_l2.clone(name='resuce_sum_1_l2', shape=(k1, m, 1), addr=L2.L2_GROUP_SIZE * 7)
        sum_kernel = ReduceSumKernel("reducesum_1")
        sum_kernel.construct([copy.deepcopy(t1_l2.clone(shape=(k1 * m, k16), strides=None))],
                             [copy.deepcopy(resuce_sum_1_l2.clone(shape=(k1 * m, 1), strides=None))], {})
        sum_kernel.set_wbarrier([6])
        sum_kernel.set_sbarrier([7])
        job._fn(sum_kernel)

        job.scalar_wait(False, [7])
        job.set_scalar_addr_id(6)
        job.scalar_set_inter_barrier([6])
        job.scalar_wait(True, [6])
        job.scalar_set([7])

        max_addr = L2.L2_GROUP_SIZE * 5 + lid * k1 * m // 4 * 4
        noc_strides = [[16, 4, 1, 1], [1, 2048, 0, 0]]
        #noc_write
        dst_noc = t1_l2.clone(name="noc_reducesum", shape=(k1, m), loc=BufferType.NOC_L2, inter_addr_id=6, addr=max_addr)
        k_w_one_kernel = KlWDMA("reducesum_noc")
        k_w_one_kernel.construct([copy.deepcopy(resuce_sum_1_l2.clone(strides=noc_strides))], [copy.deepcopy(dst_noc.clone(strides=noc_strides))], {})
        k_w_one_kernel.set_wbarrier([7])
        k_w_one_kernel.set_sbarrier([8])
        k_w_one_kernel.set_head_addr_id(6)
        k_w_one_kernel.set_inter_sbarrier([7])
        job._fn(k_w_one_kernel)
        job.scalar_wait(True, [7])

        DLT_broad_kernl = KlDLT("dlt_all_tile_data")
        DLT_broad_kernl.construct([copy.deepcopy(resuce_sum_1_l2.clone(shape=(2, m, 1), strides=None))],
                                  [copy.deepcopy(dst_noc.clone(shape=(2, m, 1), loc=BufferType.L2, strides=None))], {})
        DLT_broad_kernl.set_wbarrier([8])
        DLT_broad_kernl.set_sbarrier([9])
        job._fn(DLT_broad_kernl)
        dst_noc_l2 = dst_noc.clone(loc=BufferType.L2, addr=L2.L2_GROUP_SIZE * 5)
        #4 core reduce
        reduce_sum_kernel = ReduceSumKernel("reducesum_1_256")
        reduce_sum_kernel.construct([copy.deepcopy(dst_noc_l2.clone(shape=(TILE_NUM * k1, m), strides=None))],
                                    [copy.deepcopy(resuce_sum_1_l2.clone(shape=(1, m), strides=None))],
                                    attrs={'axis': -2})
        reduce_sum_kernel.set_wbarrier([9])
        reduce_sum_kernel.set_sbarrier([10])
        job._fn(reduce_sum_kernel)

        #4 core to one core
        # resuce_sum_1_l2
        dst_addrs = 1
        src_core_map_1 = ParallelDataMap(0, 1, [1])
        src_core_map_2 = ParallelDataMap(0, 1, [2])
        src_core_map_3 = ParallelDataMap(0, 1, [3])
        dst_core_map = ParallelDataMap(0, 1, [0])
        src_shape = (1, m)
        # breakpoint()
        # src_shape[core_axis] = 1
        move_1_tama_kernel = KlTDMA("move_1")
        move_1_tama_kernel.construct(
            [copy.deepcopy(resuce_sum_1_l2.clone(shape=(1, m), strides=None, core_map=src_core_map_1))],
            [copy.deepcopy(resuce_sum_1_l2.clone(addr=L2.L2_GROUP_SIZE * 7 + m * 4, shape=(1, m), core_map=dst_core_map, strides=None))], {})
        move_1_tama_kernel.set_wbarrier([10])
        move_1_tama_kernel.set_sbarrier([8])
        job._fn(move_1_tama_kernel)
        move_2_tdma_kernel = KlTDMA("move_2")
        move_2_tdma_kernel.construct(
            [copy.deepcopy(resuce_sum_1_l2.clone(shape=(1, m), strides=None, core_map=src_core_map_2))],
            [copy.deepcopy(resuce_sum_1_l2.clone(addr=L2.L2_GROUP_SIZE * 7 + m * 4 * 2, shape=(1, m), core_map=dst_core_map, strides=None))], {})
        move_2_tdma_kernel.set_wbarrier([8])
        move_2_tdma_kernel.set_sbarrier([7])
        job._fn(move_2_tdma_kernel)
        move_3_tdma_kernel = KlTDMA("move_3")
        move_3_tdma_kernel.construct(
            [copy.deepcopy(resuce_sum_1_l2.clone(shape=(1, m), strides=None, core_map=src_core_map_3))],
            [copy.deepcopy(resuce_sum_1_l2.clone(addr=L2.L2_GROUP_SIZE * 7 + m * 4 * 3, shape=(1, m), core_map=dst_core_map, strides=None))], {})
        move_3_tdma_kernel.set_wbarrier([7])
        move_3_tdma_kernel.set_sbarrier([6])
        job._fn(move_3_tdma_kernel)

        reduce_sum_all_l2 = resuce_sum_1_l2.clone(addr=L2.L2_GROUP_SIZE * 6, shape=(1, m))
        #one core reduce

        reduce_sum_kernel = ReduceSumKernel("reducesum_4_256")
        reduce_sum_kernel.construct([copy.deepcopy(resuce_sum_1_l2.clone(shape=(4, m), strides=None, core_map=ParallelDataMap(0, 1, [0])))],
                                    [copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), strides=None))],
                                    attrs={'axis': -2})
        reduce_sum_kernel.set_wbarrier([6])
        reduce_sum_kernel.set_sbarrier([7])
        job._fn(reduce_sum_kernel)

        #one core to 4 core
        move_1_tama_kernel = KlTDMA("move_0_1")
        move_1_tama_kernel.construct([copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), core_map=src_core_map_1, strides=None))], {})
        move_1_tama_kernel.set_wbarrier([7])
        move_1_tama_kernel.set_sbarrier([8])
        job._fn(move_1_tama_kernel)
        move_2_tdma_kernel = KlTDMA("move_0_2")
        move_2_tdma_kernel.construct([copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), core_map=src_core_map_2, strides=None))], {})
        move_2_tdma_kernel.set_wbarrier([8])
        move_2_tdma_kernel.set_sbarrier([9])
        job._fn(move_2_tdma_kernel)
        move_3_tdma_kernel = KlTDMA("move_0_3")
        move_3_tdma_kernel.construct([copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reduce_sum_all_l2.clone(shape=(1, m), core_map=src_core_map_3, strides=None))], {})
        move_3_tdma_kernel.set_wbarrier([9])
        move_3_tdma_kernel.set_sbarrier([7])
        job._fn(move_3_tdma_kernel)

        #drms * x_norm =[rduce_sum_all_l2,t2_xl2]
        mul_kernel_rms_xnorm = MulKernel("rms_x_norm_part1")
        mul_kernel_rms_xnorm.construct(
            [copy.deepcopy(t2_x_l2.clone(shape=(1, m, k16), strides=None)),
             copy.deepcopy(reduce_sum_all_l2.clone(shape=(m, 1), strides=None))], [copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None))],
            attrs={'broadcast': 'm_packed'})
        mul_kernel_rms_xnorm.set_wbarrier([7])
        mul_kernel_rms_xnorm.set_sbarrier([6])
        job._fn(mul_kernel_rms_xnorm)

        mul_kernel_rms_xnorm_2 = MulKernel("rms_x_norm_part2")
        mul_kernel_rms_xnorm_2.construct([
            copy.deepcopy(t2_x_l2.clone(shape=(1, m, k16), strides=None, addr=L2.L2_GROUP_SIZE * 3 + m * k16 * 4)),
            copy.deepcopy(reduce_sum_all_l2.clone(shape=(m, 1), strides=None))
        ], [copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None, addr=m * k16 * 4))],
                                         attrs={'broadcast': 'm_packed'})
        mul_kernel_rms_xnorm_2.set_wbarrier([6])
        mul_kernel_rms_xnorm_2.set_sbarrier([7])
        job._fn(mul_kernel_rms_xnorm_2)

        scalar = t2_x_l2.clone(scalar=1 / (TILE_NUM * k1 * k16))
        sub_2_muls_kernel = MulsKernel("m_muls")
        sub_2_muls_kernel.construct([t1_l2.clone(strides=None, shape=src_input_shape), scalar.clone(strides=None)], [t2_x_l2.clone(strides=None)], {})
        sub_2_muls_kernel.set_wbarrier([7])
        sub_2_muls_kernel.set_sbarrier([8])
        job._fn(sub_2_muls_kernel)

        sub_result_kernel = SubKernel("sub_result")
        sub_result_kernel.construct([t1_weight_mul.clone(strides=None, shape=src_input_shape),
                                     t2_x_l2.clone(shape=src_input_shape, strides=None)], [t1_l2.clone(strides=None)], {})
        sub_result_kernel.set_wbarrier([8])
        sub_result_kernel.set_sbarrier([9])
        job._fn(sub_result_kernel)

        in_load_data_inv_rms = KlRDMA('read_data_inv_rms')
        in_load_data_inv_rms.construct([copy.deepcopy(t4_scalar.clone(shape=src_input_inv_rms_pad_shape))], [copy.deepcopy(t4_inv_rms_l2.clone())],
                                       {})
        in_load_data_inv_rms.set_wbarrier([9])
        in_load_data_inv_rms.set_sbarrier([8])
        job._fn(in_load_data_inv_rms)

        move_1_inv_rms_tama_kernel = KlTDMA("move_0_1_inv_rms")
        move_1_inv_rms_tama_kernel.construct([copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), strides=None, core_map=dst_core_map))],
                                             [copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), core_map=src_core_map_1, strides=None))], {})
        move_1_inv_rms_tama_kernel.set_wbarrier([8])
        move_1_inv_rms_tama_kernel.set_sbarrier([9])
        job._fn(move_1_inv_rms_tama_kernel)
        move_2_inv_rms_tdma_kernel = KlTDMA("move_0_2_inv_rms")
        move_2_inv_rms_tdma_kernel.construct([copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), strides=None, core_map=dst_core_map))],
                                             [copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), core_map=src_core_map_2, strides=None))], {})
        move_2_inv_rms_tdma_kernel.set_wbarrier([9])
        move_2_inv_rms_tdma_kernel.set_sbarrier([10])
        job._fn(move_2_inv_rms_tdma_kernel)
        move_3_inv_rmstdma_kernel = KlTDMA("move_0_3_inv_rms")
        move_3_inv_rmstdma_kernel.construct([copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), strides=None, core_map=dst_core_map))],
                                            [copy.deepcopy(t4_inv_rms_l2.clone(shape=(1, m * 2), core_map=src_core_map_3, strides=None))], {})
        move_3_inv_rmstdma_kernel.set_wbarrier([10])
        move_3_inv_rmstdma_kernel.set_sbarrier([9])
        job._fn(move_3_inv_rmstdma_kernel)

        dlt_inv_rms_src_shape = (1, m * 2, 1)
        dlt_inv_rms_dst_shape = (1, m, 1)
        dlt_inv_rms_strides = [[4 * 16 // 16, 256, 1, 1], [1, 32 * 4 // 16, 0, 0]]
        # inv_rms_4_strides = ParallelDataMap(0,)
        inv_rms_dlt_kernel = KlDLT("inv_rms_dlt")
        inv_rms_dlt_kernel.construct([copy.deepcopy(t4_inv_rms_l2.clone(shape=dlt_inv_rms_src_shape, strides=dlt_inv_rms_strides))],
                                     [copy.deepcopy(t1_weight_mul.clone(shape=dlt_inv_rms_src_shape, strides=None))], {})
        inv_rms_dlt_kernel.set_wbarrier([9])
        inv_rms_dlt_kernel.set_sbarrier([8])
        job._fn(inv_rms_dlt_kernel)

        mul_kernel_t1_weight = MulKernel("grad_weight_part1")
        mul_kernel_t1_weight.construct(
            [copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None)),
             copy.deepcopy(t1_weight_mul.clone(shape=(m, 1), strides=None))], [copy.deepcopy(t2_x_l2.clone(shape=(1, m, k16), strides=None))],
            attrs={'broadcast': 'm_packed'})
        mul_kernel_t1_weight.set_wbarrier([8])
        mul_kernel_t1_weight.set_sbarrier([7])
        job._fn(mul_kernel_t1_weight)

        mul_kernel_t1_weight = MulKernel("grad_weight_part2")
        mul_kernel_t1_weight.construct([
            copy.deepcopy(t1_l2.clone(shape=(1, m, k16), strides=None, addr=m * k16 * 4)),
            copy.deepcopy(t1_weight_mul.clone(shape=(m, 1), strides=None))
        ], [copy.deepcopy(t2_x_l2.clone(shape=(1, m, k16), strides=None, addr=m * k16 * 4 + L2.L2_GROUP_SIZE * 3))],
                                       attrs={'broadcast': 'm_packed'})
        mul_kernel_t1_weight.set_wbarrier([7])
        mul_kernel_t1_weight.set_sbarrier([6])
        job._fn(mul_kernel_t1_weight)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t2_x_l2.clone(shape=(k1, m, k16)))], [copy.deepcopy(t5_tile_out.clone())], {})
        k_store_data.set_wbarrier([6])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        # k_store_data = KlWDMA('store_data')
        # k_store_data.construct([copy.deepcopy(reduce_sum_all_l2.clone(shape=(4,m),strides=[[m*t1_grad.ele_bytes//128,4,0,0],[1, L2.L2_SIZE // 128,0,0]]))], [copy.deepcopy(t6_tile.clone())],{})
        # # k_store_data.construct([copy.deepcopy(reduce_sum_all_l2.clone(shape=(1,m),strides=None))], [copy.deepcopy(t6_tile.clone())],{})
        # k_store_data.set_wbarrier([11])
        # k_store_data.set_sbarrier([15])
        # job._fn(k_store_data)

        job.scalar_wait(False, [15])
        job.set_inter_barrier_semaphore(7, 1)
        job.set_inter_barrier_semaphore(6, 1)

        job.scalar_set(self.sbarrier)
        return job
