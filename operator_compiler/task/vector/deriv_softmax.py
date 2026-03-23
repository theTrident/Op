from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, L2, SHJob
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, ReduceSumKernel, SubKernel, KlDLT
import copy


class DerivSoftmaxTask(VecTask):

    def lower(self):
        t1_grad = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_out_list[0]
        TILE_NUM, k1, m, k16 = t1_grad.shape
        src_input_shape = [1, k1, m, k16]
        src_input_mul_mn_shape = [m, k1 * k16]
        dlt_src_shape = [1, k1, m // 4, k16]
        dlt_dst_shape = [1, m // 4, k1, k16]

        DLT_DST_core_strides = [[2, m // 4, k1, 1], [1, k1 * 2, 2, 0]]
        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        one_core_map = ParallelDataMap(0, 4, [0])
        all_strides = [[m * k16 * t1_grad.ele_bytes // 4 // 128, 4, k1, 1], [1, L2.L2_SIZE // 128, m * k16 * t1_grad.ele_bytes // 4 // 128, 0]]

        t1_l2 = t1_grad.clone(name='t1_l2', shape=src_input_shape, core_map=all_core_map, loc=BufferType.L2, addr=0, strides=all_strides)
        t1_l2_trans = t1_l2.clone(name='t1_l2_trans', addr=L2.L2_GROUP_SIZE)

        t2_x_l2 = t2.clone(name='t2_x_l2',
                           shape=src_input_shape,
                           core_map=all_core_map,
                           loc=BufferType.L2,
                           addr=L2.L2_GROUP_SIZE * 2,
                           strides=all_strides)
        t2_x_l2_trans = t2_x_l2.clone(name='t1_l2_trans', addr=L2.L2_GROUP_SIZE * 3)
        job = SHJob()
        t3_tile = t3.clone(name='t3_tile', shape=src_input_shape)

        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([copy.deepcopy(t1_grad.clone(shape=src_input_shape))], [copy.deepcopy(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        trans_dlt = KlDLT("transpose_in_grad")
        trans_dlt.construct([copy.deepcopy(t1_l2.clone(shape=dlt_src_shape, strides=None))],
                            [copy.deepcopy(t1_l2_trans.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))], {})
        trans_dlt.set_wbarrier([1])
        trans_dlt.set_sbarrier([2])
        job._fn(trans_dlt)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([copy.deepcopy(t2.clone(shape=src_input_shape))], [copy.deepcopy(t2_x_l2.clone())], {})
        in_load_data.set_wbarrier([2])
        in_load_data.set_sbarrier([3])
        job._fn(in_load_data)

        trans_dlt = KlDLT("transpose_in_x")
        trans_dlt.construct([copy.deepcopy(t2_x_l2.clone(shape=dlt_src_shape, strides=None))],
                            [copy.deepcopy(t2_x_l2_trans.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))], {})
        trans_dlt.set_wbarrier([3])
        trans_dlt.set_sbarrier([4])
        job._fn(trans_dlt)

        mul_kernel = MulKernel("mul")
        mul_kernel.construct([
            copy.deepcopy(t2_x_l2_trans.clone(shape=src_input_mul_mn_shape, strides=None)),
            copy.deepcopy(t1_l2_trans.clone(shape=src_input_mul_mn_shape, strides=None))
        ], [copy.deepcopy(t1_l2.clone(shape=src_input_mul_mn_shape, strides=None))], {})
        mul_kernel.set_wbarrier([4])
        mul_kernel.set_sbarrier([5])
        job._fn(mul_kernel)

        resuce_sum_l2 = t1_l2.clone(name='resuce_sum_l2', shape=(m, 1), addr=L2.L2_GROUP_SIZE * 7)
        tt = t1_l2.clone(shape=src_input_mul_mn_shape, strides=None)
        tt.core_map.axis = 0

        sum_kernel = ReduceSumKernel("reducesum")
        sum_kernel.construct([copy.deepcopy(tt)], [copy.deepcopy(resuce_sum_l2.clone(shape=(m, 1), strides=None))], {})
        sum_kernel.set_wbarrier([5])
        sum_kernel.set_sbarrier([6])
        job._fn(sum_kernel)

        t2_x_l2_trans.core_map.axis = 0
        t2_x_l2.core_map.axis = 0
        mul_kernel = MulKernel("mul_2")
        mul_kernel.construct([
            copy.deepcopy(t2_x_l2_trans.clone(shape=src_input_mul_mn_shape, strides=None)),
            copy.deepcopy(resuce_sum_l2.clone(shape=(m, 1), strides=None))
        ], [copy.deepcopy(t2_x_l2.clone(shape=src_input_mul_mn_shape, strides=None))],
                             attrs={'broadcast': 'm_packed'})
        mul_kernel.set_wbarrier([6])
        mul_kernel.set_sbarrier([7])
        job._fn(mul_kernel)
        t2_x_l2_trans.core_map.axis = 1
        t2_x_l2.core_map.axis = 1

        tt.core_map.axis = 1

        sub_kernel = SubKernel("sub")
        sub_kernel.construct(
            [copy.deepcopy(t1_l2.clone(strides=None)), copy.deepcopy(t2_x_l2.clone(strides=None))], [copy.deepcopy(t1_l2_trans.clone(strides=None))],
            {})
        sub_kernel.set_wbarrier([7])
        sub_kernel.set_sbarrier([8])
        job._fn(sub_kernel)

        # strides =[[ m * k16 *k1* t1_grad.ele_bytes // 4 // 128, 4, 1, 1], [1, L2.L2_SIZE // 128,0,0]]
        # k_store_data = KlWDMA('store_data')
        # k_store_data.construct([copy.deepcopy(t1_l2_trans.clone(shape=(m,k1,k16),strides=strides))], [copy.deepcopy(t3_tile)], {})
        # k_store_data.set_wbarrier([8])
        # k_store_data.set_sbarrier([15])
        # job._fn(k_store_data)

        # return job

        trans_dlt = KlDLT("transpose_out")
        trans_dlt.construct([copy.deepcopy(t1_l2_trans.clone(shape=dlt_dst_shape, strides=DLT_DST_core_strides))],
                            [copy.deepcopy(t1_l2.clone(shape=dlt_src_shape, strides=None))], {})
        trans_dlt.set_wbarrier([8])
        trans_dlt.set_sbarrier([9])
        job._fn(trans_dlt)

        k_store_data = KlWDMA('store_data')
        k_store_data.construct([copy.deepcopy(t1_l2.clone(shape=src_input_shape))], [copy.deepcopy(t3_tile)], {})
        k_store_data.set_wbarrier([9])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
