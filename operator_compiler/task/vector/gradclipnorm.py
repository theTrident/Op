from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, SHType, L2, SHJob, Var, AddrGenerator, EngineName
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, RsqrtKernel, ReduceSumKernel, KlDLT, KlTDMA, MulsKernel, AddsKernel, SyncKernel
import copy


class GradClipNormTask(VecTask):

    def lower(self):
        grad = self.tensor_in_list[0]
        weight_size = self.tensor_in_list[1]
        clipnorm_out = self.tensor_out_list[0]
        all_core_map = ParallelDataMap(0, 4, [i for i in range(4)])
        TILE_NUM, all_block_weight_size = grad.shape
        DMA_FP32_UNIT = 32

        K16 = 16
        if TILE_NUM == 32:
            SHAPE_N = 4096
        else:
            SHAPE_N = 512
        m = 64

        weight_size_num = TILE_NUM * all_block_weight_size // (m * SHAPE_N)
        k_P = all_block_weight_size // weight_size_num // K16 // m

        grad_shape = (k_P * m, K16)
        grad_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [weight_size_num, 1],
                                      [all_block_weight_size // weight_size_num * self.tensor_in_list[0].ele_bytes, 0])
        clipnorm_out_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, [weight_size_num, 1],
                                              [all_block_weight_size // weight_size_num * self.tensor_out_list[0].ele_bytes, 0])

        lid = Var('lid', SHType.int32)
        clip_coef = Var('clip_coef', SHType.fp32)
        L2_group_size_7 = 0xf0438000
        base_g6_offset = 0xf0430000
        job = SHJob()
        job.enable_float()
        code = "float norm_per_layer =0;\n"
        code += f"int32_t norm_addr = {base_g6_offset};\n"
        job._fn(code)
        job.set_inter_barrier_semaphore(7, TILE_NUM - 1)
        job.set_inter_barrier_semaphore(6, TILE_NUM - 1)
        job.scalar_wait(True, self.wbarrier)
        job.scalar_set([11])
        job.set_addr_generator(grad_addr_gen)
        job.set_addr_generator(clipnorm_out_addr_gen)
        grad_tile = grad.clone(name='grad_tile', shape=grad_shape, addr=0, addr_generator=grad_addr_gen, core_map=all_core_map)
        grad_out_tile = clipnorm_out.clone(name='grad_out_tile',
                                           shape=grad_shape,
                                           addr=0,
                                           addr_generator=clipnorm_out_addr_gen,
                                           core_map=all_core_map)
        v_tensor_sz_per_core = k_P * m * K16 // 4

        grad_l2_ori = grad_tile.clone(name='grad_l2',
                                      shape=grad_shape,
                                      core_map=all_core_map,
                                      addr_generator=None,
                                      loc=BufferType.L2,
                                      addr=0,
                                      strides=[[v_tensor_sz_per_core * grad_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        tilling_i = Var('tilling_i', dtype=SHType.int32)

        with job._for(tilling_i, 0, tilling_i < weight_size_num, 1):
            in_load_data = KlRDMA('read_data_grad')
            in_load_data.construct([copy.deepcopy(grad_tile)], [copy.deepcopy(grad_l2_ori.clone())], {})
            in_load_data.set_wbarrier([11])
            in_load_data.set_sbarrier([1])
            job._fn(in_load_data)

            grad_l2 = grad_l2_ori.clone(name='grad_l2_scale', addr=L2.L2_GROUP_SIZE * 3)
            scale = grad_l2_ori.clone(scalar=1 / self.attrs['scale'])

            grad_l2_muls_kernel = MulsKernel('grad_l2_scale')
            grad_l2_muls_kernel.construct([copy.deepcopy(grad_l2_ori.clone(strides=None)), scale], [copy.deepcopy(grad_l2.clone(strides=None))], {})
            grad_l2_muls_kernel.set_wbarrier([1])
            grad_l2_muls_kernel.set_sbarrier([3])
            job._fn(grad_l2_muls_kernel)

            grad_mul_grad = grad_l2.clone('grad_mul_grad_l2', addr=L2.L2_GROUP_SIZE * 2)
            mul_grad_grad_kernel = MulKernel("grad_mul_grad")
            mul_grad_grad_kernel.construct(
                [copy.deepcopy(grad_l2.clone(strides=None)), copy.deepcopy(grad_l2.clone(strides=None))],
                [copy.deepcopy(grad_mul_grad.clone(strides=None))], {})
            mul_grad_grad_kernel.set_wbarrier([3])
            mul_grad_grad_kernel.set_sbarrier([2])
            job._fn(mul_grad_grad_kernel)

            reducesum_grad_l2 = grad_mul_grad.clone(name='reduce_sum_grad_l2', shape=(k_P * m, 1), addr=L2.L2_GROUP_SIZE * 7)
            reducesum_kernel_col = ReduceSumKernel("reducesum_grad_col")
            reducesum_kernel_col.construct([copy.deepcopy(grad_mul_grad.clone(shape=(k_P * m, K16), strides=None))],
                                           [copy.deepcopy(reducesum_grad_l2.clone(strides=None))], {})
            reducesum_kernel_col.set_wbarrier([2])
            reducesum_kernel_col.set_sbarrier([7])
            job._fn(reducesum_kernel_col)

            #noc reducesum for all tile
            job.scalar_wait(False, [7])
            job.set_scalar_addr_id(6)
            job.scalar_set_inter_barrier([6])
            job.scalar_wait(True, [6])
            job.scalar_set([7])

            max_addr = L2.L2_GROUP_SIZE * 5 + lid * k_P * m // 4 * 4
            # noc_strides=[[16,4,1,1],[1,2048,0,0]]
            noc_strides = [[k_P * m // 4 * grad_l2.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
            #noc_write
            dst_noc = reducesum_grad_l2.clone(name="noc_reducesum", shape=(1, k_P * m), loc=BufferType.NOC_L2, inter_addr_id=6, addr=max_addr)
            k_w_one_kernel = KlWDMA("reducesum_noc")
            k_w_one_kernel.construct([copy.deepcopy(reducesum_grad_l2.clone(strides=noc_strides))],
                                     [copy.deepcopy(dst_noc.clone(strides=noc_strides))], {})
            k_w_one_kernel.set_wbarrier([7])
            k_w_one_kernel.set_sbarrier([8])
            k_w_one_kernel.set_head_addr_id(6)
            k_w_one_kernel.set_inter_sbarrier([7])
            job._fn(k_w_one_kernel)
            job.scalar_wait(True, [7])

            DLT_broad_kernl = KlDLT("dlt_all_tile_data")
            DLT_broad_kernl.construct([copy.deepcopy(reducesum_grad_l2.clone(shape=(k_P // 4, m), strides=None))],
                                      [copy.deepcopy(dst_noc.clone(shape=(k_P // 4, m), loc=BufferType.L2, strides=None))], {})
            DLT_broad_kernl.set_wbarrier([8])
            DLT_broad_kernl.set_sbarrier([9])
            job._fn(DLT_broad_kernl)
            dst_noc_l2 = dst_noc.clone(loc=BufferType.L2, addr=L2.L2_GROUP_SIZE * 5)

            reducesum_noc = reducesum_grad_l2.clone(name='reduceseum_noc', addr=L2.L2_GROUP_SIZE * 6)
            #4 core reduce
            reduce_sum_kernel = ReduceSumKernel("reducesum_all")
            reduce_sum_kernel.construct([copy.deepcopy(dst_noc_l2.clone(shape=(TILE_NUM, k_P * m), strides=None))],
                                        [copy.deepcopy(reducesum_noc.clone(shape=(TILE_NUM, 1), strides=None))], {})
            reduce_sum_kernel.set_wbarrier([9])
            reduce_sum_kernel.set_sbarrier([10])
            job._fn(reduce_sum_kernel)

            #4 core to 1 core
            dst_addrs = 1
            src_core_map_1 = ParallelDataMap(0, 1, [1])
            src_core_map_2 = ParallelDataMap(0, 1, [2])
            src_core_map_3 = ParallelDataMap(0, 1, [3])
            dst_core_map = ParallelDataMap(0, 1, [0])
            src_shape = (1, m)
            # breakpoint()
            # src_shape[core_axis] = 1
            move_1_tama_kernel = KlTDMA("move_1_to_0")
            move_1_tama_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=src_core_map_1))], [
                copy.deepcopy(
                    reducesum_noc.clone(addr=reducesum_noc.addr + DMA_FP32_UNIT * reducesum_noc.ele_bytes,
                                        shape=(1, DMA_FP32_UNIT),
                                        core_map=dst_core_map,
                                        strides=None))
            ], {})
            move_1_tama_kernel.set_wbarrier([10])
            move_1_tama_kernel.set_sbarrier([8])
            job._fn(move_1_tama_kernel)
            move_2_tdma_kernel = KlTDMA("move_2_to_0")
            move_2_tdma_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=src_core_map_2))], [
                copy.deepcopy(
                    reducesum_noc.clone(addr=reducesum_noc.addr + DMA_FP32_UNIT * reducesum_noc.ele_bytes * 2,
                                        shape=(1, DMA_FP32_UNIT),
                                        core_map=dst_core_map,
                                        strides=None))
            ], {})
            move_2_tdma_kernel.set_wbarrier([8])
            move_2_tdma_kernel.set_sbarrier([7])
            job._fn(move_2_tdma_kernel)
            move_3_tdma_kernel = KlTDMA("move_3_to_0")
            move_3_tdma_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=src_core_map_3))], [
                copy.deepcopy(
                    reducesum_noc.clone(addr=reducesum_noc.addr + DMA_FP32_UNIT * reducesum_noc.ele_bytes * 3,
                                        shape=(1, DMA_FP32_UNIT),
                                        core_map=dst_core_map,
                                        strides=None))
            ], {})
            move_3_tdma_kernel.set_wbarrier([7])
            move_3_tdma_kernel.set_sbarrier([6])
            job._fn(move_3_tdma_kernel)

            #one core reduce
            reduce_sum_kernel = ReduceSumKernel("reducesum_4_TILE_NUM")
            reduce_sum_kernel.construct(
                [copy.deepcopy(reducesum_noc.clone(shape=(4, DMA_FP32_UNIT), strides=None, core_map=ParallelDataMap(0, 1, [0])))],
                [copy.deepcopy(reducesum_grad_l2.clone(shape=(1, DMA_FP32_UNIT), strides=None))],
                attrs={'axis': -2})
            reduce_sum_kernel.set_wbarrier([6])
            reduce_sum_kernel.set_sbarrier([7])
            job._fn(reduce_sum_kernel)

            #valid_len reduce
            reduce_sum_kernel = ReduceSumKernel("reducesum_1_TILE_NUM")
            reduce_sum_kernel.construct(
                [copy.deepcopy(reducesum_grad_l2.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=ParallelDataMap(0, 1, [0])))],
                [copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None))],
                attrs={'valid_len': DMA_FP32_UNIT // 4})
            reduce_sum_kernel.set_wbarrier([7])
            reduce_sum_kernel.set_sbarrier([8])
            job._fn(reduce_sum_kernel)

            job.scalar_wait(False, [8])
            job.scalar_set([9])
            # calulate l2 norm result
            code = "{\n"
            code += f"uint32_t res = reg32({base_g6_offset});\n"
            code += "float f = *(float*)(uint32_t*)&res ;\n"
            code += "norm_per_layer +=f;\n"
            code += f"if (tilling_i == {weight_size_num -1})"
            code += "{\n"
            code += "res = *(uint32_t*)(float*)&norm_per_layer;\n"
            code += f"    reg32({base_g6_offset}) = res;\n"
            code += "}\n"
            code += "}\n"
            job._fn(code)

            sync_kl = SyncKernel("sync")
            sync_kl.construct([], [], {'addr_id': 1})
            sync_kl.set_wbarrier([9])
            sync_kl.set_sbarrier([11])
            job._fn(sync_kl)

        #one core to 4 core
        move_1_tama_kernel = KlTDMA("move_0_1")
        move_1_tama_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), core_map=src_core_map_1, strides=None))], {})
        move_1_tama_kernel.set_wbarrier([11])
        move_1_tama_kernel.set_sbarrier([9])
        job._fn(move_1_tama_kernel)
        move_2_tdma_kernel = KlTDMA("move_0_2")
        move_2_tdma_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), core_map=src_core_map_2, strides=None))], {})
        move_2_tdma_kernel.set_wbarrier([9])
        move_2_tdma_kernel.set_sbarrier([10])
        job._fn(move_2_tdma_kernel)
        move_3_tdma_kernel = KlTDMA("move_0_3")
        move_3_tdma_kernel.construct([copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), strides=None, core_map=dst_core_map))],
                                     [copy.deepcopy(reducesum_noc.clone(shape=(1, DMA_FP32_UNIT), core_map=src_core_map_3, strides=None))], {})
        move_3_tdma_kernel.set_wbarrier([10])
        move_3_tdma_kernel.set_sbarrier([8])
        job._fn(move_3_tdma_kernel)

        eps_scale = scale.clone(scalar=self.attrs['eps'])

        adds_eps_kernel = AddsKernel('reducesum_add_eps_kernel')
        adds_eps_kernel.construct([reducesum_noc.clone(strides=None, shape=(4, DMA_FP32_UNIT)),
                                   eps_scale.clone(strides=None)], [reducesum_grad_l2.clone(shape=(4, DMA_FP32_UNIT), strides=None)], {})
        adds_eps_kernel.set_wbarrier([8])
        adds_eps_kernel.set_sbarrier([9])
        job._fn(adds_eps_kernel)

        #rsqrt
        rsqrt_l2_kernel = RsqrtKernel('rsqrt_l2_kernel')
        rsqrt_l2_kernel.construct([reducesum_grad_l2.clone(shape=(4, DMA_FP32_UNIT), strides=None)],
                                  [dst_noc_l2.clone(shape=(4, DMA_FP32_UNIT), strides=None)], {})
        rsqrt_l2_kernel.set_wbarrier([9])
        rsqrt_l2_kernel.set_sbarrier([10])
        job._fn(rsqrt_l2_kernel)

        max_norm_scale = eps_scale.clone(scalar=self.attrs['max_norm'])
        max_norm_muls_rsqrt = MulsKernel('muls_rsqrt_kernel')
        max_norm_muls_rsqrt.construct([dst_noc_l2.clone(shape=(4, DMA_FP32_UNIT), strides=None),
                                       max_norm_scale.clone(strides=None)], [reducesum_grad_l2.clone(shape=(4, DMA_FP32_UNIT), strides=None)], {})
        max_norm_muls_rsqrt.set_wbarrier([10])
        max_norm_muls_rsqrt.set_sbarrier([14])
        job._fn(max_norm_muls_rsqrt)

        job.scalar_wait(False, [14])
        job.scalar_set([13])
        #L2.group_size_7 fist number is
        code = f"uint32_t group7Value = reg32({L2_group_size_7});\n"
        code += f"float clip_coef = *(float*)(uint32_t*)&group7Value ;\n"
        job._fn(code)
        job.scalar_wait(False, [13])
        job.scalar_set([9])

        scale_clip_coef = reducesum_grad_l2.clone()

        job.set_addr_generator(grad_addr_gen)
        job.set_addr_generator(clipnorm_out_addr_gen)
        with job._for(tilling_i, 0, tilling_i < weight_size_num, 1):
            in_load_data = KlRDMA('read_data_grad')
            in_load_data.construct([copy.deepcopy(grad_tile)], [copy.deepcopy(grad_l2_ori.clone())], {})
            in_load_data.set_wbarrier([9])
            in_load_data.set_sbarrier([1])
            job._fn(in_load_data)

            grad_l2 = grad_l2_ori.clone(name='grad_l2_scale', addr=L2.L2_GROUP_SIZE * 3)
            scale = grad_l2_ori.clone(scalar=1 / self.attrs['scale'])

            grad_l2_muls_kernel = MulsKernel('grad_l2_scale')
            grad_l2_muls_kernel.construct([copy.deepcopy(grad_l2_ori.clone(strides=None)), scale], [copy.deepcopy(grad_l2.clone(strides=None))], {})
            grad_l2_muls_kernel.set_wbarrier([1])
            grad_l2_muls_kernel.set_sbarrier([3])
            job._fn(grad_l2_muls_kernel)

            clipcoef_muls_kernel = MulsKernel("clipcoef_muls_kernel")
            clipcoef_muls_kernel.construct(
                [copy.deepcopy(grad_l2.clone(shape=grad_shape, strides=None)),
                 scale_clip_coef.clone(shape=(1, 1), strides=None)], [copy.deepcopy(grad_l2_ori.clone(strides=None))],
                attrs={'from_l1'})
            clipcoef_muls_kernel.set_wbarrier([3])
            clipcoef_muls_kernel.set_sbarrier([4])

            k_store_data = KlWDMA('store_data')
            k_store_data.construct([copy.deepcopy(grad_l2_ori.clone(shape=grad_shape))], [copy.deepcopy(grad_out_tile)], {})
            k_store_data.set_wbarrier([4])
            k_store_data.set_sbarrier([9])

            k_store_data_grad_ori = KlWDMA('store_data_ori')
            k_store_data_grad_ori.construct([copy.deepcopy(grad_l2.clone(shape=grad_shape))], [copy.deepcopy(grad_out_tile)], {})
            k_store_data_grad_ori.set_wbarrier([3])
            k_store_data_grad_ori.set_sbarrier([9])
            with job._if(clip_coef < 1):
                job._fn(clipcoef_muls_kernel)
                job._fn(k_store_data)
            with job._else():
                job._fn(k_store_data_grad_ori)

        # job._fn(k_store_data_grad_ori)
        job.scalar_wait(False, [9])
        job.set_inter_barrier_semaphore(7, 1)
        job.set_inter_barrier_semaphore(6, 1)
        # job.scalar_set(self.sbarrier)

        job.scalar_set([15])
        return job
