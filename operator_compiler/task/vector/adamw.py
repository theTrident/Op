from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, SHType, L2, SHJob, EngineName, AddrGenerator, Var
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, MulKernel, RsqrtKernel, MulsKernel, AddKernel, SubKernel
import copy


class AdamWTask(VecTask):

    def lower(self):
        weight = self.tensor_in_list[0]
        grad = self.tensor_in_list[1]
        m_i = self.tensor_in_list[2]
        v_i = self.tensor_in_list[3]
        weight_size_matrix = self.tensor_in_list[4]
        weight_out = self.tensor_out_list[0]
        m_out = self.tensor_out_list[1]
        v_out = self.tensor_out_list[2]
        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])

        TILE_NUM, all_block_weight_size = weight.shape

        K16 = 16
        if TILE_NUM == 32:
            SHAPE_N = 4096
        else:
            SHAPE_N = 512
        m = 64

        weight_size_num = TILE_NUM * all_block_weight_size // (m * SHAPE_N)
        k_P = all_block_weight_size // weight_size_num // K16 // m
        tilling_time = weight_size_num

        tilling_shape = (k_P * m, K16)
        one_block_weight_size = all_block_weight_size // weight_size_num
        weight_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [tilling_time, 1],
                                        [one_block_weight_size * self.tensor_in_list[0].ele_bytes, 0])
        grad_addr_gen = AddrGenerator(EngineName.rdma, 1, self.tensor_in_list[1].addr, 1, [tilling_time, 1],
                                      [one_block_weight_size * self.tensor_in_list[1].ele_bytes, 0])
        m_addr_gen = AddrGenerator(EngineName.rdma, 2, self.tensor_in_list[2].addr, 1, [tilling_time, 1],
                                   [one_block_weight_size * self.tensor_in_list[2].ele_bytes, 0])
        v_addr_gen = AddrGenerator(EngineName.rdma, 3, self.tensor_in_list[3].addr, 1, [tilling_time, 1],
                                   [one_block_weight_size * self.tensor_in_list[3].ele_bytes, 0])
        weight_out_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, [tilling_time, 1],
                                            [one_block_weight_size * self.tensor_out_list[0].ele_bytes, 0])
        m_out_addr_gen = AddrGenerator(EngineName.wdma, 1, self.tensor_out_list[1].addr, 1, [tilling_time, 1],
                                       [one_block_weight_size * self.tensor_out_list[1].ele_bytes, 0])
        v_out_addr_gen = AddrGenerator(EngineName.wdma, 2, self.tensor_out_list[2].addr, 1, [tilling_time, 1],
                                       [one_block_weight_size * self.tensor_out_list[2].ele_bytes, 0])

        matrix_shape = tilling_shape

        # v_m_per_core = m_var // 4
        weight_tile = weight.clone(name='weight_tile', shape=tilling_shape, addr=0, addr_generator=weight_addr_gen, core_map=all_core_map)
        grad_tile = grad.clone(name='grad_tile', shape=tilling_shape, addr=0, addr_generator=grad_addr_gen, core_map=all_core_map)
        m_i_tile = m_i.clone(name='m_i_tile', shape=tilling_shape, addr=0, addr_generator=m_addr_gen, core_map=all_core_map)
        v_i_tile = v_i.clone(name='v_i_tile', shape=tilling_shape, addr=0, addr_generator=v_addr_gen, core_map=all_core_map)
        weight_out_tile = weight_out.clone(name='weight_out_tile',
                                           shape=tilling_shape,
                                           addr=0,
                                           addr_generator=weight_out_addr_gen,
                                           core_map=all_core_map)
        m_out_tile = m_out.clone(name='m_out_tile', shape=tilling_shape, addr=0, addr_generator=m_out_addr_gen, core_map=all_core_map)
        v_out_tile = v_out.clone(name='v_out_tile', shape=tilling_shape, addr=0, addr_generator=v_out_addr_gen, core_map=all_core_map)

        v_tensor_sz_per_core = tilling_shape[0] * tilling_shape[1] // 4
        # single core
        grad_l2 = grad_tile.clone(name='grad_l2',
                                  shape=matrix_shape,
                                  core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                  loc=BufferType.L2,
                                  addr=0,
                                  strides=[[v_tensor_sz_per_core * grad_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        grad_shape_l2 = grad_tile.clone(name='grad_shape_l2',
                                        shape=matrix_shape,
                                        core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                        loc=BufferType.L2,
                                        addr=L2.L2_GROUP_SIZE,
                                        strides=[[v_tensor_sz_per_core * grad_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        m_i_l2 = m_i_tile.clone(name='m_i_l2',
                                shape=matrix_shape,
                                core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                loc=BufferType.L2,
                                addr=L2.L2_GROUP_SIZE * 2,
                                strides=[[v_tensor_sz_per_core * m_i_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        v_i_l2 = v_i_tile.clone(name='v_i_l2',
                                shape=matrix_shape,
                                core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                loc=BufferType.L2,
                                addr=L2.L2_GROUP_SIZE * 5,
                                strides=[[v_tensor_sz_per_core * v_i_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])

        weight_l2 = weight_tile.clone(name='weight_l2',
                                      shape=matrix_shape,
                                      core_map=ParallelDataMap(0, 4, [i for i in range(4)]),
                                      loc=BufferType.L2,
                                      addr=L2.L2_GROUP_SIZE * 6,
                                      strides=[[v_tensor_sz_per_core * weight_tile.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]])
        job = SHJob()
        # job.loading_variable([t1_addr_var, t2_addr_var, t3_addr_var], var_address)
        job.scalar_wait(True, self.wbarrier)
        job.scalar_set([11])
        #add generator
        job.set_addr_generator(grad_addr_gen)
        job.set_addr_generator(weight_addr_gen)
        job.set_addr_generator(m_addr_gen)
        job.set_addr_generator(v_addr_gen)
        job.set_addr_generator(weight_out_addr_gen)
        job.set_addr_generator(m_out_addr_gen)
        job.set_addr_generator(v_out_addr_gen)

        tilling_i = Var('tilling_i', dtype=SHType.int32)
        with job._for(tilling_i, 0, tilling_i < tilling_time, 1):
            in_load_data = KlRDMA('read_data_weight')
            in_load_data.construct([copy.deepcopy(grad_tile)], [copy.deepcopy(grad_l2.clone())], {})
            in_load_data.set_wbarrier([11])
            in_load_data.set_sbarrier([1])
            job._fn(in_load_data)

            in_load_data = KlRDMA('read_data_m')
            in_load_data.construct([copy.deepcopy(m_i_tile)], [copy.deepcopy(m_i_l2.clone())], {})
            in_load_data.set_wbarrier([1])
            in_load_data.set_sbarrier([2])
            job._fn(in_load_data)

            in_load_data = KlRDMA('read_data_v')
            in_load_data.construct([copy.deepcopy(v_i_tile)], [copy.deepcopy(v_i_l2.clone())], {})
            in_load_data.set_wbarrier([2])
            in_load_data.set_sbarrier([3])
            job._fn(in_load_data)

            scalar = grad_l2.clone("scalar", scalar=self.attrs["beta0"])
            m_i_shape_l2 = m_i_l2.clone(addr=L2.L2_GROUP_SIZE * 3)

            mul_kernel = MulsKernel('muls kernel')
            mul_kernel.construct([m_i_l2.clone(strides=None), scalar.clone(strides=None)], [m_i_shape_l2.clone(strides=None)], {})
            mul_kernel.set_wbarrier([3])
            mul_kernel.set_sbarrier([4])
            job._fn(mul_kernel)

            scalar = scalar.clone(scalar=(1 - self.attrs["beta0"]))

            m_i_hat = m_i_l2.clone(addr=L2.L2_GROUP_SIZE * 4)

            mul_kernel = MulsKernel('muls kernel')
            mul_kernel.construct([grad_l2.clone(strides=None), scalar.clone(strides=None)], [grad_shape_l2.clone(strides=None)], {})
            mul_kernel.set_wbarrier([4])
            mul_kernel.set_sbarrier([5])
            job._fn(mul_kernel)

            add_m_kernel = AddKernel("add_m_kernel")
            add_m_kernel.construct([m_i_shape_l2.clone(strides=None), grad_shape_l2.clone(strides=None)], [m_i_l2.clone(strides=None)], {})
            add_m_kernel.set_wbarrier([5])
            add_m_kernel.set_sbarrier([6])
            job._fn(add_m_kernel)

            scalar = scalar.clone(scalar=1 / (1 - self.attrs["beta0"]**self.attrs["step"]))

            m_hat_muls = MulsKernel("m_hat_muls")
            m_hat_muls.construct([m_i_l2.clone(strides=None), scalar.clone(strides=None)], [m_i_hat.clone(strides=None)], {})
            m_hat_muls.set_wbarrier([6])
            m_hat_muls.set_sbarrier([7])
            job._fn(m_hat_muls)

            #copy m_i_l2 result to tcm
            k_store_data_m_hat_kernel = KlWDMA('store_data_m_hat')
            k_store_data_m_hat_kernel.construct([copy.deepcopy(m_i_l2.clone())], [copy.deepcopy(m_out_tile)], {})
            k_store_data_m_hat_kernel.set_wbarrier([7])
            k_store_data_m_hat_kernel.set_sbarrier([8])
            job._fn(k_store_data_m_hat_kernel)
            ##v
            grad_2_kernel = MulKernel('grad_2_kernel')
            grad_2_kernel.construct([grad_l2.clone(strides=None), grad_l2.clone(strides=None)], [m_i_l2.clone(strides=None)], {})
            grad_2_kernel.set_wbarrier([8])
            grad_2_kernel.set_sbarrier([7])
            job._fn(grad_2_kernel)

            scalar = scalar.clone(scalar=(1 - self.attrs["beta1"]))
            mul_kernel = MulsKernel('v_muls_kernel')
            mul_kernel.construct([m_i_l2.clone(strides=None), scalar.clone(strides=None)], [grad_shape_l2.clone(strides=None)], {})
            mul_kernel.set_wbarrier([7])
            mul_kernel.set_sbarrier([9])
            job._fn(mul_kernel)

            scalar = scalar.clone(scalar=self.attrs["beta1"])
            mul_kernel = MulsKernel('v_muls_kernel')
            mul_kernel.construct([v_i_l2.clone(strides=None), scalar.clone(strides=None)], [m_i_shape_l2.clone(strides=None)], {})
            mul_kernel.set_wbarrier([9])
            mul_kernel.set_sbarrier([10])
            job._fn(mul_kernel)

            add_m_kernel = AddKernel("add_v_kernel")
            add_m_kernel.construct([m_i_shape_l2.clone(strides=None), grad_shape_l2.clone(strides=None)], [v_i_l2.clone(strides=None)], {})
            add_m_kernel.set_wbarrier([10])
            add_m_kernel.set_sbarrier([11])
            job._fn(add_m_kernel)

            scalar = scalar.clone(scalar=1 / (1 - self.attrs["beta1"]**self.attrs["step"]))
            v_i_hat = m_i_shape_l2.clone()

            v_hat_muls = MulsKernel("v_hat_muls")
            v_hat_muls.construct([v_i_l2.clone(strides=None), scalar.clone(strides=None)], [v_i_hat.clone(strides=None)], {})
            v_hat_muls.set_wbarrier([11])
            v_hat_muls.set_sbarrier([12])
            job._fn(v_hat_muls)
            # v end
            #copy v_i_l2 result to tcm
            k_store_data_v_hat_kernel = KlWDMA('store_data_v_hat')
            k_store_data_v_hat_kernel.construct([copy.deepcopy(v_i_l2.clone())], [copy.deepcopy(v_out_tile)], {})
            k_store_data_v_hat_kernel.set_wbarrier([12])
            k_store_data_v_hat_kernel.set_sbarrier([11])
            job._fn(k_store_data_v_hat_kernel)

            rsqrt_kernel = RsqrtKernel("rsqrt kernel")
            rsqrt_kernel.construct([v_i_hat.clone(strides=None)], [v_i_l2.clone(strides=None)], {})
            rsqrt_kernel.set_wbarrier([11])
            rsqrt_kernel.set_sbarrier([13])
            job._fn(rsqrt_kernel)

            m_v_mul = MulKernel("m_v_mul")
            m_v_mul.construct([v_i_l2.clone(strides=None), m_i_hat.clone(strides=None)], [v_i_hat.clone(strides=None)], {})
            m_v_mul.set_wbarrier([13])
            m_v_mul.set_sbarrier([14])
            job._fn(m_v_mul)

            #weight
            in_load_data = KlRDMA('read_data_v')
            in_load_data.construct([copy.deepcopy(weight_tile.clone())], [copy.deepcopy(weight_l2.clone())], {})
            in_load_data.set_wbarrier([14])
            in_load_data.set_sbarrier([1])
            job._fn(in_load_data)

            scalar = scalar.clone(scalar=self.attrs["weight_decay"])
            weight_muls = MulsKernel("weight_muls")
            weight_muls.construct([weight_l2.clone(strides=None), scalar.clone(strides=None)], [m_i_hat.clone(strides=None)], {})
            weight_muls.set_wbarrier([1])
            weight_muls.set_sbarrier([2])
            job._fn(weight_muls)

            weight_muls_add = AddKernel("weight_muls_add")
            weight_muls_add.construct([v_i_hat.clone(strides=None), m_i_hat.clone(strides=None)], [v_i_l2.clone(strides=None)], {})
            weight_muls_add.set_wbarrier([2])
            weight_muls_add.set_sbarrier([3])
            job._fn(weight_muls_add)

            scalar = scalar.clone(scalar=self.attrs["lr"])
            lr_muls = MulsKernel("lr_muls")
            lr_muls.construct([v_i_l2.clone(strides=None), scalar.clone(strides=None)], [m_i_l2.clone(strides=None)], {})
            lr_muls.set_wbarrier([3])
            lr_muls.set_sbarrier([4])
            job._fn(lr_muls)

            weight_out_sub_kernel = SubKernel("weight_out_sub")
            weight_out_sub_kernel.construct([weight_l2.clone(strides=None), m_i_l2.clone(strides=None)], [m_i_hat.clone(strides=None)], {})
            weight_out_sub_kernel.set_wbarrier([4])
            weight_out_sub_kernel.set_sbarrier([5])
            job._fn(weight_out_sub_kernel)

            # return job
            k_store_data = KlWDMA('store_data')
            k_store_data.construct([copy.deepcopy(m_i_hat.clone())], [copy.deepcopy(weight_out_tile)], {})
            k_store_data.set_wbarrier([5])
            k_store_data.set_sbarrier([11])
            job._fn(k_store_data)
        job.scalar_wait(False, [11])
        job.scalar_set([15])
        return job
