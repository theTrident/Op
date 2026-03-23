from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import BufferType, ParallelDataMap, SHType, L2, SHJob, EngineName, AddrGenerator, Var
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, LutKernel
import copy


class SwishTask(VecTask):

    def lower(self):
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_out_list[0]

        tile_num, k_prime, M, K16 = t1.shape
        L2_size = L2.L2_GROUP_SIZE * 4 * 2
        matrix_size = k_prime * M * K16 * t1.ele_bytes
        block_size = 64
        if matrix_size <= L2_size:
            M_tile = 256
        else:
            tmp = L2_size // (k_prime * K16 * t1.ele_bytes)
            power = min(tmp.bit_length() - 1, 8)  # 8=log2(256)
            M_tile = 1 << power
        tilling_time = M // M_tile
        tilling_shape = (k_prime, M_tile, K16)
        tilling_sz = k_prime * M_tile * K16
        table_shape = (t2.shape[-1],)

        all_core_map = ParallelDataMap(1, 4, [i for i in range(4)])
        t1_addr_gen = AddrGenerator(EngineName.rdma, 0, self.tensor_in_list[0].addr, 1, [tilling_time, 1],
                                    [tilling_sz * self.tensor_in_list[0].ele_bytes, 0])
        out_addr_gen = AddrGenerator(EngineName.wdma, 0, self.tensor_out_list[0].addr, 1, [tilling_time, 1],
                                     [tilling_sz * self.tensor_out_list[0].ele_bytes, 0])
        job = SHJob()
        job.set_addr_generator(t1_addr_gen)
        job.set_addr_generator(out_addr_gen)
        t1_tile = t1.clone(name='t1_tile', shape=tilling_shape, addr=0, addr_generator=t1_addr_gen, core_map=all_core_map)
        t2_tile = t2.clone(name='t2_tile', shape=table_shape)
        t3_tile = t3.clone(name='t3_tile', shape=tilling_shape, addr=0, addr_generator=out_addr_gen, core_map=all_core_map)

        v_tensor_sz_per_core = k_prime * M_tile * K16 // 4
        # 4 core
        t2_lut = t2_tile.clone(addr=0, loc=BufferType.LUT)
        t1_l2 = t1_tile.clone(name='t1_l2',
                              shape=tilling_shape,
                              core_map=all_core_map,
                              strides=[[v_tensor_sz_per_core * t1.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                              loc=BufferType.L2,
                              addr=0)
        t3_l2 = t3_tile.clone(name='t3_l2',
                              shape=tilling_shape,
                              core_map=all_core_map,
                              strides=[[v_tensor_sz_per_core * t3.ele_bytes // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]],
                              loc=BufferType.L2,
                              addr=L2.L2_GROUP_SIZE * 3)

        load_lut = KlRDMA('read_data_t2')
        load_lut.construct([copy.deepcopy(t2_tile)], [copy.deepcopy(t2_lut.clone())], {"rdma_mode": "broadcast"})
        load_lut.set_sbarrier([1])
        job._fn(load_lut)

        i = Var('i', dtype=SHType.int32)
        tilling_i = Var('tilling_i', dtype=SHType.int32)
        with job._for(tilling_i, 0, tilling_i < tilling_time, 1):

            in_load_data = KlRDMA('read_data_t1')
            in_load_data.construct([copy.deepcopy(t1_tile)], [copy.deepcopy(t1_l2.clone())], {})
            in_load_data.set_wbarrier([1])
            in_load_data.set_sbarrier([2])
            job._fn(in_load_data)
            lut_kernel = LutKernel("lut")
            lut_kernel.construct([t1_l2.clone(strides=None)], [t3_l2.clone(strides=None)], {})
            lut_kernel.set_wbarrier([2])
            lut_kernel.set_sbarrier([3])
            job._fn(lut_kernel)

            k_store_data = KlWDMA('store_data')
            k_store_data.construct([copy.deepcopy(t3_l2.clone())], [copy.deepcopy(t3_tile)], {})
            k_store_data.set_wbarrier([3])
            k_store_data.set_sbarrier([1])
            job._fn(k_store_data)
        job.scalar_wait(False, [1])
        job.scalar_set([15])
        return job
