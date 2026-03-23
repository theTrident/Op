import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, L2, ParallelDataMap
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, KlTDMA


class C2CAllGatherTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def c2d1_fetch_en(self, lid, center_tile, communication_id):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(communication_id)
            job.set_cross_die([9])
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(3, 1);\n")
            job._fn(f"while(GET_CUSTOM_REG(3)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(3, 0);\n")
        return job

    def gen_kernel_first_send_tdma(self, rank):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tile_tcm_shape = (1, np.prod(in_tensor.shape[1:]))
        ele_bytes = in_tensor.ele_bytes
        output_tcm_offset = rank * np.prod(in_tensor.shape[1:]) * ele_bytes

        send_tcm_tensor = in_tensor.clone(name='send_tcm_tensor', shape=tile_tcm_shape)

        tile_out_tcm_tensor = SHTensor(name='tile_out_tcm_tensor',
                                       dtype=self.dtype,
                                       shape=send_tcm_tensor.shape,
                                       addr=out_tensor.addr + output_tcm_offset,
                                       location=BufferType.TCM,
                                       strides=None,
                                       tcm_region=out_tensor.tcm_region)

        #### Gen job
        kernels = {}

        k_send_self_data_to_output = KlTDMA('send_self_data_to_output')
        k_send_self_data_to_output.construct([send_tcm_tensor], [tile_out_tcm_tensor], {})
        k_send_self_data_to_output.set_sbarrier([4])
        kernels['k_send_self_data_to_output'] = k_send_self_data_to_output

        return kernels

    def gen_jobs_first_send_tdma(self, kernels):
        k_send_self_data_to_output = kernels['k_send_self_data_to_output']
        c2c_job = SHJob()
        c2c_job._fn(k_send_self_data_to_output)

        return c2c_job

    def gen_kernel_2c_l2_first(self, tile_shape, core_shape, all_core_shape, loops_i, loops_size, lid, rank, core_num=1):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        ele_bytes = in_tensor.ele_bytes
        # considering the inplace mode, utilize the tensor derived from the previously transmitted output.
        tcm_offset = rank * np.prod(in_tensor.shape[1:]) * ele_bytes
        tile_addr = out_tensor.addr + tcm_offset
        # tile_addr = in_tensor.addr
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        load_strides = [
            [
                np.prod(core_shape) * ele_bytes // L2.DMA_UNITS,
                core_num,
                1,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        store_strides = load_strides

        c2c_load_strides = [
            [
                np.prod(all_core_shape) * ele_bytes // L2.DMA_UNITS,
                core_num,
                1,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        c2c_store_strides = c2c_load_strides

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=out_tensor.tcm_region)
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=store_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=core_shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=10)

        hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                     dtype=self.dtype,
                                     shape=all_core_shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=c2c_load_strides)

        remote_l2_all_tensor = SHTensor(name='remote_l2_all_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=c2c_store_strides,
                                        inter_addr_id=9)

        gather_l2_all_tensor = SHTensor(name='gather_l2_all_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.L2,
                                        strides=None)

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_core_shape,
                                           addr=tmp_space_1,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)

        local_out_l2_tensor = SHTensor(name='local_out_l2_tensor',
                                       dtype=self.dtype,
                                       shape=tile_shape,
                                       addr=offset + tmp_space_1,
                                       location=BufferType.L2,
                                       strides=store_strides)

        output_tcm_offset = (1 - rank) * np.prod(in_tensor.shape[1:]) * ele_bytes
        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=out_tensor.addr + output_tcm_offset + loops_i * loops_size,
                                   location=BufferType.TCM,
                                   strides=None,
                                   tcm_region=out_tensor.tcm_region)

        #### Gen job
        kernels = {}

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([0])
        k_read_data.set_wbarrier([4])

        kernels['read_data_from_tcm'] = k_read_data

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])
        kernels['write_data_to_hub'] = k_write_data_to_hub

        k_write_data_to_other_chip = KlWDMA('write_data_to_other_chip')
        k_write_data_to_other_chip.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_chip.set_head_addr_id(9)  ###### send to c2c tile
        k_write_data_to_other_chip.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_write_data_to_other_chip.set_inter_wbarrier([1])
        k_write_data_to_other_chip.set_inter_sbarrier([11])
        k_write_data_to_other_chip.set_wbarrier([0])
        k_write_data_to_other_chip.set_sbarrier([12])
        kernels['write_data_to_other_chip'] = k_write_data_to_other_chip

        k_hub_broadcast_data_to_other_chip = KlWDMA('hub_broadcast_data_to_other_chip')
        k_hub_broadcast_data_to_other_chip.construct([gather_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_chip.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_chip.set_inter_wbarrier([11])
        k_hub_broadcast_data_to_other_chip.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_chip.set_wbarrier([12])
        k_hub_broadcast_data_to_other_chip.set_sbarrier([11])
        kernels['hub_broadcast_data_to_other_chip'] = k_hub_broadcast_data_to_other_chip

        k_write_data_to_local_chip = KlWDMA('write_data_to_local_chip')
        k_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_chip.set_inter_wbarrier([3])
        k_write_data_to_local_chip.set_wbarrier([5])
        k_write_data_to_local_chip.set_sbarrier([10])
        kernels['write_data_to_local_chip'] = k_write_data_to_local_chip

        k_hub_write_data_to_local_chip = KlWDMA('hub_write_data_to_local_chip')
        k_hub_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_hub_write_data_to_local_chip.set_sbarrier([10])
        k_hub_write_data_to_local_chip.set_wbarrier([11])
        kernels['hub_write_data_to_local_chip'] = k_hub_write_data_to_local_chip
        return kernels

    def gen_kernel_2c_l2(self, tile_shape, core_shape, all_core_shape, loops_i, loops_size, lid, rank, core_num=1):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        ele_bytes = in_tensor.ele_bytes
        # considering the inplace mode, utilize the tensor derived from the previously transmitted output.
        tcm_offset = rank * np.prod(in_tensor.shape[1:]) * ele_bytes
        tile_addr = out_tensor.addr + tcm_offset
        # tile_addr = in_tensor.addr
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        load_strides = [
            [
                np.prod(core_shape) * ele_bytes // L2.DMA_UNITS,
                core_num,
                1,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        store_strides = load_strides

        c2c_load_strides = [
            [
                np.prod(all_core_shape) * ele_bytes // L2.DMA_UNITS,
                core_num,
                1,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                0,
                0,
            ],
        ]
        c2c_store_strides = c2c_load_strides

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=out_tensor.tcm_region)
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=store_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=core_shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=10)

        hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                     dtype=self.dtype,
                                     shape=all_core_shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=c2c_load_strides)

        remote_l2_all_tensor = SHTensor(name='remote_l2_all_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=c2c_store_strides,
                                        inter_addr_id=9)

        gather_l2_all_tensor = SHTensor(name='gather_l2_all_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.L2,
                                        strides=None)

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_core_shape,
                                           addr=tmp_space_1,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)

        local_out_l2_tensor = SHTensor(name='local_out_l2_tensor',
                                       dtype=self.dtype,
                                       shape=tile_shape,
                                       addr=offset + tmp_space_1,
                                       location=BufferType.L2,
                                       strides=store_strides)

        output_tcm_offset = (1 - rank) * np.prod(in_tensor.shape[1:]) * ele_bytes
        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=out_tensor.addr + output_tcm_offset + loops_i * loops_size,
                                   location=BufferType.TCM,
                                   strides=None,
                                   tcm_region=out_tensor.tcm_region)

        #### Gen job
        kernels = {}

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([0])

        kernels['read_data_from_tcm'] = k_read_data

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])
        kernels['write_data_to_hub'] = k_write_data_to_hub

        k_write_data_to_other_chip = KlWDMA('write_data_to_other_chip')
        k_write_data_to_other_chip.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_chip.set_head_addr_id(9)  ###### send to c2c tile
        k_write_data_to_other_chip.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_write_data_to_other_chip.set_inter_wbarrier([1])
        k_write_data_to_other_chip.set_inter_sbarrier([11])
        k_write_data_to_other_chip.set_wbarrier([0])
        k_write_data_to_other_chip.set_sbarrier([12])
        kernels['write_data_to_other_chip'] = k_write_data_to_other_chip

        k_hub_broadcast_data_to_other_chip = KlWDMA('hub_broadcast_data_to_other_chip')
        k_hub_broadcast_data_to_other_chip.construct([gather_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_chip.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_chip.set_inter_wbarrier([11])
        k_hub_broadcast_data_to_other_chip.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_chip.set_wbarrier([12])
        k_hub_broadcast_data_to_other_chip.set_sbarrier([11])
        kernels['hub_broadcast_data_to_other_chip'] = k_hub_broadcast_data_to_other_chip

        k_write_data_to_local_chip = KlWDMA('write_data_to_local_chip')
        k_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_chip.set_inter_wbarrier([3])
        k_write_data_to_local_chip.set_wbarrier([5])
        k_write_data_to_local_chip.set_sbarrier([10])
        kernels['write_data_to_local_chip'] = k_write_data_to_local_chip

        k_hub_write_data_to_local_chip = KlWDMA('hub_write_data_to_local_chip')
        k_hub_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_hub_write_data_to_local_chip.set_sbarrier([10])
        k_hub_write_data_to_local_chip.set_wbarrier([11])
        kernels['hub_write_data_to_local_chip'] = k_hub_write_data_to_local_chip
        return kernels

    def gen_jobs_2c_l2(self, kernels, lid, HUB_TILE_ID, tile_num):
        k_read_data = kernels['read_data_from_tcm']
        k_write_data_to_hub = kernels['write_data_to_hub']
        k_write_data_to_local_chip = kernels['write_data_to_local_chip']
        k_write_data_to_other_chip = kernels['write_data_to_other_chip']
        k_hub_broadcast_data_to_other_chip = kernels['hub_broadcast_data_to_other_chip']
        k_hub_write_data_to_local_chip = kernels['hub_write_data_to_local_chip']

        all_gather_job = SHJob()
        all_gather_job._fn(k_read_data)

        with all_gather_job._if(lid != HUB_TILE_ID):
            all_gather_job._fn(k_write_data_to_hub)
            all_gather_job._fn(k_write_data_to_local_chip)

        with all_gather_job._if(lid == HUB_TILE_ID):
            all_gather_job._fn(k_write_data_to_other_chip)
            all_gather_job._fn(k_hub_broadcast_data_to_other_chip)
            all_gather_job._fn(k_hub_write_data_to_local_chip)
        all_gather_job.scalar_wait(False, [10])
        return all_gather_job

    def lower_2c1d_tiling(self):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        # core_num = L2.CORE_NUM
        core_num = 1
        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 4) // tile_num) // 16) * 16
        limit = 512
        cut_limit = limit * core_num
        loops_ = np.prod(in_tensor.shape[1:]) // cut_limit
        loops_i = Var("i", dtype=SHType.int32)
        rest_ = np.prod(in_tensor.shape[1:]) % cut_limit

        all_shape = (in_tensor.shape[0], cut_limit)
        tile_shape = (1, all_shape[1])
        core_shape = (tile_shape[0], tile_shape[1] // core_num)
        all_core_shape = (all_shape[0], all_shape[1] // core_num)

        rest_all_shape = (in_tensor.shape[0], rest_)
        rest_tile_shape = (1, rest_all_shape[1])
        rest_core_shape = (rest_tile_shape[0], rest_tile_shape[1] // core_num)
        rest_all_core_shape = (rest_all_shape[0], rest_all_shape[1] // core_num)

        all_gather_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            all_gather_job.loading_variable(vars_list, self.vars_address)

        if tile_num == 52:
            HUB_TILE_ID = 37
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4
        elif tile_num == 4:
            HUB_TILE_ID = 2
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4
        else:
            assert False, f"tile_num {tile_num} not support!"
        all_gather_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        all_gather_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        all_gather_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        all_gather_job.scalar_set([14])
        all_gather_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_gather_job.set_inter_barrier_semaphore(1, tile_num - 1)
        # rank mean the id in the communication process
        rank = all_gather_job._var_init('rank', SHType.int32, (die_id >> 4) & 0xf)

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_gather_job._job(self.c2d1_fetch_en(lid, HUB_TILE_ID, 9))

        CHIP0 = self.attrs['CHIP_RANK_0'][0]
        CHIP1 = self.attrs['CHIP_RANK_1'][0]

        # step1: send data to self output tcm
        kernels = self.gen_kernel_first_send_tdma(rank)
        all_gather_job.scalar_wait(False, [14])
        all_gather_job._job(self.gen_jobs_first_send_tdma(kernels))
        all_gather_job.scalar_set([14])

        # step2-1: fist loop send data to remote chip output tcm
        # TODO: The code can be optimized, don't need to split out the first loop
        kernels = self.gen_kernel_2c_l2_first(tile_shape, core_shape, all_core_shape, 0, np.prod(tile_shape) * ele_bytes, lid, rank, core_num)
        all_gather_job.scalar_wait(False, [14])
        all_gather_job._job(self.gen_jobs_2c_l2(kernels, lid, HUB_TILE_ID, tile_num))
        all_gather_job.scalar_set([14])

        # step2-2: remaining loop send data to remote chip output tcm
        kernels = self.gen_kernel_2c_l2(tile_shape, core_shape, all_core_shape, loops_i, np.prod(tile_shape) * ele_bytes, lid, rank, core_num)
        loops = all_gather_job._var_init('loops', SHType.int32, loops_)
        with all_gather_job._for(loops_i, 1, loops_i < loops, 1):
            all_gather_job.scalar_wait(False, [14])
            all_gather_job._job(self.gen_jobs_2c_l2(kernels, lid, HUB_TILE_ID, tile_num))
            all_gather_job.scalar_set([14])

        rest = all_gather_job._var_init('rest', SHType.int32, rest_)
        with all_gather_job._if(rest != 0):
            kernels = self.gen_kernel_2c_l2(rest_tile_shape, rest_core_shape, rest_all_core_shape, loops,
                                            np.prod(rest_tile_shape) * ele_bytes, lid, rank, core_num)
            all_gather_job.scalar_wait(False, [14])
            all_gather_job._job(self.gen_jobs_2c_l2(kernels, lid, HUB_TILE_ID, tile_num))
            all_gather_job.scalar_set([14])

        all_gather_job.scalar_wait(False, [14])
        all_gather_job.set_inter_barrier_semaphore(1, 1)
        if self.sbarrier is not None:
            all_gather_job.scalar_set(self.sbarrier)

        return all_gather_job

    def lower_2c1d_l2(self):
        pass

    def lower_2c1d(self):
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        mode = 1
        if mode == 1:
            job._job(self.lower_2c1d_tiling())
        else:
            # TODO: no tiling
            job._job(self.lower_2c1d_l2())
        return job

    def lower(self):
        self.dtype = self.tensor_in_list[0].dtype
        if self.attrs['server_chip_die_info'][1] == 2:
            if self.attrs['server_chip_die_info'][2] == 1:
                return self.lower_2c1d()
            else:
                assert False, f"2 chip {self.attrs['server_chip_die_info'][2]} die Not Support!"
        else:
            assert False, 'Not Support!'
