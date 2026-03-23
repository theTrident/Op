import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, ParallelDataMap, L2, ParallelDataMap, Condition
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, AddKernel

c2c_hex_map = {0xC4: 0x02, 0xD4: 0x03, 0xE4: 0x72, 0xF4: 0x73}

c2c_idx_map = {0xC4: 0, 0xD4: 1, 0xE4: 2, 0xF4: 3}


class C2CAllReduceTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def c2d1_fetch_en(self, lid, center_tile, communication_id):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(communication_id)
            job.set_cross_die([communication_id])
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(3, 1);\n")
            job._fn(f"while(GET_CUSTOM_REG(3)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(3, 0);\n")
        return job

    def c4d1_fetch_en(self, lid, send_tile_lid, send_communication_id, send_c2c_phy, recv_tile_lid, recv_communication_id, recv_c2c_phy):
        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            return

        job = SHJob()
        with job._if(lid == send_tile_lid):
            job._fn(f"SET_ADDR_ID({send_communication_id}, {hex(send_c2c_phy)});\n")
            job._fn(f"SET_NPU_C2C_ATU(0, {hex(c2c_hex_map[send_c2c_phy])}, {c2c_idx_map[send_c2c_phy]});\n")
            job.set_scalar_addr_id(send_communication_id)
            job.set_cross_die([send_communication_id])
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(3, 1);\n")
            job._fn(f"while(GET_CUSTOM_REG(3)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(3, 0);\n")

        with job._if(lid == recv_tile_lid):
            job._fn(f"SET_ADDR_ID({recv_communication_id}, {hex(recv_c2c_phy)});\n")
            job._fn(f"SET_NPU_C2C_ATU(0, {hex(c2c_hex_map[recv_c2c_phy])}, {c2c_idx_map[recv_c2c_phy]});\n")
            job.set_scalar_addr_id(recv_communication_id)
            job.set_cross_die([recv_communication_id])
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(3, 1);\n")
            job._fn(f"while(GET_CUSTOM_REG(3)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(3, 0);\n")

        return job

    def c2d2_fetch_en(self, lid, center_tile, d2d_id, c2c_id, die_id, sync_die):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(d2d_id)
            job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[0]);\n")
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(1, 0);\n")

        with job._if((die_id & 0xf) == sync_die):
            with job._if(lid == center_tile):
                job.set_scalar_addr_id(c2c_id)
                job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(3, 1);\n")
                job._fn(f"while(GET_CUSTOM_REG(3)==0){{}};\n")
                job._fn(f"SET_CUSTOM_REG(3, 0);\n")
        return job

    def init_ele_bytes_var(self, acclDataType):
        job = SHJob()
        # TODO: var not support fp32 now, not support int4
        with job._if(
                Condition(acclDataType.var == SHType.bf16) | Condition(acclDataType.var == SHType.fp16) |
                Condition(acclDataType.var == SHType.int16) | Condition(acclDataType.var == SHType.uint16)):
            job._fn("ele_bytes_var = 2;")
        with job._elif(
                Condition(acclDataType.var == SHType.int32) | Condition(acclDataType.var == SHType.uint32) |
                Condition(acclDataType.var == SHType.fp32)):
            job._fn("ele_bytes_var = 4;")
        with job._elif(
                Condition(acclDataType.var == SHType.int8) | Condition(acclDataType.var == SHType.uint8) | Condition(acclDataType.var == SHType.fp8)):
            job._fn("ele_bytes_var = 1;")
        with job._else():
            job._fn("ele_bytes_var = 8;")
        return job

    def gen_kernel_2c_l2(self, tile_shape, core_shape, all_core_shape, loops_i, loops_size, lid, core_num):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        ele_bytes_var = self.ele_bytes_var

        ele_bytes = in_tensor.ele_bytes
        tile_addr = in_tensor.addr
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        load_strides = [
            [
                np.prod(core_shape) * ele_bytes_var // L2.DMA_UNITS,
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

        d2d_load_strides = [
            [
                np.prod(all_core_shape) * ele_bytes_var // L2.DMA_UNITS,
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
        d2d_store_strides = d2d_load_strides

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
                               tcm_region=in_tensor.tcm_region)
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
                                     strides=d2d_load_strides)

        remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=d2d_store_strides,
                                        inter_addr_id=9)

        data0_l2_all_tensor = SHTensor(
            name='data0_l2_all_tensor',
            dtype=self.dtype,
            shape=all_core_shape,
            addr=remote_l2_all_tensor.addr,
            location=remote_l2_all_tensor.loc,
            strides=None,
            core_map=v_core_map,
        )

        data1_l2_all_tensor = SHTensor(
            name='data1_l2_all_tensor',
            dtype=self.dtype,
            shape=all_core_shape,
            addr=hub_l2_all_tensor.addr,
            location=hub_l2_all_tensor.loc,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_core_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_core_shape,
                                           addr=tmp_space_2,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_shape,
                                       addr=offset + tmp_space_2,
                                       location=BufferType.L2,
                                       strides=store_strides)

        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=out_tensor.addr + loops_i * loops_size,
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
        k_write_data_to_other_chip.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_chip.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_write_data_to_other_chip.set_inter_wbarrier([1])
        k_write_data_to_other_chip.set_inter_sbarrier([11])
        k_write_data_to_other_chip.set_wbarrier([0])
        k_write_data_to_other_chip.set_sbarrier([12])
        kernels['write_data_to_other_chip'] = k_write_data_to_other_chip

        # reduce
        k_reduce_data_all_chip = AddKernel('reduce_data_all_chip')
        k_reduce_data_all_chip.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
        k_reduce_data_all_chip.set_inter_wbarrier([11])
        k_reduce_data_all_chip.set_wbarrier([12])
        k_reduce_data_all_chip.set_sbarrier([13])
        kernels['reduce_data_all_chip'] = k_reduce_data_all_chip

        k_hub_broadcast_data_to_other_chip = KlWDMA('hub_broadcast_data_to_other_chip')
        k_hub_broadcast_data_to_other_chip.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_chip.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_chip.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_chip.set_wbarrier([13])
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
        k_reduce_data_all_chip = kernels['reduce_data_all_chip']
        k_hub_broadcast_data_to_other_chip = kernels['hub_broadcast_data_to_other_chip']
        k_hub_write_data_to_local_chip = kernels['hub_write_data_to_local_chip']

        all_reduce_job = SHJob()
        all_reduce_job._fn(k_read_data)

        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job._fn(k_write_data_to_local_chip)

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_other_chip)
            all_reduce_job._fn(k_reduce_data_all_chip)
            all_reduce_job._fn(k_hub_broadcast_data_to_other_chip)
            all_reduce_job._fn(k_hub_write_data_to_local_chip)
        all_reduce_job.scalar_wait(False, [10])
        return all_reduce_job

    def gen_reduce_scatter_kernel_4c_l2(self, tile_shape, core_shape, all_core_shape, loops_i, loops_size, lid, core_num, rank, rank_pos_in_ring,
                                        step_nr):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        ele_bytes_var = self.ele_bytes_var
        nranks = self.nranks

        tile_shape = (tile_shape[0], tile_shape[1] // nranks)
        core_shape = (core_shape[0], core_shape[1] // nranks)
        all_core_shape = (all_core_shape[0], all_core_shape[1] // nranks)
        chunk_size = np.prod(tile_shape[1:]) * ele_bytes_var

        ele_bytes = in_tensor.ele_bytes
        tile_addr = in_tensor.addr
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        load_strides = [
            [
                np.prod(core_shape) * ele_bytes_var // L2.DMA_UNITS,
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
                np.prod(all_core_shape) * ele_bytes_var // L2.DMA_UNITS,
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
        tmp_space_2 = 0x18000
        tmp_space_3 = 0x20000

        send_chunk_id = (rank_pos_in_ring - step_nr + nranks) % nranks
        recv_chunk_id = (rank_pos_in_ring - step_nr - 1 + nranks) % nranks

        #### tensor&kernel

        tile_tensor = SHTensor(name='send_tcm_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + send_chunk_id * chunk_size + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=in_tensor.tcm_region)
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

        remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                        dtype=self.dtype,
                                        shape=all_core_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=c2c_store_strides,
                                        inter_addr_id=9)

        recv_l2_all_tensor = SHTensor(name='gather_l2_all_tensor',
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

        recv_tcm_tile = SHTensor(name='recv_tcm_tensor_buffer',
                                 dtype=self.dtype,
                                 shape=tile_shape,
                                 addr=tile_addr + recv_chunk_id * chunk_size + loops_i * loops_size,
                                 location=BufferType.TCM,
                                 strides=None,
                                 tcm_region=in_tensor.tcm_region)

        recv_l2_tensor = SHTensor(name='recv_l2_tensor_buffer',
                                  dtype=self.dtype,
                                  shape=recv_tcm_tile.shape,
                                  addr=tmp_space_2,
                                  location=BufferType.L2,
                                  strides=store_strides)

        data0_l2_tensor = SHTensor(
            name='data0_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=broadcast_l2_all_tensor.addr + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        hub_data0_l2_tensor = SHTensor(
            name='hub_data0_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=recv_l2_all_tensor.addr + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data1_l2_tensor = SHTensor(
            name='data1_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=recv_l2_tensor.addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_3,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=tile_addr + recv_chunk_id * chunk_size + loops_i * loops_size,
                                   location=BufferType.TCM,
                                   strides=None,
                                   tcm_region=out_tensor.tcm_region)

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
        k_write_data_to_other_chip.set_head_addr_id(9)  ###### send to C2C tile
        k_write_data_to_other_chip.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_write_data_to_other_chip.set_inter_wbarrier([1, 4])
        k_write_data_to_other_chip.set_inter_sbarrier([11])
        k_write_data_to_other_chip.set_wbarrier([0])
        k_write_data_to_other_chip.set_sbarrier([5])
        kernels['write_data_to_other_chip'] = k_write_data_to_other_chip

        k_recv_chunk_read_data = KlRDMA('recv_chunk_read_data')
        k_recv_chunk_read_data.construct([recv_tcm_tile], [recv_l2_tensor], {})
        k_recv_chunk_read_data.set_wbarrier([5])
        k_recv_chunk_read_data.set_sbarrier([6])
        kernels['recv_chunk_read_data'] = k_recv_chunk_read_data

        k_hub_broadcast_data_to_other_chip = KlWDMA('hub_broadcast_data_to_other_chip')
        k_hub_broadcast_data_to_other_chip.construct([recv_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_chip.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_chip.set_inter_wbarrier([11])
        k_hub_broadcast_data_to_other_chip.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_chip.set_wbarrier([6])
        k_hub_broadcast_data_to_other_chip.set_sbarrier([11])
        kernels['hub_broadcast_data_to_other_chip'] = k_hub_broadcast_data_to_other_chip

        # reduce
        k_reduce_data_all_chip = AddKernel('reduce_data_all_chip')
        k_reduce_data_all_chip.construct([data0_l2_tensor, data1_l2_tensor], [reduce_l2_tensor], {})
        k_reduce_data_all_chip.set_inter_wbarrier([3])
        k_reduce_data_all_chip.set_wbarrier([6])
        k_reduce_data_all_chip.set_sbarrier([13])
        kernels['reduce_data_all_chip'] = k_reduce_data_all_chip

        k_hub_reduce_data_all_chip = AddKernel('hub_reduce_data_all_chip')
        k_hub_reduce_data_all_chip.construct([hub_data0_l2_tensor, data1_l2_tensor], [reduce_l2_tensor], {})
        k_hub_reduce_data_all_chip.set_wbarrier([11])
        k_hub_reduce_data_all_chip.set_sbarrier([13])
        kernels['hub_reduce_data_all_chip'] = k_hub_reduce_data_all_chip

        k_write_data_to_local_chip = KlWDMA('write_data_to_local_chip')
        k_write_data_to_local_chip.construct([reduce_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_chip.set_wbarrier([13])
        k_write_data_to_local_chip.set_sbarrier([10])
        kernels['write_data_to_local_chip'] = k_write_data_to_local_chip

        return kernels

    def gen_reduce_scatter_jobs_4c_l2(self, kernels, lid, send_hub_tile_id, recv_hub_tile_id, tile_num):
        k_read_data = kernels['read_data_from_tcm']
        k_write_data_to_hub = kernels['write_data_to_hub']
        k_write_data_to_other_chip = kernels['write_data_to_other_chip']
        k_hub_broadcast_data_to_other_chip = kernels['hub_broadcast_data_to_other_chip']
        k_recv_chunk_read_data = kernels['recv_chunk_read_data']
        k_reduce_data_all_chip = kernels['reduce_data_all_chip']
        k_hub_reduce_data_all_chip = kernels['hub_reduce_data_all_chip']
        k_write_data_to_local_chip = kernels['write_data_to_local_chip']

        reduce_scatter_job = SHJob()

        reduce_scatter_job._fn(k_read_data)

        with reduce_scatter_job._if(lid != send_hub_tile_id):
            reduce_scatter_job._fn(k_write_data_to_hub)
            with reduce_scatter_job._if(lid == recv_hub_tile_id):
                reduce_scatter_job.scalar_set_dnoc_inter_barrier([4])

        with reduce_scatter_job._if(lid == send_hub_tile_id):
            reduce_scatter_job._fn(k_write_data_to_other_chip)

        reduce_scatter_job._fn(k_recv_chunk_read_data)

        with reduce_scatter_job._if(lid == recv_hub_tile_id):
            reduce_scatter_job._fn(k_hub_broadcast_data_to_other_chip)
            reduce_scatter_job._fn(k_hub_reduce_data_all_chip)

        with reduce_scatter_job._if(lid != recv_hub_tile_id):
            reduce_scatter_job._fn(k_reduce_data_all_chip)

        reduce_scatter_job._fn(k_write_data_to_local_chip)
        reduce_scatter_job.scalar_wait(False, [10])

        return reduce_scatter_job

    def lower_2c1d_tiling(self):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        all_reduce_job = SHJob()
        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        acclDataType = self.tensor_in_list[1]
        out_tensor = self.tensor_out_list[0]

        # core_num = L2.CORE_NUM
        core_num = 1
        ele_bytes = in_tensor.ele_bytes
        self.ele_bytes_var = all_reduce_job._var_init("ele_bytes_var", SHType.int32, 2)
        all_reduce_job._job(self.init_ele_bytes_var(acclDataType))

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
        all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        all_reduce_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        all_reduce_job.scalar_set([14])
        # all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_reduce_job._job(self.c2d1_fetch_en(lid, HUB_TILE_ID, 9))

        kernels = self.gen_kernel_2c_l2(tile_shape, core_shape, all_core_shape, loops_i, np.prod(tile_shape) * self.ele_bytes_var, lid, core_num)
        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(self.gen_jobs_2c_l2(kernels, lid, HUB_TILE_ID, tile_num))
            all_reduce_job.scalar_set([14])

        kernels = self.gen_kernel_2c_l2(rest_tile_shape, rest_core_shape, rest_all_core_shape, loops,
                                        np.prod(tile_shape) * self.ele_bytes_var, lid, core_num)
        rest = all_reduce_job._var_init('rest', SHType.int32, rest_)
        with all_reduce_job._if(rest != 0):
            all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(self.gen_jobs_2c_l2(kernels, lid, HUB_TILE_ID, tile_num))
            all_reduce_job.scalar_set([14])

        all_reduce_job.scalar_wait(False, [14])
        all_reduce_job.set_inter_barrier_semaphore(1, 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def lower_4c1d_tiling(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        all_reduce_job = SHJob()
        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        nranks = 4
        self.nranks = nranks
        steps_nr = Var("step_nr", dtype=SHType.int32)

        in_tensor = self.tensor_in_list[0]
        acclDataType = self.tensor_in_list[1]
        out_tensor = self.tensor_out_list[0]

        # core_num = L2.CORE_NUM
        core_num = 1
        ele_bytes = in_tensor.ele_bytes
        self.ele_bytes_var = all_reduce_job._var_init("ele_bytes_var", SHType.int32, 2)
        all_reduce_job._job(self.init_ele_bytes_var(acclDataType))

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        rank = all_reduce_job._var_init('rank', SHType.int32, (die_id >> 4) & 0xf)

        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 4) // tile_num) // 16) * 16
        limit = 1024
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

        ## fetch en
        if tile_num == 52:
            HUB_TILE_ID = 37
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4
        elif tile_num == 4:
            SEND_HUB_TILE_ID = [3, 3, 2, 2]
            SEND_HUB_TILE_PHY = [0x63, 0x63, 0x62, 0x62]
            SEND_NEAR_TILE_PHY = [0xF4, 0xF4, 0xE4, 0xE4]
            RECV_HUB_TILE_ID = [2, 2, 3, 3]
            RECV_HUB_TILE_PHY = [0x62, 0x62, 0x63, 0x63]
            RECV_NEAR_TILE_PHY = [0xE4, 0xE4, 0xF4, 0xF4]
            ring = [0, 2, 1, 3]
        else:
            assert False, f"tile_num {tile_num} not support!"

        with all_reduce_job._if(rank == 0):
            all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(SEND_HUB_TILE_PHY[0])});\n")
            all_reduce_job._job(self.c4d1_fetch_en(lid, SEND_HUB_TILE_ID[0], 9, SEND_NEAR_TILE_PHY[0], RECV_HUB_TILE_ID[0], 9, RECV_NEAR_TILE_PHY[0]))
        with all_reduce_job._elif(rank == 1):
            all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(SEND_HUB_TILE_PHY[1])});\n")
            all_reduce_job._job(self.c4d1_fetch_en(lid, SEND_HUB_TILE_ID[1], 9, SEND_NEAR_TILE_PHY[1], RECV_HUB_TILE_ID[1], 9, RECV_NEAR_TILE_PHY[1]))
        with all_reduce_job._elif(rank == 2):
            all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(SEND_HUB_TILE_PHY[2])});\n")
            all_reduce_job._job(self.c4d1_fetch_en(lid, SEND_HUB_TILE_ID[2], 9, SEND_NEAR_TILE_PHY[2], RECV_HUB_TILE_ID[2], 9, RECV_NEAR_TILE_PHY[2]))
        with all_reduce_job._elif(rank == 3):
            all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(SEND_HUB_TILE_PHY[3])});\n")
            all_reduce_job._job(self.c4d1_fetch_en(lid, SEND_HUB_TILE_ID[3], 9, SEND_NEAR_TILE_PHY[3], RECV_HUB_TILE_ID[3], 9, RECV_NEAR_TILE_PHY[3]))
        all_reduce_job.scalar_set([14])
        all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        send_hub_tile_id = all_reduce_job._var_init("send_hub_tile_id", SHType.int32, SEND_HUB_TILE_ID[0])
        recv_hub_tile_id = all_reduce_job._var_init("recv_hub_tile_id", SHType.int32, RECV_HUB_TILE_ID[0])
        rank_pos_in_ring = all_reduce_job._var_init("rank_pos_in_ring", SHType.int32, ring[0])
        with all_reduce_job._if(rank == 0):
            all_reduce_job._fn(f"send_hub_tile_id = {SEND_HUB_TILE_ID[0]};\n")
            all_reduce_job._fn(f"recv_hub_tile_id = {RECV_HUB_TILE_ID[0]};\n")
            all_reduce_job._fn(f"rank_pos_in_ring = {ring[0]};\n")
        with all_reduce_job._elif(rank == 1):
            all_reduce_job._fn(f"send_hub_tile_id = {SEND_HUB_TILE_ID[1]};\n")
            all_reduce_job._fn(f"recv_hub_tile_id = {RECV_HUB_TILE_ID[1]};\n")
            all_reduce_job._fn(f"rank_pos_in_ring = {ring[1]};\n")
        with all_reduce_job._elif(rank == 2):
            all_reduce_job._fn(f"send_hub_tile_id = {SEND_HUB_TILE_ID[2]};\n")
            all_reduce_job._fn(f"recv_hub_tile_id = {RECV_HUB_TILE_ID[2]};\n")
            all_reduce_job._fn(f"rank_pos_in_ring = {ring[2]};\n")
        with all_reduce_job._elif(rank == 3):
            all_reduce_job._fn(f"send_hub_tile_id = {SEND_HUB_TILE_ID[3]};\n")
            all_reduce_job._fn(f"recv_hub_tile_id = {RECV_HUB_TILE_ID[3]};\n")
            all_reduce_job._fn(f"rank_pos_in_ring = {ring[3]};\n")

        kernels = self.gen_reduce_scatter_kernel_4c_l2(tile_shape, core_shape, all_core_shape, loops_i,
                                                       np.prod(tile_shape) * self.ele_bytes_var, lid, core_num, rank, rank_pos_in_ring, steps_nr)
        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            with all_reduce_job._for(steps_nr, 0, steps_nr < nranks - 1, 1):
                # with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
                all_reduce_job.scalar_wait(False, [14])
                all_reduce_job._job(self.gen_reduce_scatter_jobs_4c_l2(kernels, lid, send_hub_tile_id, recv_hub_tile_id, tile_num))
                all_reduce_job.scalar_set([14])

        all_reduce_job.scalar_wait(False, [14])
        all_reduce_job.set_inter_barrier_semaphore(1, 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def lower_2c1d_l2(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        tile_addr = in_tensor.addr
        tile_num = self.tensor_in_list[0].tile_map.tile_num

        load_strides = None
        store_strides = None

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr,
                               location=BufferType.TCM,
                               strides=None)
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=load_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=10)

        hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                     dtype=self.dtype,
                                     shape=all_shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=None)

        remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                        dtype=self.dtype,
                                        shape=all_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=None,
                                        inter_addr_id=9)

        data0_l2_all_tensor = SHTensor(
            name='data0_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=tmp_space_0,
            location=BufferType.L2,
            strides=None,
        )

        data1_l2_all_tensor = SHTensor(
            name='data0_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=remote_l2_all_tensor.addr,
            location=remote_l2_all_tensor.loc,
            strides=None,
        )

        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
        )

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=tmp_space_2,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_2,
                                       location=BufferType.L2,
                                       strides=store_strides)

        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=out_tensor.addr,
                                   location=BufferType.TCM,
                                   strides=None)

        ####Gen job
        all_reduce_job = SHJob()

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([0])

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])

        k_write_data_to_other_chip = KlWDMA('write_data_to_other_chip')
        k_write_data_to_other_chip.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_chip.set_head_addr_id(9)  ###### send to C2C tile
        k_write_data_to_other_chip.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_write_data_to_other_chip.set_inter_wbarrier([1])
        k_write_data_to_other_chip.set_inter_sbarrier([11])
        k_write_data_to_other_chip.set_wbarrier([0])
        k_write_data_to_other_chip.set_sbarrier([12])

        # reduce
        k_reduce_data_all_chip = AddKernel('reduce_data_all_chip')
        k_reduce_data_all_chip.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
        k_reduce_data_all_chip.set_inter_wbarrier([11])
        k_reduce_data_all_chip.set_wbarrier([12])
        k_reduce_data_all_chip.set_sbarrier([13])

        k_hub_broadcast_data_to_other_chip = KlWDMA('hub_broadcast_data_to_other_chip')
        k_hub_broadcast_data_to_other_chip.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_chip.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_chip.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_chip.set_wbarrier([13])
        k_hub_broadcast_data_to_other_chip.set_sbarrier([11])

        k_write_data_to_local_chip = KlWDMA('write_data_to_local_chip')
        k_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_chip.set_inter_wbarrier([3])
        k_write_data_to_local_chip.set_wbarrier([5])
        if self.sbarrier is not None:
            k_write_data_to_local_chip.set_sbarrier(self.sbarrier)

        k_hub_write_data_to_local_chip = KlWDMA('hub_write_data_to_local_chip')
        k_hub_write_data_to_local_chip.construct([local_out_l2_tensor], [tile_out_tensor], {})
        # k_hub_write_data_to_local_chip.set_inter_wbarrier([11])
        k_hub_write_data_to_local_chip.set_wbarrier([11])
        if self.sbarrier is not None:
            k_hub_write_data_to_local_chip.set_sbarrier(self.sbarrier)

        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)
        all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        # all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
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
        all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        all_reduce_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        all_reduce_job._fn(k_read_data)

        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job._fn(k_write_data_to_local_chip)

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job.set_cross_die([9])
            all_reduce_job._fn(k_write_data_to_other_chip)
            all_reduce_job._fn(k_reduce_data_all_chip)
            all_reduce_job._fn(k_hub_broadcast_data_to_other_chip)
            all_reduce_job._fn(k_hub_write_data_to_local_chip)

        all_reduce_job.set_inter_barrier_semaphore(1, 1)

        return all_reduce_job

    def lower_2c2d_l2_single_tile(self):
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        tile_addr = in_tensor.addr
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        core_num = 1
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        barriers = [i for i in range(13)]
        inter_barriers = [i for i in range(13)]

        load_strides = None
        store_strides = None

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr,
                               location=BufferType.TCM,
                               strides=None)
        tile_size = tile_tensor.size

        local_l2_tensor = SHTensor(
            name='local_l2_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=tmp_space_0,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        d2d_l2_tensor = SHTensor(name='d2d_l2_tensor',
                                 dtype=self.dtype,
                                 shape=all_shape,
                                 addr=tmp_space_0 + tile_size,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=11)

        die1_l2_tensor = SHTensor(
            name='die1_l2_tensor',
            dtype=self.dtype,
            shape=[2, *all_shape],
            addr=tmp_space_0,
            location=BufferType.L2,
            strides=None,
        )

        c2c_l2_tensor = SHTensor(name='c2c_l2_tensor',
                                 dtype=self.dtype,
                                 shape=[2, *all_shape],
                                 addr=tmp_space_1,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=9)

        remote_l2_tensor = SHTensor(
            name='remote_l2_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=tmp_space_1 + tile_size,
            location=BufferType.L2,
            strides=None,
        )

        die0_l2_tensor = SHTensor(name='die0_l2_tensor',
                                  dtype=self.dtype,
                                  shape=all_shape,
                                  addr=tmp_space_1,
                                  location=BufferType.NOC_L2,
                                  strides=None,
                                  inter_addr_id=11)

        data_remote_tensor = SHTensor(
            name='data_remote_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=tmp_space_1,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data_reduce_tensor = SHTensor(
            name='data_reduce_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=out_tensor.addr,
                                   location=BufferType.TCM,
                                   strides=None,
                                   tcm_region=out_tensor.tcm_region)

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})

        k_d2d_data = KlWDMA('write_data_to_other_die')
        k_d2d_data.construct([local_l2_tensor], [d2d_l2_tensor], {})
        k_d2d_data.set_head_addr_id(11)

        k_c2c_data = KlWDMA('write_data_to_other_chip')
        k_c2c_data.construct([die1_l2_tensor], [c2c_l2_tensor], {})
        k_c2c_data.set_head_addr_id(9)
        k_c2c_data.set_axi_burst_mode(1)

        k_d2d_remote = KlWDMA('write_remote_data_to_other_die')
        k_d2d_remote.construct([remote_l2_tensor], [die0_l2_tensor], {})
        k_d2d_remote.set_head_addr_id(11)

        k_reduce_data_all_die = AddKernel('reduce_data_all_die')
        k_reduce_data_all_die.construct([local_l2_tensor, data_remote_tensor], [data_reduce_tensor], {})

        k_write_data = KlWDMA('k_write_data')
        k_write_data.construct([data_reduce_tensor], [tile_out_tensor], {})

        all_reduce_job = SHJob()
        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)
        all_reduce_job._fn(f"int8_t die_id = GET_DIE_ID();\n")

        die0, die1 = [0, 1]

        HUB_TILE_ID = 0
        HUB_TILE_PHY = 0x14
        NEAR_TILE_PHY = 0XD4  # 0x03
        all_reduce_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")  # C2C
        all_reduce_job._fn(f"SET_ADDR_ID(11, 0x38);\n")  # D2D
        all_reduce_job._fn(f"SET_NPU_C2C_ATU(0, 0x03, 1);\n")
        all_reduce_job.set_cross_die([9, 11])
        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_reduce_job._job(self.c2d2_fetch_en(lid, HUB_TILE_ID, 11, 9, die_id, die1))

        k_read_data.set_sbarrier([barriers[0]])
        all_reduce_job._fn(k_read_data)
        with all_reduce_job._if((die_id & 0xf) == die0):
            all_reduce_job.scalar_wait(True, [inter_barriers[2]])
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[0]);\n")
            all_reduce_job.scalar_set([barriers[1]])
            k_d2d_data.set_wbarrier([barriers[0], barriers[1]])
            k_d2d_data.set_sbarrier([barriers[2]])
            k_d2d_data.set_inter_sbarrier([inter_barriers[4]])
            all_reduce_job._fn(k_d2d_data)
            all_reduce_job.scalar_wait(False, [barriers[2]])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.set_scalar_addr_id(11)
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[6]])
            all_reduce_job.scalar_wait(True, [inter_barriers[7]])
            all_reduce_job.scalar_set([barriers[5]])
        with all_reduce_job._if((die_id & 0xf) == die1):
            all_reduce_job.scalar_wait(False, [barriers[0]])
            all_reduce_job.set_scalar_addr_id(11)
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[2]])
            all_reduce_job.set_scalar_addr_id(9)
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[3]])
            k_c2c_data.set_inter_wbarrier([inter_barriers[3], inter_barriers[4]])
            k_c2c_data.set_inter_sbarrier([inter_barriers[5]])
            all_reduce_job._fn(k_c2c_data)
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[0]);\n")
            all_reduce_job.scalar_set([barriers[3]])
            k_d2d_remote.set_wbarrier([barriers[3]])
            k_d2d_remote.set_sbarrier([barriers[4], barriers[5]])
            k_d2d_remote.set_inter_wbarrier([inter_barriers[5], inter_barriers[6]])
            k_d2d_remote.set_inter_sbarrier([inter_barriers[7]])
            all_reduce_job._fn(k_d2d_remote)
            all_reduce_job.scalar_wait(False, [barriers[4]])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
        k_reduce_data_all_die.set_wbarrier([barriers[5]])
        k_reduce_data_all_die.set_sbarrier([barriers[6]])
        all_reduce_job._fn(k_reduce_data_all_die)
        k_write_data.set_wbarrier([barriers[6]])
        k_write_data.set_sbarrier(self.sbarrier)
        all_reduce_job._fn(k_write_data)
        # all_reduce_job.scalar_set(self.sbarrier)
        return all_reduce_job

    def lower_2c2d_l2(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        if tile_num == 1:
            return self.lower_2c2d_l2_single_tile()
        else:
            assert False, f"tile num {tile_num} not support!"

    def lower_2c1d(self, job):
        mode = 1
        if mode == 1:
            job._job(self.lower_2c1d_tiling())
        else:
            job._job(self.lower_2c1d_l2())
        return job

    def lower_4c1d(self, job):
        mode = 1
        if mode == 1:
            job._job(self.lower_4c1d_tiling())
        else:
            pass
        return job

    def lower_2c2d(self, job):
        job._job(self.lower_2c2d_l2())
        return job

    def lower(self):
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        self.dtype = self.tensor_in_list[0].dtype
        self.opType = self.tensor_in_list[2]
        if self.attrs['server_chip_die_info'][1] == 2:
            if self.attrs['server_chip_die_info'][2] == 1:
                return self.lower_2c1d(job)
            elif self.attrs['server_chip_die_info'][2] == 2:
                return self.lower_2c2d(job)
            else:
                assert False, f"2 chip {self.attrs['server_chip_die_info'][2]} die Not Support!"
        if self.attrs['server_chip_die_info'][1] == 4:
            if self.attrs['server_chip_die_info'][2] == 1:
                return self.lower_4c1d(job)
            else:
                assert False, f"4 chip {self.attrs['server_chip_die_info'][2]} die Not Support!"
        else:
            assert False, 'Not Support!'
