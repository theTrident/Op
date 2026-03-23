import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, L2, ParallelDataMap
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, KlTDMA

NET_SYNC_FLAG = False


class C2CSendReceiveTask(SHTask):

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

    def global_sync(self, lid, HUB_TILE_ID, noc_id, barrier1, barrier2):
        job = SHJob()
        with job._if(lid == HUB_TILE_ID):
            job.set_scalar_addr_id(6)
            job.scalar_wait(True, [barrier1])
            job.scalar_set_inter_barrier([barrier2])
        with job._else():
            job.set_scalar_addr_id(noc_id)
            # job._fn(f"SCALAR_REPORT_ERR_STAT();\n")
            job.scalar_set_inter_barrier([barrier1])
            job.scalar_wait(True, [barrier2])
        return job

    def lower_2c1d_tcm(self):
        # CHIP0 -> CHIP1, multi tile  TCM
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        tcm_space1 = self.tensor_out_list[1].addr
        tcm_region1 = self.tensor_out_list[1].tcm_region
        # tcm_space2 = self.tensor_out_list[2].addr
        # tcm_region2 = self.tensor_out_list[2].tcm_region
        tcm_space2 = tcm_space1
        tcm_region2 = tcm_region1

        CHIP0 = self.attrs['C2C_from'][0]
        CHIP1 = self.attrs['C2C_to'][0]

        dtype = in_tensor.dtype
        ele_bytes = self.tensor_in_list[0].ele_bytes
        core_num = L2.CORE_NUM
        tile_num = self.tensor_in_list[0].tile_map.tile_num

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        lid = Var('lid', SHType.int32)

        ###Gen Tensor & Kernel
        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_tcm_tensor = SHTensor(name='local_tcm_tensor',
                                    dtype=self.dtype,
                                    shape=tile_tensor.shape,
                                    addr=tcm_space1 + offset,
                                    location=BufferType.TCM,
                                    strides=None,
                                    tcm_region=tcm_region1)

        hub_tcm_tensor = SHTensor(name='hub_tcm_tensor',
                                  dtype=self.dtype,
                                  shape=tile_tensor.shape,
                                  addr=tcm_space1 + offset,
                                  location=BufferType.NOC_TCM,
                                  strides=None,
                                  tcm_region=tcm_region1,
                                  inter_addr_id=10)

        hub_tcm_all_tensor = SHTensor(name='hub_tcm_all_tensor',
                                      dtype=self.dtype,
                                      shape=all_shape,
                                      addr=tcm_space1,
                                      location=BufferType.TCM,
                                      strides=None,
                                      tcm_region=local_tcm_tensor.tcm_region)

        remote_tcm_all_tensor = SHTensor(name='remote_tcm_tensor',
                                         dtype=self.dtype,
                                         shape=all_shape,
                                         addr=tcm_space2,
                                         location=BufferType.NOC_TCM,
                                         strides=None,
                                         tcm_region=tcm_region2,
                                         inter_addr_id=9)

        remote_tcm_tensor = SHTensor(name='remote_tcm_tensor',
                                     dtype=self.dtype,
                                     shape=tile_tensor.shape,
                                     addr=offset + remote_tcm_all_tensor.addr,
                                     location=BufferType.NOC_TCM,
                                     strides=None,
                                     tcm_region=remote_tcm_all_tensor.tcm_region,
                                     inter_addr_id=10)

        remote_hub_tcm_tensor = SHTensor(
            name='remote_hub_tcm_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=offset + remote_tcm_all_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=remote_tcm_all_tensor.tcm_region,
        )

        broadcast_tcm_tensor = SHTensor(
            name='broadcast_tcm_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=out_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=out_tensor.tcm_region,
        )

        k_hub_data_to_tmpspce = KlTDMA('hub_data_to_hub_tmpspce')
        k_hub_data_to_tmpspce.construct([tile_tensor], [local_tcm_tensor], {})
        k_hub_data_to_tmpspce.set_sbarrier([1])

        k_write_data_to_hub = KlTDMA('write_data_to_hub')
        k_write_data_to_hub.construct([tile_tensor], [hub_tcm_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)
        k_write_data_to_hub.set_inter_sbarrier([13])
        if self.sbarrier is not None:
            k_write_data_to_hub.set_sbarrier(self.sbarrier)

        k_send_data = KlTDMA('write_data_to_other_chip')
        k_send_data.construct([hub_tcm_all_tensor], [remote_tcm_all_tensor], {})
        k_send_data.set_head_addr_id(9)  #### remote chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_send_data.set_wbarrier([1])
        k_send_data.set_inter_wbarrier([13])
        k_send_data.set_inter_sbarrier([14])
        if self.sbarrier is not None:
            k_send_data.set_sbarrier(self.sbarrier)

        hub_data_to_out_addr = KlTDMA('hub_data_to_out_addr')
        hub_data_to_out_addr.construct([remote_hub_tcm_tensor], [broadcast_tcm_tensor], {})  ##### Hub tmp addr to out addr
        # hub_data_to_out_addr.set_inter_wbarrier([14])
        if self.sbarrier is not None:
            hub_data_to_out_addr.set_sbarrier(self.sbarrier)

        hub_broadcast_data_to_other_tile = KlTDMA('hub_broadcast_data_to_other_tile')
        hub_broadcast_data_to_other_tile.construct([remote_tcm_tensor], [broadcast_tcm_tensor], {})  ##### Hub tile to other tile
        hub_broadcast_data_to_other_tile.set_head_addr_id(10)
        hub_broadcast_data_to_other_tile.set_inter_wbarrier([12])
        if self.sbarrier is not None:
            hub_broadcast_data_to_other_tile.set_sbarrier(self.sbarrier)

        ####Gen job
        c2c_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            c2c_job.loading_variable(vars_list, self.vars_address)
        die_id = Var('die_id', SHType.int32)
        c2c_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        c2c_job.set_inter_barrier_semaphore(13, tile_num - 1)
        if tile_num == 52:
            HUB_TILE_ID = 32  # tile phy 0x62
            HUB_TILE_PHY = 0x62
            NEAR_TILE_PHY = 0X72
        elif tile_num == 4:
            HUB_TILE_ID = 2  # tile phy 0x63
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4
        else:
            assert False, f"tile_num {tile_num} not support!"
        c2c_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        c2c_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        c2c_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP0):
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job._fn(k_write_data_to_hub)
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job._fn(k_hub_data_to_tmpspce)
                c2c_job.set_cross_die([9])
                c2c_job._fn(k_send_data)
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.scalar_wait(True, [14])
                c2c_job.set_scalar_addr_id(6)
                c2c_job.scalar_set_inter_barrier([12])
                c2c_job._fn(hub_data_to_out_addr)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job._fn(hub_broadcast_data_to_other_tile)
        c2c_job.set_inter_barrier_semaphore(13, 1)
        # with c2c_job._else():
        #     c2c_job.scalar_set(self.sbarrier)
        return c2c_job

    def lower_2c1d_l2(self):
        # CHIP0 -> CHIP1, multi tile L2
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        CHIP0 = self.attrs['C2C_from'][0]
        CHIP1 = self.attrs['C2C_to'][0]

        tmp_space_0 = 0x0
        tmp_space_1 = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2

        dtype = in_tensor.dtype
        ele_bytes = self.tensor_in_list[0].ele_bytes
        core_num = L2.CORE_NUM
        tile_num = self.tensor_in_list[0].tile_map.tile_num

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        lid = Var('lid', SHType.int32)

        ###Gen Tensor & Kernel
        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
            addr=in_tensor.addr,
            tcm_region=in_tensor.tcm_region,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size
        local_l2_tensor = SHTensor(name='local_l2_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=None)
        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([0])

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=10)
        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([3])
        k_write_data_to_hub.set_inter_sbarrier([1])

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
        k_send_data = KlWDMA('write_data_to_other_die')
        k_send_data.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_send_data.set_head_addr_id(9)  ###### send to other chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_send_data.set_wbarrier([0])
        k_send_data.set_inter_wbarrier([1])
        k_send_data.set_inter_sbarrier([2])
        k_send_data.set_sbarrier([3])

        broadcast_addr = tmp_space_1
        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=broadcast_addr,
            location=BufferType.L2,
            strides=None,
        )
        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=broadcast_addr,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)
        k_hub_broadcast_data_to_other_tile = KlWDMA('hub_broadcast_data_to_other_tile')
        k_hub_broadcast_data_to_other_tile.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_tile.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_tile.set_inter_wbarrier([2])
        k_hub_broadcast_data_to_other_tile.set_inter_sbarrier([4])
        k_hub_broadcast_data_to_other_tile.set_sbarrier([5])

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_1,
                                       location=BufferType.L2,
                                       strides=None)

        tile_out_tensor = SHTensor(
            name='tile_out_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=out_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=out_tensor.tcm_region,
        )
        k_write_data_to_out_addr = KlWDMA('write_data_to_out_addr')
        k_write_data_to_out_addr.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_out_addr.set_wbarrier([5])
        # k_write_data_to_out_addr.set_sbarrier([6])
        if self.sbarrier is not None:
            k_write_data_to_out_addr.set_sbarrier(self.sbarrier)

        c2c_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            c2c_job.loading_variable(vars_list, self.vars_address)

        die_id = Var('die_id', SHType.int32)
        c2c_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        c2c_job.set_inter_barrier_semaphore(1, tile_num - 1)
        if tile_num == 52:
            HUB_TILE_ID = 32  # tile phy 0x62
            HUB_TILE_PHY = 0x62
            NEAR_TILE_PHY = 0X72
        elif tile_num == 4:
            HUB_TILE_ID = 2  # tile phy 0x63
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4
        else:
            assert False, f"tile_num {tile_num} not support!"
        c2c_job._fn(f"SET_ADDR_ID(10, {hex(HUB_TILE_PHY)});\n")
        c2c_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        c2c_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP0):
            c2c_job._fn(k_read_data)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job._fn(k_write_data_to_hub)
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.set_cross_die([9])
                c2c_job._fn(k_send_data)
            c2c_job.scalar_wait(False, [3])
            if self.sbarrier is not None:
                c2c_job.scalar_set(self.sbarrier)
            # c2c_job.scalar_set([6])
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job._fn(k_hub_broadcast_data_to_other_tile)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job.scalar_wait(True, [4])
                c2c_job.scalar_set([5])
            c2c_job._fn(k_write_data_to_out_addr)
        # c2c_job.scalar_wait(False, [6])
        # if self.sbarrier is not None:
        #     c2c_job.scalar_set(self.sbarrier)
        c2c_job.set_inter_barrier_semaphore(1, 1)
        return c2c_job

    def gen_kernel_2c1d_l2(self, tile_shape, loops_i, loops_size, lid):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = 0x0
        tmp_space_1 = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        lid = Var('lid', SHType.int32)

        ###Gen Tensor & Kernel
        kernels = {}

        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
            addr=in_tensor.addr + loops_i * loops_size,
            tcm_region=in_tensor.tcm_region,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size
        local_l2_tensor = SHTensor(name='local_l2_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=None)
        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        kernels['k_read_data'] = k_read_data

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=10)
        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        kernels['k_write_data_to_hub'] = k_write_data_to_hub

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
        k_send_data = KlWDMA('write_data_to_other_die')
        k_send_data.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_send_data.set_head_addr_id(9)  ###### send to other chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        kernels['k_send_data'] = k_send_data

        broadcast_addr = tmp_space_1
        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=broadcast_addr,
            location=BufferType.L2,
            strides=None,
        )
        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=broadcast_addr,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)
        k_hub_broadcast_data_to_other_tile = KlWDMA('hub_broadcast_data_to_other_tile')
        k_hub_broadcast_data_to_other_tile.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_tile.set_head_addr_id(6)  ##### Hub tile broadcast
        kernels['k_hub_broadcast_data_to_other_tile'] = k_hub_broadcast_data_to_other_tile

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_1,
                                       location=BufferType.L2,
                                       strides=None)

        tile_out_tensor = SHTensor(
            name='tile_out_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=out_tensor.addr + loops_i * loops_size,
            location=BufferType.TCM,
            strides=None,
            tcm_region=out_tensor.tcm_region,
        )
        k_write_data_to_out_addr = KlWDMA('write_data_to_out_addr')
        k_write_data_to_out_addr.construct([local_out_l2_tensor], [tile_out_tensor], {})
        kernels['k_write_data_to_out_addr'] = k_write_data_to_out_addr

        return kernels

    def gen_kernel_2c1d_l2_v2(self, tile_shape, core_shape, all_core_shape, loops_i, loops_size, lid, core_num):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        ele_bytes = in_tensor.ele_bytes
        tile_addr = in_tensor.addr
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
        tmp_space_1 = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2

        all_shape = in_tensor.shape
        # tile_shape = (1, np.prod(in_tensor.shape[1:]))

        ###Gen Tensor & Kernel
        tile_tensor = in_tensor.clone(name='send_tcm_tensor',
                                      shape=tile_shape,
                                      addr=in_tensor.addr + loops_i * loops_size,
                                      tcm_region=in_tensor.tcm_region,
                                      strides=None)

        tile_size = tile_tensor.size
        offset = lid * tile_size
        local_l2_tensor = SHTensor(name='local_l2_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0 + offset,
                                   location=BufferType.L2,
                                   strides=store_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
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

        broadcast_addr = tmp_space_1
        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_core_shape,
            addr=broadcast_addr,
            location=BufferType.L2,
            strides=None,
        )

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_core_shape,
                                           addr=broadcast_addr,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_1,
                                       location=BufferType.L2,
                                       strides=None)

        tile_out_tensor = SHTensor(
            name='tile_out_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=out_tensor.addr + loops_i * loops_size,
            location=BufferType.TCM,
            strides=store_strides,
            tcm_region=out_tensor.tcm_region,
        )

        #### Gen job
        kernels = {}

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        kernels['k_read_data'] = k_read_data

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(10)  ###### to HUB tile 0
        kernels['k_write_data_to_hub'] = k_write_data_to_hub

        k_send_data = KlWDMA('write_data_to_other_die')
        k_send_data.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_send_data.set_head_addr_id(9)  ###### send to other chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        kernels['k_send_data'] = k_send_data

        k_hub_broadcast_data_to_other_tile = KlWDMA('hub_broadcast_data_to_other_tile')
        k_hub_broadcast_data_to_other_tile.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_tile.set_head_addr_id(6)  ##### Hub tile broadcast
        kernels['k_hub_broadcast_data_to_other_tile'] = k_hub_broadcast_data_to_other_tile

        k_write_data_to_out_addr = KlWDMA('write_data_to_out_addr')
        k_write_data_to_out_addr.construct([local_out_l2_tensor], [tile_out_tensor], {})
        kernels['k_write_data_to_out_addr'] = k_write_data_to_out_addr

        return kernels

    def gen_jobs_2c1d_l2(self, kernels, die_id, lid, HUB_TILE_ID, CHIP):
        k_read_data = kernels['k_read_data']
        k_write_data_to_hub = kernels['k_write_data_to_hub']
        k_send_data = kernels['k_send_data']
        k_hub_broadcast_data_to_other_tile = kernels['k_hub_broadcast_data_to_other_tile']
        k_write_data_to_out_addr = kernels['k_write_data_to_out_addr']

        CHIP0 = self.attrs['C2C_from'][0]
        CHIP1 = self.attrs['C2C_to'][0]

        c2c_job = SHJob()
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP0):
            k_read_data.set_sbarrier([0])
            c2c_job._fn(k_read_data)
            with c2c_job._if(lid != HUB_TILE_ID):
                k_write_data_to_hub.set_wbarrier([0])
                k_write_data_to_hub.set_sbarrier([3])
                k_write_data_to_hub.set_inter_sbarrier([1])
                c2c_job._fn(k_write_data_to_hub)
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.set_cross_die([9])
                k_send_data.set_wbarrier([0])
                k_send_data.set_inter_wbarrier([1])
                k_send_data.set_inter_sbarrier([2])
                k_send_data.set_sbarrier([3])
                c2c_job._fn(k_send_data)
            c2c_job.scalar_wait(False, [3])
            c2c_job.scalar_set([6])
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
            with c2c_job._if(lid == HUB_TILE_ID):
                k_hub_broadcast_data_to_other_tile.set_inter_wbarrier([2])
                k_hub_broadcast_data_to_other_tile.set_inter_sbarrier([4])
                k_hub_broadcast_data_to_other_tile.set_sbarrier([5])
                c2c_job._fn(k_hub_broadcast_data_to_other_tile)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job.scalar_wait(True, [4])
                c2c_job.scalar_set([5])
            k_write_data_to_out_addr.set_wbarrier([5])
            k_write_data_to_out_addr.set_sbarrier([6])
            c2c_job._fn(k_write_data_to_out_addr)
        c2c_job.scalar_wait(False, [6])
        return c2c_job

    def gen_jobs_2c1d_l2_v2(self, kernels, die_id, lid, HUB_TILE_ID, CHIP):
        # improve sync
        k_read_data = kernels['k_read_data']
        k_write_data_to_hub = kernels['k_write_data_to_hub']
        k_send_data = kernels['k_send_data']
        k_hub_broadcast_data_to_other_tile = kernels['k_hub_broadcast_data_to_other_tile']
        k_write_data_to_out_addr = kernels['k_write_data_to_out_addr']

        CHIP0 = self.attrs['C2C_from'][0]
        CHIP1 = self.attrs['C2C_to'][0]

        c2c_job = SHJob()
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP0):
            k_read_data.set_sbarrier([0])
            c2c_job._fn(k_read_data)
            with c2c_job._if(lid != HUB_TILE_ID):
                k_write_data_to_hub.set_wbarrier([0])
                k_write_data_to_hub.set_sbarrier([3])
                k_write_data_to_hub.set_inter_sbarrier([1])
                k_write_data_to_hub.set_inter_wbarrier([3])
                c2c_job._fn(k_write_data_to_hub)
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.set_scalar_addr_id(6)
                c2c_job.scalar_set_inter_barrier([3])
                k_send_data.set_wbarrier([0])
                k_send_data.set_inter_wbarrier([1, 4])
                k_send_data.set_inter_sbarrier([2])
                k_send_data.set_sbarrier([3])
                c2c_job._fn(k_send_data)
            c2c_job.scalar_wait(False, [3])
            c2c_job.scalar_set([6])
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.scalar_set_dnoc_inter_barrier([4])
                k_hub_broadcast_data_to_other_tile.set_inter_wbarrier([2, 1])
                k_hub_broadcast_data_to_other_tile.set_inter_sbarrier([4])
                k_hub_broadcast_data_to_other_tile.set_sbarrier([5])
                c2c_job._fn(k_hub_broadcast_data_to_other_tile)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job.set_scalar_addr_id(10)
                c2c_job.scalar_set_inter_barrier([1])
                c2c_job.scalar_wait(True, [4])
                c2c_job.scalar_set([5])
            k_write_data_to_out_addr.set_wbarrier([5])
            k_write_data_to_out_addr.set_sbarrier([6])
            c2c_job._fn(k_write_data_to_out_addr)
        c2c_job.scalar_wait(False, [6])
        return c2c_job

    def lower_2c1d_tiling(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        # core_num = L2.CORE_NUM
        core_num = 1
        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2) // tile_num) // 16) * 16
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
        c2c_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            c2c_job.loading_variable(vars_list, self.vars_address)

        die_id = Var('die_id', SHType.int32)
        c2c_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        c2c_job.set_inter_barrier_semaphore(1, tile_num - 1)
        # sync_barrier = 9
        # c2c_job.set_inter_barrier_semaphore(sync_barrier, tile_num-1)
        noc_id = 10
        if tile_num == 52:
            HUB_TILE_ID = 37
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4  # 0X73
        elif tile_num == 4:
            HUB_TILE_ID = 2
            HUB_TILE_PHY = 0x63
            NEAR_TILE_PHY = 0XF4  # 0X73
        else:
            assert False, f"tile_num {tile_num} not support!"
        c2c_job._fn(f"SET_ADDR_ID({noc_id}, {hex(HUB_TILE_PHY)});\n")
        c2c_job._fn(f"SET_ADDR_ID(9, {hex(NEAR_TILE_PHY)});\n")
        c2c_job._fn(f"SET_NPU_C2C_ATU(0, 0x73, 3);\n")

        c2c_job.scalar_set([14])

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            c2c_job._job(self.c2d1_fetch_en(lid, HUB_TILE_ID, 9))

        CHIP1 = self.attrs['C2C_to'][0]
        if NET_SYNC_FLAG:
            with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
                c2c_job._fn(f"while(GET_CUSTOM_REG(2)==1){{}};\n")
                c2c_job._fn(f"SET_CUSTOM_REG(2, 1);\n")

        # kernels = self.gen_kernel_2c1d_l2(tile_shape, loops_i, np.prod(tile_shape)*ele_bytes, lid)
        kernels = self.gen_kernel_2c1d_l2_v2(tile_shape, core_shape, all_core_shape, loops_i, np.prod(tile_shape) * ele_bytes, lid, core_num)
        loops = c2c_job._var_init('loops', SHType.int32, loops_)
        with c2c_job._for(loops_i, 0, loops_i < loops, 1):
            c2c_job.scalar_wait(False, [14])
            # c2c_job._job(self.gen_jobs_2c1d_l2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            c2c_job._job(self.gen_jobs_2c1d_l2_v2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            # c2c_job._job(self.global_sync(lid, HUB_TILE_ID, noc_id, sync_barrier, 8))
            c2c_job.scalar_set([14])

        # kernels = self.gen_kernel_2c1d_l2(rest_tile_shape, loops, np.prod(tile_shape)*ele_bytes, lid)
        kernels = self.gen_kernel_2c1d_l2_v2(rest_tile_shape, rest_core_shape, rest_all_core_shape, loops,
                                             np.prod(rest_tile_shape) * ele_bytes, lid, core_num)
        rest = c2c_job._var_init('rest', SHType.int32, rest_)
        with c2c_job._if(rest != 0):
            c2c_job.scalar_wait(False, [14])
            # c2c_job._job(self.gen_jobs_2c1d_l2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            c2c_job._job(self.gen_jobs_2c1d_l2_v2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            # c2c_job._job(self.global_sync(lid, HUB_TILE_ID, noc_id, sync_barrier, 8))
            c2c_job.scalar_set([14])

        c2c_job.scalar_wait(False, [14])
        c2c_job.set_inter_barrier_semaphore(1, 1)
        # c2c_job.set_inter_barrier_semaphore(sync_barrier, 1)

        if self.sbarrier is not None:
            c2c_job.scalar_set(self.sbarrier)

        return c2c_job

    def lower_2c1d(self):
        mode = 1
        if mode == 1:
            return self.lower_2c1d_tiling()
        elif mode == 2:
            return self.lower_2c1d_tcm()
        else:
            return self.lower_2c1d_l2()

    def lower(self):
        self.dtype = self.tensor_in_list[0].dtype
        if self.attrs['server_chip_die_info'][1] == 2:
            if self.attrs['server_chip_die_info'][2] == 1:
                return self.lower_2c1d()
            elif self.attrs['server_chip_die_info'][2] == 2:
                return self.lower_2c1d()
            else:
                assert False, 'Not Support now!'
        else:
            assert False, 'Not Support now!'
