import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, L2
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, KlTDMA


class C2CBaseTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def lower_(self):
        # CHIP0 <-> CHIP1
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]

        out_tensor = self.tensor_out_list[0]

        dtype = in_tensor.dtype

        ###Gen L2 Buffer
        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=SHType.bf16,
                                   shape=in_tensor.shape,
                                   addr=0x0,
                                   location=BufferType.L2,
                                   strides=None)

        remote_l2_tensor = SHTensor(name='remote_l2_tensor',
                                    dtype=SHType.bf16,
                                    shape=in_tensor.shape,
                                    addr=0x50000,
                                    location=BufferType.NOC_L2,
                                    strides=None,
                                    inter_addr_id=9)

        local_l2_new_tensor = SHTensor(name='local_l2_tensor',
                                       dtype=SHType.bf16,
                                       shape=in_tensor.shape,
                                       addr=0x50000,
                                       location=BufferType.L2,
                                       strides=None)

        ###C2C tile-port     ##0x3    0x72    0x73
        ###C2C receive_tile  ## 2       32      31
        ### chip 0 pcie 0x03  -> to chip 1 tile 0x13 (logic tile 2)
        ### chip 0 pcie 0x72  -> to chip 1 tile 0x62 (logic tile 32)
        ### chip 0 pcie 0x73  -> to chip 1 tile 0x63 (logic tile 31)

        ####Gen job
        c2c_job = SHJob()

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([in_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([1])

        k_send_data = KlWDMA('write_data_to_other_chip')
        k_send_data.construct([local_l2_tensor], [remote_l2_tensor], {})
        k_send_data.set_head_addr_id(9)  #### remote chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_send_data.set_wbarrier([1])
        k_send_data.set_inter_sbarrier([2])
        k_send_data.set_sbarrier([3])

        k_store_data = KlWDMA('write_data_to_local_die')
        k_store_data.construct([local_l2_new_tensor], [out_tensor], {})
        k_store_data.set_inter_wbarrier([2])
        k_store_data.set_wbarrier([3])
        k_store_data.set_sbarrier([15])

        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)
        c2c_job._fn(f"int32_t die_id = GET_DIE_ID();\n")

        HUB_TILE_ID = 32
        with c2c_job._if(lid == HUB_TILE_ID):
            c2c_job._fn(f"SET_ADDR_ID(9, 0x72);\n")
            c2c_job._fn(k_read_data)
            c2c_job._fn(k_send_data)
            c2c_job._fn(k_store_data)
        with c2c_job._if(lid != HUB_TILE_ID):
            c2c_job.scalar_set([15])

        return c2c_job

    def lower_(self):
        # CHIP0 -> CHIP1  1tile  L2
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]

        out_tensor = self.tensor_out_list[0]

        dtype = in_tensor.dtype

        ###Gen L2 Buffer
        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=SHType.bf16,
                                   shape=in_tensor.shape,
                                   addr=0x0,
                                   location=BufferType.L2,
                                   strides=None)

        remote_l2_tensor = SHTensor(name='remote_l2_tensor',
                                    dtype=SHType.bf16,
                                    shape=in_tensor.shape,
                                    addr=0x50000,
                                    location=BufferType.NOC_L2,
                                    strides=None,
                                    inter_addr_id=9)

        local_l2_new_tensor = SHTensor(name='local_l2_tensor',
                                       dtype=SHType.bf16,
                                       shape=in_tensor.shape,
                                       addr=0x50000,
                                       location=BufferType.L2,
                                       strides=None)

        ####Gen job
        c2c_job = SHJob()

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([in_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([1])

        k_send_data = KlWDMA('write_data_to_other_chip')
        k_send_data.construct([local_l2_tensor], [remote_l2_tensor], {})
        k_send_data.set_head_addr_id(9)  #### remote chip
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_send_data.set_wbarrier([1])
        k_send_data.set_inter_sbarrier([2])
        # k_send_data.set_sbarrier([3])

        k_store_data = KlWDMA('write_data_to_local_die')
        k_store_data.construct([local_l2_new_tensor], [out_tensor], {})
        k_store_data.set_inter_wbarrier([2])
        # k_store_data.set_wbarrier([3])
        k_store_data.set_sbarrier([15])

        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)
        c2c_job._fn(f"int8_t die_id = GET_DIE_ID();\n")

        HUB_TILE_ID = 32
        with c2c_job._if(((die_id >> 4) & 0xf) == 0):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job._fn(f"SET_ADDR_ID(9, 0x72);\n")
                c2c_job._fn(k_read_data)
                c2c_job._fn(k_send_data)
                c2c_job.scalar_set([15])
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job.scalar_set([15])
        with c2c_job._elif(((die_id >> 4) & 0xf) == 1):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job._fn(k_store_data)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job.scalar_set([15])
        with c2c_job._else():
            c2c_job.scalar_set(self.sbarrier)
        return c2c_job

    def lower(self):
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

        CHIP0 = self.attrs['C2C_from']
        CHIP1 = self.attrs['C2C_to']

        tmp_space_0 = 0x0
        tmp_space_1 = 0x50000
        tmp_space_2 = 0x80000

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
                                    dtype=SHType.bf16,
                                    shape=tile_tensor.shape,
                                    addr=tcm_space1 + offset,
                                    location=BufferType.TCM,
                                    strides=None,
                                    tcm_region=tcm_region1)

        hub_tcm_tensor = SHTensor(name='hub_tcm_tensor',
                                  dtype=SHType.bf16,
                                  shape=tile_tensor.shape,
                                  addr=tcm_space1 + offset,
                                  location=BufferType.NOC_TCM,
                                  strides=None,
                                  tcm_region=tcm_region1,
                                  inter_addr_id=10)

        hub_tcm_all_tensor = SHTensor(name='hub_tcm_all_tensor',
                                      dtype=SHType.bf16,
                                      shape=all_shape,
                                      addr=tcm_space1,
                                      location=BufferType.TCM,
                                      strides=None,
                                      tcm_region=local_tcm_tensor.tcm_region)

        remote_tcm_all_tensor = SHTensor(name='remote_tcm_tensor',
                                         dtype=SHType.bf16,
                                         shape=all_shape,
                                         addr=tcm_space2,
                                         location=BufferType.NOC_TCM,
                                         strides=None,
                                         tcm_region=tcm_region2,
                                         inter_addr_id=9)

        remote_tcm_tensor = SHTensor(name='remote_tcm_tensor',
                                     dtype=SHType.bf16,
                                     shape=tile_tensor.shape,
                                     addr=offset + remote_tcm_all_tensor.addr,
                                     location=BufferType.NOC_TCM,
                                     strides=None,
                                     tcm_region=remote_tcm_all_tensor.tcm_region,
                                     inter_addr_id=10)

        remote_hub_tcm_tensor = SHTensor(
            name='remote_hub_tcm_tensor',
            dtype=SHType.bf16,
            shape=tile_tensor.shape,
            addr=offset + remote_tcm_all_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=remote_tcm_all_tensor.tcm_region,
        )

        broadcast_tcm_tensor = SHTensor(
            name='broadcast_tcm_tensor',
            dtype=SHType.bf16,
            shape=tile_tensor.shape,
            addr=out_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=out_tensor.tcm_region,
        )

        ####Gen job
        c2c_job = SHJob()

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
        k_send_data.set_axi_burst_mode(1)  # !! C2C use single mode !!
        k_send_data.set_head_addr_id(9)  #### remote chip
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

        die_id = Var('die_id', SHType.int32)
        c2c_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        c2c_job.set_inter_barrier_semaphore(13, tile_num - 1)
        c2c_job._fn(f"SET_ADDR_ID(10, 0x62);\n")
        c2c_job._fn(f"SET_ADDR_ID(9, 0x72);\n")

        HUB_TILE_ID = 32  # tile phy 0x62
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP0):
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job._fn(k_write_data_to_hub)
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job._fn(k_hub_data_to_tmpspce)
                c2c_job._fn(k_send_data)
        with c2c_job._if(((die_id >> 4) & 0xf) == CHIP1):
            with c2c_job._if(lid == HUB_TILE_ID):
                c2c_job.scalar_wait(True, [14])
                c2c_job.set_scalar_addr_id(6)
                c2c_job.scalar_set_inter_barrier([12])
                c2c_job._fn(hub_data_to_out_addr)
            with c2c_job._if(lid != HUB_TILE_ID):
                c2c_job._fn(hub_broadcast_data_to_other_tile)
        return c2c_job
