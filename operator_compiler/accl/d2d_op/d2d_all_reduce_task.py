import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, ParallelDataMap, L2, ParallelDataMap
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA, KlTDMA, AddKernel


class D2DAllReduceTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def c1d2_fetch_en(self, lid, center_tile, communication_id):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(communication_id)
            job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(1, 0);\n")
        return job

    def c1dn_fetch_en(self, lid, center_tile, communication_id, die_id, die_num):
        job = SHJob()
        with job._if(lid == center_tile):
            # with job._if((die_id&0xF) == 0):
            #     job.set_scalar_addr_id(communication_id)
            #     # set custom[1] to next die: die startup sync start
            #     job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            #     job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            #     job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            #     job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            #     job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            #     job._fn(f"SET_CUSTOM_REG(1, 0);\n")
            #     # set custom[1] to next die: die startup sync done, start new sync for work
            #     job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            #     job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            #     job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            #     job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            # with job._else():
            #     # wait sync start
            #     job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            #     job._fn(f"SET_CUSTOM_REG(1, 0);\n")
            #     job.set_scalar_addr_id(communication_id)
            #     # set custom[1] to next die: sync continue
            #     job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            #     job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            #     job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            #     job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            #     job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            #     job._fn(f"SET_CUSTOM_REG(1, 0);\n")
            #     # set custom[1] to next die: sync done, start work
            #     job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            #     job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            #     job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            #     job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")

            # simplify version
            with job._if((die_id & 0xF) != 0):
                # other die wait sync start
                job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
                job._fn(f"SET_CUSTOM_REG(1, 0);\n")
            job.set_scalar_addr_id(communication_id)
            # set custom[1] to next die: sync start
            job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(1, 0);\n")
            # set custom[1] to next die : sync done, start work
            with job._if((die_id & 0xF) != die_num - 1):  # last die can't send twice
                job.set_scalar_addr_id(communication_id)
                job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
                job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[{center_tile}]);\n")
                job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
                job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
        return job

    def gen_kernel_2d_l2_v3(self, tmp_addr_list, tile_shape, all_shape, core_shape, all_core_shape, loops_i, loops_size, lid, core_num, barriers,
                            inter_barriers):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0, tmp_space_1, tmp_space_2, tmp_space_3, tmp_space_4, tmp_space_5 = tmp_addr_list

        ele_bytes = in_tensor.ele_bytes
        tile_addr = in_tensor.addr
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        split_num = 2
        split_all_shape = [all_shape[0], all_shape[1] // split_num]
        split_tile_shape = [tile_shape[0], tile_shape[1] // split_num]

        data_strides = [
            [
                (np.prod(core_shape) * ele_bytes // L2.DMA_UNITS) // split_num,
                core_num,
                split_num,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                tmp_space_1 // L2.DMA_UNITS,
                0,
            ],
        ]

        split_data_strides = [
            [
                (np.prod(core_shape) * ele_bytes // L2.DMA_UNITS) // split_num,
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

        d2d_strides = [
            [
                (np.prod(all_core_shape) * ele_bytes // L2.DMA_UNITS) // split_num,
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

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=in_tensor.tcm_region)
        tile_size = tile_tensor.size
        core_size = tile_tensor.size // core_num
        offset = lid * core_size // split_num

        local_l2_tensor = tile_tensor.clone(
            name='local_l2_tensor',
            addr=tmp_space_0,
            loc=BufferType.L2,
            strides=data_strides,
        )

        data_pong_strides = [
            [
                (np.prod(core_shape) * ele_bytes // L2.DMA_UNITS) // split_num,
                core_num,
                split_num,
                1,
            ],
            [
                1,
                L2.CORE_STRIDE // L2.DMA_UNITS,
                (tmp_space_1 + offset) // L2.DMA_UNITS,
                0,
            ],
        ]
        local_pong_tensor = tile_tensor.clone(
            name='local_pong_tensor',
            addr=tmp_space_0,
            loc=BufferType.L2,
            strides=data_pong_strides,
        )

        data0_l2_tensor = local_l2_tensor.clone(
            name='data0_l2_tensor',
            shape=split_tile_shape,
            strides=split_data_strides,
        )

        data1_l2_tensor = data0_l2_tensor.clone(
            name='data1_l2_tensor',
            addr=tmp_space_1 + offset,
        )

        ping_l2_tensor = data0_l2_tensor.clone(
            name='ping_l2_tensor',
            addr=data0_l2_tensor.addr + offset,
            loc=BufferType.NOC_L2,
            strides=split_data_strides,
            inter_addr_id=5,
        )

        ping_l2_all_tensor = SHTensor(name='ping_l2_all_tensor',
                                      dtype=self.dtype,
                                      shape=split_all_shape,
                                      addr=tmp_space_0,
                                      location=BufferType.L2,
                                      strides=d2d_strides)

        remote_ping_all_tensor = ping_l2_all_tensor.clone(
            name='remote_ping_all_tensor',
            addr=tmp_space_2,
            loc=BufferType.NOC_L2,
            inter_addr_id=9,
        )

        ping_receive_all_tensor = remote_ping_all_tensor.clone(
            name='ping_receive_all_tensor',
            loc=BufferType.L2,
        )

        ping_broadcast_all_tensor = ping_receive_all_tensor.clone(
            name='ping_broadcast_all_tensor',
            loc=BufferType.NOC_L2,
            inter_addr_id=6,
        )

        data0_local_tensor = SHTensor(
            name='data0_local_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=data0_l2_tensor.addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data0_remote_tensor = SHTensor(
            name='data0_remote_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=remote_ping_all_tensor.addr + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data0_reduce_tensor = SHTensor(
            name='data0_reduce_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=tmp_space_4,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        pong_l2_tensor = data1_l2_tensor.clone(
            name='pong_l2_tensor',
            addr=tmp_space_1 + offset,
            loc=BufferType.NOC_L2,
            strides=split_data_strides,
            inter_addr_id=10,
        )

        pong_l2_all_tensor = SHTensor(name='pong_l2_all_tensor',
                                      dtype=self.dtype,
                                      shape=split_all_shape,
                                      addr=tmp_space_1,
                                      location=BufferType.L2,
                                      strides=d2d_strides)

        remote_pong_all_tensor = pong_l2_all_tensor.clone(
            name='remote_pong_all_tensor',
            addr=tmp_space_3,
            loc=BufferType.NOC_L2,
            inter_addr_id=9,
        )

        pong_receive_all_tensor = remote_pong_all_tensor.clone(
            name='pong_receive_all_tensor',
            loc=BufferType.L2,
        )

        pong_broadcast_all_tensor = pong_receive_all_tensor.clone(
            name='pong_broadcast_all_tensor',
            loc=BufferType.NOC_L2,
            inter_addr_id=6,
        )

        data1_local_tensor = SHTensor(
            name='data1_local_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=tmp_space_1 + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data1_remote_tensor = SHTensor(
            name='data1_remote_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=remote_pong_all_tensor.addr + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data1_reduce_tensor = SHTensor(
            name='data1_reduce_tensor',
            dtype=self.dtype,
            shape=split_tile_shape,
            addr=tmp_space_5,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        l2_out_tensor = SHTensor(name='l2_out_tensor',
                                 dtype=self.dtype,
                                 shape=tile_shape,
                                 addr=data0_reduce_tensor.addr,
                                 location=BufferType.L2,
                                 strides=data_strides)

        tcm_out_tensor = SHTensor(name='tcm_out_tensor',
                                  dtype=self.dtype,
                                  shape=tile_shape,
                                  addr=out_tensor.addr + loops_i * loops_size,
                                  location=BufferType.TCM,
                                  strides=None,
                                  tcm_region=out_tensor.tcm_region)

        kernels = {}

        sub_read_data = KlRDMA('read_data_from_tcm_to_sub')
        sub_read_data.construct([tile_tensor], [local_pong_tensor], {})
        sub_read_data.set_wbarrier([barriers[-1]])
        sub_read_data.set_sbarrier([barriers[0]])
        kernels['read_data_from_tcm_to_sub'] = sub_read_data

        ping_read_data = KlRDMA('read_data_from_tcm_to_ping')
        ping_read_data.construct([tile_tensor], [local_l2_tensor], {})
        ping_read_data.set_wbarrier([barriers[-1]])
        ping_read_data.set_sbarrier([barriers[0], barriers[8]])
        kernels['read_data_from_tcm_to_ping'] = ping_read_data

        pong_read_data = KlRDMA('read_data_from_tcm_to_pong')
        pong_read_data.construct([tile_tensor], [local_pong_tensor], {})
        pong_read_data.set_wbarrier([barriers[-1]])
        pong_read_data.set_sbarrier([barriers[0], barriers[8]])
        kernels['read_data_from_tcm_to_pong'] = pong_read_data

        pong_write_data0_to_ping = KlWDMA('pong_write_data0_to_ping')
        pong_write_data0_to_ping.construct([data0_l2_tensor], [ping_l2_tensor], {})
        pong_write_data0_to_ping.set_head_addr_id(5)  ###### gather data0 to ping
        pong_write_data0_to_ping.set_wbarrier([barriers[0]])
        pong_write_data0_to_ping.set_sbarrier([barriers[9]])
        pong_write_data0_to_ping.set_inter_wbarrier([inter_barriers[6]])
        pong_write_data0_to_ping.set_inter_sbarrier([inter_barriers[0]])
        kernels['pong_write_data0_to_ping'] = pong_write_data0_to_ping

        sub_write_data0_to_ping = KlWDMA('sub_write_data0_to_ping')
        sub_write_data0_to_ping.construct([data0_l2_tensor], [ping_l2_tensor], {})
        sub_write_data0_to_ping.set_head_addr_id(5)  ###### gather data0 to ping
        sub_write_data0_to_ping.set_wbarrier([barriers[0]])
        sub_write_data0_to_ping.set_inter_wbarrier([inter_barriers[6]])
        sub_write_data0_to_ping.set_inter_sbarrier([inter_barriers[0]])
        kernels['sub_write_data0_to_ping'] = sub_write_data0_to_ping

        ping_write_data1_to_pong = KlWDMA('ping_write_data1_to_pong')
        ping_write_data1_to_pong.construct([data1_l2_tensor], [pong_l2_tensor], {})
        ping_write_data1_to_pong.set_head_addr_id(10)  ###### ping write data1 to pong
        ping_write_data1_to_pong.set_wbarrier([barriers[0]])
        ping_write_data1_to_pong.set_inter_wbarrier([inter_barriers[7]])
        ping_write_data1_to_pong.set_inter_sbarrier([inter_barriers[1]])
        kernels['ping_write_data1_to_pong'] = ping_write_data1_to_pong

        sub_write_data1_to_pong = KlWDMA('sub_write_data1_to_pong')
        sub_write_data1_to_pong.construct([data1_l2_tensor], [pong_l2_tensor], {})
        sub_write_data1_to_pong.set_head_addr_id(10)  ###### sub gather data1 to pong
        sub_write_data1_to_pong.set_sbarrier([barriers[8]])
        sub_write_data1_to_pong.set_inter_sbarrier([inter_barriers[1]])
        kernels['sub_write_data1_to_pong'] = sub_write_data1_to_pong

        ping_write_data_to_other_die = KlWDMA('ping_write_data_to_other_die')
        ping_write_data_to_other_die.construct([ping_l2_all_tensor], [remote_ping_all_tensor], {})
        ping_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        ping_write_data_to_other_die.set_wbarrier([barriers[1]])  # wait lock free
        ping_write_data_to_other_die.set_sbarrier([barriers[2]])
        ping_write_data_to_other_die.set_inter_wbarrier([inter_barriers[0], inter_barriers[8]])  # wait k_write_data0_to_ping
        ping_write_data_to_other_die.set_inter_sbarrier([inter_barriers[2]])
        kernels['ping_write_data_to_other_die'] = ping_write_data_to_other_die

        pong_write_data_to_other_die = KlWDMA('pong_write_data_to_other_die')
        pong_write_data_to_other_die.construct([pong_l2_all_tensor], [remote_pong_all_tensor], {})
        pong_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        pong_write_data_to_other_die.set_wbarrier([barriers[1]])  # wait lock free
        pong_write_data_to_other_die.set_sbarrier([barriers[2], barriers[11]])
        pong_write_data_to_other_die.set_inter_wbarrier([inter_barriers[1], inter_barriers[8]])  # wait k_write_data0_to_pong
        pong_write_data_to_other_die.set_inter_sbarrier([inter_barriers[3]])
        kernels['pong_write_data_to_other_die'] = pong_write_data_to_other_die

        ping_broadcast_data_to_other_tile = KlWDMA('ping_broadcast_data_to_other_tile')
        ping_broadcast_data_to_other_tile.construct([ping_receive_all_tensor], [ping_broadcast_all_tensor], {})
        ping_broadcast_data_to_other_tile.set_head_addr_id(6)  ##### ping tile broadcast
        ping_broadcast_data_to_other_tile.set_sbarrier([barriers[4], barriers[9]])
        ping_broadcast_data_to_other_tile.set_inter_wbarrier([inter_barriers[2], inter_barriers[0]])
        ping_broadcast_data_to_other_tile.set_inter_sbarrier([inter_barriers[4]])
        kernels['ping_broadcast_data_to_other_tile'] = ping_broadcast_data_to_other_tile

        pong_broadcast_data_to_other_tile = KlWDMA('pong_broadcast_data_to_other_tile')
        pong_broadcast_data_to_other_tile.construct([pong_receive_all_tensor], [pong_broadcast_all_tensor], {})
        pong_broadcast_data_to_other_tile.set_head_addr_id(6)  ##### pong tile broadcast
        pong_broadcast_data_to_other_tile.set_wbarrier([barriers[11]])
        pong_broadcast_data_to_other_tile.set_sbarrier([barriers[5]])
        pong_broadcast_data_to_other_tile.set_inter_wbarrier([inter_barriers[3], inter_barriers[1]])
        pong_broadcast_data_to_other_tile.set_inter_sbarrier([inter_barriers[5]])
        kernels['pong_broadcast_data_to_other_tile'] = pong_broadcast_data_to_other_tile

        ping_reduce_data0_all_tile = AddKernel('ping_reduce_data0_all_tile')
        ping_reduce_data0_all_tile.construct([data0_local_tensor, data0_remote_tensor], [data0_reduce_tensor], {})
        ping_reduce_data0_all_tile.set_wbarrier([barriers[4]])
        ping_reduce_data0_all_tile.set_sbarrier([barriers[6]])
        kernels['ping_reduce_data0_all_tile'] = ping_reduce_data0_all_tile

        pong_reduce_data1_all_tile = AddKernel('pong_reduce_data1_all_tile')
        pong_reduce_data1_all_tile.construct([data1_local_tensor, data1_remote_tensor], [data1_reduce_tensor], {})
        pong_reduce_data1_all_tile.set_wbarrier([barriers[5]])
        pong_reduce_data1_all_tile.set_sbarrier([barriers[7]])
        kernels['pong_reduce_data1_all_tile'] = pong_reduce_data1_all_tile

        k_write_data = KlWDMA('write_data_from_l2_to_tcm')
        k_write_data.construct([l2_out_tensor], [tcm_out_tensor], {})
        k_write_data.set_wbarrier([barriers[6], barriers[7]])
        k_write_data.set_sbarrier([barriers[-1]])
        kernels['k_write_data'] = k_write_data

        return kernels

    def gen_jobs_2d_l2_v3(self, kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers):
        sub_read_data = kernels['read_data_from_tcm_to_sub']
        ping_read_data = kernels['read_data_from_tcm_to_ping']
        pong_read_data = kernels['read_data_from_tcm_to_pong']
        pong_write_data0_to_ping = kernels['pong_write_data0_to_ping']
        sub_write_data0_to_ping = kernels['sub_write_data0_to_ping']
        ping_write_data1_to_pong = kernels['ping_write_data1_to_pong']
        sub_write_data1_to_pong = kernels['sub_write_data1_to_pong']
        ping_write_data_to_other_die = kernels['ping_write_data_to_other_die']
        pong_write_data_to_other_die = kernels['pong_write_data_to_other_die']
        ping_broadcast_data_to_other_tile = kernels['ping_broadcast_data_to_other_tile']
        pong_broadcast_data_to_other_tile = kernels['pong_broadcast_data_to_other_tile']
        ping_reduce_data0_all_tile = kernels['ping_reduce_data0_all_tile']
        pong_reduce_data1_all_tile = kernels['pong_reduce_data1_all_tile']
        k_write_data = kernels['k_write_data']

        PING, PONG = HUB_TILE_ID

        all_reduce_job = SHJob()
        with all_reduce_job._if(lid == PING):
            all_reduce_job._fn(ping_read_data)  # step 0
            all_reduce_job.scalar_wait(False, [barriers[8]])
            all_reduce_job.set_scalar_addr_id(6)  # to sub & pong
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[6]])
            all_reduce_job._fn(ping_write_data1_to_pong)  # step 1
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job.set_scalar_addr_id(9)  # to other die
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[8]])
            all_reduce_job.scalar_set([barriers[1]])
            all_reduce_job._fn(ping_write_data_to_other_die)  # step 2
            all_reduce_job.scalar_wait(False, [barriers[2]])
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[10]])  # ping_write_data_to_other_die done
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job._fn(ping_broadcast_data_to_other_tile)  # step 3
            all_reduce_job.scalar_wait(False, [barriers[9]])
            all_reduce_job.scalar_wait(True, [inter_barriers[9]])  # pong_write_data_to_other_die done
            all_reduce_job.set_scalar_addr_id(10)  # to pong: pong_broadcast_data_to_other_tile
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[1]])
            all_reduce_job.scalar_wait(True, [inter_barriers[5]])  # wait pong_broadcast_data_to_other_tile
            all_reduce_job.scalar_set([barriers[5]])

        with all_reduce_job._if(lid == PONG):
            all_reduce_job._fn(pong_read_data)  # step 0
            all_reduce_job.scalar_wait(False, [barriers[8]])
            all_reduce_job.set_scalar_addr_id(5)  # to ping: ping_write_data1_to_pong
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[7]])
            all_reduce_job._fn(pong_write_data0_to_ping)  # step 1
            all_reduce_job.scalar_wait(False, [barriers[9]])
            all_reduce_job.scalar_wait(True, [inter_barriers[10]])
            all_reduce_job.set_scalar_addr_id(5)  # to ping: ping_broadcast_data_to_other_tile
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[0]])
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job.set_scalar_addr_id(9)  # to other die
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[8]])
            all_reduce_job.scalar_set([barriers[1]])
            all_reduce_job._fn(pong_write_data_to_other_die)  # step 3
            all_reduce_job.scalar_wait(False, [barriers[2]])
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[9]])  # pong_write_data_to_other_die done
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_wait(True, [inter_barriers[4]])  # wait ping_broadcast_data_to_other_tile
            all_reduce_job.scalar_set([barriers[4]])
            all_reduce_job._fn(pong_broadcast_data_to_other_tile)  # step 4

        with all_reduce_job._if(f"{lid} != {PING} && {lid} != {PONG}"):
            all_reduce_job._fn(sub_read_data)  # step 0
            all_reduce_job._fn(sub_write_data0_to_ping)  # step 1
            all_reduce_job._fn(sub_write_data1_to_pong)  # step 2
            all_reduce_job.scalar_wait(False, [barriers[8]])
            all_reduce_job.scalar_wait(True, [inter_barriers[10]])
            all_reduce_job.set_scalar_addr_id(5)  # to ping: ping_broadcast_data_to_other_tile
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[0]])
            all_reduce_job.scalar_wait(True, [inter_barriers[4]])  # wait ping_broadcast_data_to_other_tile
            all_reduce_job.scalar_set([barriers[4]])
            all_reduce_job.scalar_wait(True, [inter_barriers[9]])  # pong_write_data_to_other_die done
            all_reduce_job.set_scalar_addr_id(10)  # to pong: pong_broadcast_data_to_other_tile
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[1]])
            all_reduce_job.scalar_wait(True, [inter_barriers[5]])  # wait pong_broadcast_data_to_other_tile
            all_reduce_job.scalar_set([barriers[5]])

        all_reduce_job._fn(ping_reduce_data0_all_tile)  # step 4
        all_reduce_job._fn(pong_reduce_data1_all_tile)  # step 5
        all_reduce_job._fn(k_write_data)
        return all_reduce_job

    def gen_kernel_2d_l2_v2(self, tmp_addr_list, tile_shape, all_shape, core_shape, all_core_shape, loops_i, loops_size, lid, core_num, barriers,
                            inter_barriers):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = tmp_addr_list[0]
        tmp_space_1 = tmp_addr_list[1]
        tmp_space_2 = tmp_addr_list[2]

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

        d2d_load_strides = [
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
        d2d_store_strides = d2d_load_strides

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=in_tensor.tcm_region)
        tile_size = tile_tensor.size // core_num
        offset = lid * tile_size

        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0,
                                   location=BufferType.L2,
                                   strides=store_strides)

        local_core_tensor = SHTensor(name='local_core_tensor',
                                     dtype=self.dtype,
                                     shape=tile_tensor.shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=load_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=store_strides,
                                 inter_addr_id=5)

        hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                     dtype=self.dtype,
                                     shape=all_shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=d2d_store_strides)

        remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                        dtype=self.dtype,
                                        shape=all_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=d2d_load_strides,
                                        inter_addr_id=9)

        local_l2_all_tensor = SHTensor(name='reduce_l2_all_tensor',
                                       dtype=self.dtype,
                                       shape=all_shape,
                                       addr=tmp_space_1,
                                       location=BufferType.L2,
                                       strides=d2d_store_strides)

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=tmp_space_1,
                                           location=BufferType.NOC_L2,
                                           strides=d2d_load_strides,
                                           inter_addr_id=6)

        data0_l2_tensor = SHTensor(
            name='data0_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=broadcast_l2_all_tensor.addr + offset,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data1_l2_tensor = SHTensor(
            name='data0_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=local_core_tensor.addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_tensor = SHTensor(
            name='reduce_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_shape,
                                       addr=tmp_space_2,
                                       location=BufferType.L2,
                                       strides=store_strides)

        tile_out_tensor = SHTensor(name='tile_out_tensor',
                                   dtype=self.dtype,
                                   shape=tile_shape,
                                   addr=out_tensor.addr + loops_i * loops_size,
                                   location=BufferType.TCM,
                                   strides=None,
                                   tcm_region=out_tensor.tcm_region)

        kernels = {}

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([tile_tensor], [local_l2_tensor], {})
        k_read_data.set_wbarrier([barriers[-1]])
        k_read_data.set_sbarrier([barriers[0]])
        kernels['read_data_from_tcm'] = k_read_data

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_core_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([barriers[0]])
        k_write_data_to_hub.set_sbarrier([barriers[1]])
        k_write_data_to_hub.set_inter_wbarrier([inter_barriers[3]])
        k_write_data_to_hub.set_inter_sbarrier([inter_barriers[0]])
        kernels['write_data_to_hub'] = k_write_data_to_hub

        k_write_data_to_other_die = KlWDMA('write_data_to_other_die')
        k_write_data_to_other_die.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_die.set_wbarrier([barriers[1]])
        k_write_data_to_other_die.set_inter_wbarrier([inter_barriers[0], inter_barriers[8]])
        k_write_data_to_other_die.set_inter_sbarrier([inter_barriers[1]])
        k_write_data_to_other_die.set_sbarrier([barriers[5]])
        kernels['write_data_to_other_die'] = k_write_data_to_other_die

        # reduce
        k_reduce_data_all_die = AddKernel('reduce_data_all_die')
        k_reduce_data_all_die.construct([data0_l2_tensor, data1_l2_tensor], [reduce_l2_tensor], {})
        k_reduce_data_all_die.set_wbarrier([barriers[4]])
        k_reduce_data_all_die.set_sbarrier([barriers[2]])
        kernels['reduce_data_all_die'] = k_reduce_data_all_die

        k_hub_broadcast_data_to_other_die = KlWDMA('hub_broadcast_data_to_other_die')
        k_hub_broadcast_data_to_other_die.construct([local_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_die.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_die.set_inter_wbarrier([inter_barriers[1], inter_barriers[0]])
        k_hub_broadcast_data_to_other_die.set_inter_sbarrier([inter_barriers[2]])
        k_hub_broadcast_data_to_other_die.set_wbarrier([barriers[5]])
        k_hub_broadcast_data_to_other_die.set_sbarrier([barriers[4]])
        kernels['hub_broadcast_data_to_other_die'] = k_hub_broadcast_data_to_other_die

        k_write_data_to_local_die = KlWDMA('write_data_to_local_die')
        k_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_die.set_wbarrier([barriers[2]])
        k_write_data_to_local_die.set_sbarrier([barriers[-1]])
        kernels['write_data_to_local_die'] = k_write_data_to_local_die

        return kernels

    def gen_jobs_2d_l2_v2(self, kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers):
        k_read_data = kernels['read_data_from_tcm']
        k_write_data_to_hub = kernels['write_data_to_hub']
        k_write_data_to_local_die = kernels['write_data_to_local_die']
        k_write_data_to_other_die = kernels['write_data_to_other_die']
        k_reduce_data_all_die = kernels['reduce_data_all_die']
        k_hub_broadcast_data_to_other_die = kernels['hub_broadcast_data_to_other_die']

        all_reduce_job = SHJob()
        all_reduce_job._fn(k_read_data)

        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job.scalar_wait(False, [barriers[1]])
            all_reduce_job.scalar_wait(True, [inter_barriers[4]])  # wait k_write_data_to_other_die avoid interbarrier0 conflict
            all_reduce_job.set_scalar_addr_id(5)
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[0]])
            all_reduce_job.scalar_wait(True, [inter_barriers[2]])
            all_reduce_job.scalar_set([barriers[4]])

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job.scalar_wait(False, [barriers[0]])
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[3]])  # set k_write_data_to_hub
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job.set_scalar_addr_id(9)  # to other die
            all_reduce_job.scalar_set_dnoc_inter_barrier([inter_barriers[8]])
            all_reduce_job.scalar_set([barriers[1]])
            all_reduce_job._fn(k_write_data_to_other_die)
            all_reduce_job.scalar_wait(False, [barriers[5]])
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([inter_barriers[4]])  # k_write_data_to_other_die done
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([barriers[5]])
            all_reduce_job._fn(k_hub_broadcast_data_to_other_die)
        all_reduce_job._fn(k_reduce_data_all_die)
        all_reduce_job._fn(k_write_data_to_local_die)
        return all_reduce_job

    def gen_kernel_2d_l2(self,
                         tmp_addr_list,
                         tile_shape,
                         all_shape,
                         core_shape,
                         all_core_shape,
                         loops_i,
                         loops_size,
                         lid,
                         core_num,
                         barriers=None,
                         inter_barriers=None):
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

        d2d_load_strides = [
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
        d2d_store_strides = d2d_load_strides

        tmp_space_0 = tmp_addr_list[0]
        tmp_space_1 = tmp_addr_list[1]
        tmp_space_2 = tmp_addr_list[2]

        #### tensor&kernel
        tile_tensor = SHTensor(name='send_l2_tensor_buffer',
                               dtype=self.dtype,
                               shape=tile_shape,
                               addr=tile_addr + loops_i * loops_size,
                               location=BufferType.TCM,
                               strides=None,
                               tcm_region=in_tensor.tcm_region)
        tile_size = tile_tensor.size // core_num
        offset = lid * tile_size

        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0,
                                   location=BufferType.L2,
                                   strides=store_strides)

        local_core_tensor = SHTensor(name='local_core_tensor',
                                     dtype=self.dtype,
                                     shape=tile_tensor.shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=load_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=store_strides,
                                 inter_addr_id=5)

        hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                     dtype=self.dtype,
                                     shape=all_shape,
                                     addr=tmp_space_0,
                                     location=BufferType.L2,
                                     strides=d2d_store_strides)

        remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                        dtype=self.dtype,
                                        shape=all_shape,
                                        addr=tmp_space_1,
                                        location=BufferType.NOC_L2,
                                        strides=d2d_load_strides,
                                        inter_addr_id=9)

        data0_l2_all_tensor = SHTensor(
            name='data0_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=remote_l2_all_tensor.addr,
            location=remote_l2_all_tensor.loc,
            strides=None,
            core_map=v_core_map,
        )

        data1_l2_all_tensor = SHTensor(
            name='data0_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=hub_l2_all_tensor.addr,
            location=hub_l2_all_tensor.loc,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        local_l2_all_tensor = SHTensor(name='reduce_l2_all_tensor',
                                       dtype=self.dtype,
                                       shape=all_shape,
                                       addr=tmp_space_2,
                                       location=BufferType.L2,
                                       strides=d2d_store_strides)

        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=tmp_space_2,
                                           location=BufferType.NOC_L2,
                                           strides=d2d_load_strides,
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
        k_read_data.set_wbarrier([3])
        k_read_data.set_sbarrier([0])
        kernels['read_data_from_tcm'] = k_read_data

        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_core_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])
        kernels['write_data_to_hub'] = k_write_data_to_hub

        k_write_data_to_other_die = KlWDMA('write_data_to_other_die')
        k_write_data_to_other_die.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_die.set_inter_wbarrier([1])
        k_write_data_to_other_die.set_inter_sbarrier([11])
        k_write_data_to_other_die.set_sbarrier([12])
        kernels['write_data_to_other_die'] = k_write_data_to_other_die

        # reduce
        k_reduce_data_all_die = AddKernel('reduce_data_all_die')
        k_reduce_data_all_die.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
        k_reduce_data_all_die.set_inter_wbarrier([11])
        k_reduce_data_all_die.set_wbarrier([12])
        k_reduce_data_all_die.set_sbarrier([9])
        kernels['reduce_data_all_die'] = k_reduce_data_all_die

        k_hub_broadcast_data_to_other_die = KlWDMA('hub_broadcast_data_to_other_die')
        k_hub_broadcast_data_to_other_die.construct([local_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_die.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_die.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_die.set_wbarrier([9])
        k_hub_broadcast_data_to_other_die.set_sbarrier([11])
        kernels['hub_broadcast_data_to_other_die'] = k_hub_broadcast_data_to_other_die

        k_write_data_to_local_die = KlWDMA('write_data_to_local_die')
        k_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_die.set_inter_wbarrier([3])
        k_write_data_to_local_die.set_sbarrier([10])
        kernels['write_data_to_local_die'] = k_write_data_to_local_die

        k_hub_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_hub_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        # k_hub_write_data_to_local_die.set_inter_wbarrier([11])
        k_hub_write_data_to_local_die.set_sbarrier([10])
        kernels['hub_write_data_to_local_die'] = k_hub_write_data_to_local_die
        return kernels

    def gen_jobs_2d_l2(self, kernels, lid, HUB_TILE_ID, tile_num, barriers=None, inter_barriers=None):
        k_read_data = kernels['read_data_from_tcm']
        k_write_data_to_hub = kernels['write_data_to_hub']
        k_write_data_to_local_die = kernels['write_data_to_local_die']
        k_write_data_to_other_die = kernels['write_data_to_other_die']
        k_reduce_data_all_die = kernels['reduce_data_all_die']
        k_hub_broadcast_data_to_other_die = kernels['hub_broadcast_data_to_other_die']
        k_hub_write_data_to_local_die = kernels['hub_write_data_to_local_die']

        all_reduce_job = SHJob()
        all_reduce_job._fn(k_read_data)

        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job.scalar_wait(False, [5])
            all_reduce_job._fn(k_write_data_to_local_die)

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job.scalar_wait(False, [0])
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job._fn(k_write_data_to_other_die)
            all_reduce_job.scalar_wait(False, [12])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([12])
            all_reduce_job._fn(k_reduce_data_all_die)
            all_reduce_job._fn(k_hub_broadcast_data_to_other_die)
            all_reduce_job.scalar_wait(False, [11])
            all_reduce_job._fn(k_hub_write_data_to_local_die)
        all_reduce_job.scalar_wait(False, [10])
        all_reduce_job.scalar_set([3])
        return all_reduce_job

    def gen_2d_double_buf(self, gen_kernel_2d_l2, gen_jobs_2d_l2, core_num):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = 0x0
        tmp_space_1 = 0x8000
        tmp_space_2 = 0x10000
        tmp_space_3 = 0x20000
        tmp_space_4 = 0x28000
        tmp_space_5 = 0x30000
        tmp_addr_list_0 = [tmp_space_0, tmp_space_1, tmp_space_2]
        tmp_addr_list_1 = [tmp_space_3, tmp_space_4, tmp_space_5]
        barriers_0 = [0, 1, 2, 3, 4, 5, 14]
        barriers_1 = [6, 7, 8, 9, 10, 11, 13]
        inter_barriers_0 = [0, 1, 2]
        inter_barriers_1 = [3, 4, 5]

        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 4) // tile_num) // 256) * 256
        limit = 256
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
        all_reduce_job = SHJob()

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        HUB_TILE_ID = 0
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers_0[0], tile_num - 1)
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers_1[0], tile_num - 1)

        all_reduce_job.scalar_set([barriers_0[3]])
        all_reduce_job.scalar_set([barriers_1[3]])

        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            with all_reduce_job._if(loops_i % 2 == 0):
                # all_reduce_job.scalar_wait(False, [inter_barriers_0[3]])
                kernels = gen_kernel_2d_l2(tmp_addr_list_0, tile_shape, all_shape, core_shape, all_core_shape, loops_i,
                                           np.prod(tile_shape) * ele_bytes, lid, core_num, barriers_0, inter_barriers_0)
                all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers_0, inter_barriers_0))
                # all_reduce_job.scalar_set([inter_barriers_0[3]])
            with all_reduce_job._elif(loops_i % 2 != 0):
                # all_reduce_job.scalar_wait(False, [inter_barriers_1[3]])
                kernels = gen_kernel_2d_l2(tmp_addr_list_1, tile_shape, all_shape, core_shape, all_core_shape, loops_i,
                                           np.prod(tile_shape) * ele_bytes, lid, core_num, barriers_1, inter_barriers_1)
                all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers_1, inter_barriers_1))
                # all_reduce_job.scalar_set([inter_barriers_1[3]])

        rest = all_reduce_job._var_init('rest', SHType.int32, rest_)
        with all_reduce_job._if(rest != 0):
            with all_reduce_job._if(loops % 2 == 0):
                # all_reduce_job.scalar_wait(False, [inter_barriers_0[3]])
                kernels = gen_kernel_2d_l2(tmp_addr_list_0, rest_tile_shape, rest_all_shape, rest_core_shape, rest_all_core_shape, loops,
                                           np.prod(tile_shape) * ele_bytes, lid, core_num, barriers_0, inter_barriers_0)
                all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers_0, inter_barriers_0))
                # all_reduce_job.scalar_set([inter_barriers_0[3]])
            with all_reduce_job._elif(loops % 2 != 0):
                # all_reduce_job.scalar_wait(False, [inter_barriers_1[3]])
                kernels = gen_kernel_2d_l2(tmp_addr_list_1, rest_tile_shape, rest_all_shape, rest_core_shape, rest_all_core_shape, loops,
                                           np.prod(tile_shape) * ele_bytes, lid, core_num, barriers_1, inter_barriers_1)
                all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers_1, inter_barriers_1))
                # all_reduce_job.scalar_set([inter_barriers_1[3]])

        all_reduce_job.scalar_wait(False, [barriers_0[3]])
        all_reduce_job.scalar_wait(False, [barriers_1[3]])
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers_0[0], 1)
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers_1[0], 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def gen_2d_ping_pong(self, gen_kernel_2d_l2, gen_jobs_2d_l2, core_num, HUB_TILE_ID=0):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_size = L2.L2_GROUP_SIZE
        tmp_addr_list = [
            0x0,
            tmp_space_size,
            tmp_space_size * 2,
            tmp_space_size * 3,
            tmp_space_size * 4,
            tmp_space_size * 5,
        ]

        barriers = [i for i in range(13)]
        inter_barriers = [i for i in range(13)]

        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 4) // tile_num) // 256) * 256
        if in_tensor.shape[1] % 2 != 0:
            core_num_rest = 2
        else:
            core_num_rest = core_num
        limit = 512
        cut_limit = limit * core_num_rest
        loops_ = np.prod(in_tensor.shape[1:]) // cut_limit
        loops_i = Var("i", dtype=SHType.int32)
        rest_ = np.prod(in_tensor.shape[1:]) % cut_limit

        all_shape = (in_tensor.shape[0], cut_limit)
        tile_shape = (1, all_shape[1])
        core_shape = (tile_shape[0], tile_shape[1] // core_num)
        all_core_shape = (all_shape[0], all_shape[1] // core_num)

        rest_all_shape = (in_tensor.shape[0], rest_)
        rest_tile_shape = (1, rest_all_shape[1])
        rest_core_shape = (rest_tile_shape[0], rest_tile_shape[1] // core_num_rest)
        rest_all_core_shape = (rest_all_shape[0], rest_all_shape[1] // core_num_rest)

        all_reduce_job = SHJob()

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job._fn(f"SET_ADDR_ID(10, ring_map[{HUB_TILE_ID[-1]}]);\n")
        all_reduce_job.set_cross_die([9])
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[0], tile_num - 1)
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[1], tile_num - 1)
        all_reduce_job.scalar_set([barriers[-1]])

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_reduce_job._job(self.c1d2_fetch_en(lid, 0, 9))

        kernels = gen_kernel_2d_l2(tmp_addr_list, tile_shape, all_shape, core_shape, all_core_shape, loops_i,
                                   np.prod(tile_shape) * ele_bytes, lid, core_num, barriers, inter_barriers)
        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers))

        kernels = gen_kernel_2d_l2(tmp_addr_list, rest_tile_shape, rest_all_shape, rest_core_shape, rest_all_core_shape, loops,
                                   np.prod(tile_shape) * ele_bytes, lid, core_num_rest, barriers, inter_barriers)
        rest = all_reduce_job._var_init('rest', SHType.int32, rest_)
        with all_reduce_job._if(rest != 0):
            all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers))

        all_reduce_job.scalar_wait(False, [barriers[-1]])
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[0], 1)
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[1], 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def gen_2d_tiling(self, gen_kernel_2d_l2, gen_jobs_2d_l2, core_num, HUB_TILE_ID=0):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        die_id = Var('die_id', SHType.int32)
        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000
        tmp_addr_list = [tmp_space_0, tmp_space_1, tmp_space_2]

        barriers = [i for i in range(13)]
        inter_barriers = [i for i in range(13)]

        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        # limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 4) // tile_num) // 256) * 256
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
        all_reduce_job = SHJob()

        all_reduce_job.scalar_set([barriers[-1]])
        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[0], tile_num - 1)

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_reduce_job._job(self.c1d2_fetch_en(lid, 0, 9))

        kernels = gen_kernel_2d_l2(tmp_addr_list, tile_shape, all_shape, core_shape, all_core_shape, loops_i,
                                   np.prod(tile_shape) * ele_bytes, lid, core_num, barriers, inter_barriers)
        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            # all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers))
            # all_reduce_job.scalar_set([14])

        kernels = gen_kernel_2d_l2(tmp_addr_list, rest_tile_shape, rest_all_shape, rest_core_shape, rest_all_core_shape, loops,
                                   np.prod(tile_shape) * ele_bytes, lid, core_num, barriers, inter_barriers)
        rest = all_reduce_job._var_init('rest', SHType.int32, rest_)
        with all_reduce_job._if(rest != 0):
            # all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(gen_jobs_2d_l2(kernels, lid, HUB_TILE_ID, tile_num, barriers, inter_barriers))
            # all_reduce_job.scalar_set([14])

        all_reduce_job.scalar_wait(False, [barriers[-1]])
        all_reduce_job.set_inter_barrier_semaphore(inter_barriers[0], 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def lower_2d_tiling_v1(self, core_num=L2.CORE_NUM):
        return self.gen_2d_tiling(self.gen_kernel_2d_l2, self.gen_jobs_2d_l2, core_num)

    def lower_2d_tiling_v2(self, core_num=L2.CORE_NUM):
        return self.gen_2d_tiling(self.gen_kernel_2d_l2_v2, self.gen_jobs_2d_l2_v2, core_num)

    def lower_2d_tiling_v3(self, core_num=L2.CORE_NUM):
        return self.gen_2d_double_buf(self.gen_kernel_2d_l2_v2, self.gen_jobs_2d_l2_v2, core_num)

    def lower_2d_tiling_v4(self, core_num=L2.CORE_NUM):
        return self.gen_2d_ping_pong(self.gen_kernel_2d_l2_v3, self.gen_jobs_2d_l2_v3, core_num, [0, 1])

    def lower_2d_tdma(self):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        tcm_space1 = self.tensor_out_list[1].addr
        tcm_region1 = self.tensor_out_list[1].tcm_region
        tcm_space2 = self.tensor_out_list[2].addr
        tcm_region2 = self.tensor_out_list[2].tcm_region

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000

        ele_bytes = self.tensor_in_list[0].ele_bytes
        core_num = L2.CORE_NUM
        # core_num = 1
        tile_num = self.tensor_in_list[0].tile_map.tile_num

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        core_shape = (1, tile_shape[-1] // core_num)
        strides_4core = [
            [
                core_shape[-1] * ele_bytes // L2.DMA_UNITS,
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
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        #### tensor&kernel
        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
        )
        # SHTensor(name='send_tcm_tensor', dtype=self.dtype, shape=tile_shape,
        #                     addr=in_tensor.addr, location=BufferType.TCM, strides=None)
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_tcm_tensor = SHTensor(name='local_tcm_tensor',
                                    dtype=self.dtype,
                                    shape=tile_tensor.shape,
                                    addr=tcm_space1,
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
                                  inter_addr_id=5)

        hub_tcm_all_tensor = SHTensor(name='hub_tcm_all_tensor',
                                      dtype=self.dtype,
                                      shape=all_shape,
                                      addr=hub_tcm_tensor.addr,
                                      location=BufferType.TCM,
                                      strides=None,
                                      tcm_region=hub_tcm_tensor.tcm_region)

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
                                     inter_addr_id=5)

        broadcast_tcm_tensor = SHTensor(
            name='broadcast_tcm_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=remote_tcm_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=remote_tcm_tensor.tcm_region,
        )

        data0_l2_4core = SHTensor(
            name='data0_l2_4core',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_0,
            location=BufferType.L2,
            strides=strides_4core,
        )

        data1_l2_4core = SHTensor(
            name='data1_l2_4core',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_1,
            location=BufferType.L2,
            strides=strides_4core,
        )

        data0_l2_tensor = SHTensor(
            name='data0_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=data0_l2_4core.addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        data1_l2_tensor = SHTensor(
            name='data1_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=data1_l2_4core.addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_tensor = SHTensor(
            name='reduce_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_4core = SHTensor(
            name='reduce_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=strides_4core,
        )

        reduce_tcm_tensor = out_tensor.clone(
            name='reduce_tcm_tensor',
            shape=tile_shape,
        )
        # SHTensor(name='reduce_tcm_tensor', dtype=self.dtype,
        #                             shape=tile_shape, addr=out_tensor.addr, location=BufferType.TCM, strides=None,)

        ####Gen job
        all_reduce_job = SHJob()

        k_hub_data_to_tmpspce = KlTDMA('hub_data_to_hub_tmpspce')
        k_hub_data_to_tmpspce.construct([tile_tensor], [local_tcm_tensor], {})
        k_hub_data_to_tmpspce.set_sbarrier([7])

        k_write_data_to_hub = KlTDMA('write_data_to_hub')
        k_write_data_to_hub.construct([tile_tensor], [hub_tcm_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_sbarrier([1])
        k_write_data_to_hub.set_inter_sbarrier([13])
        k_write_data_to_hub.set_inter_wbarrier([11])

        k_write_data_to_other_die = KlTDMA('write_data_to_other_die')
        k_write_data_to_other_die.construct([hub_tcm_all_tensor], [remote_tcm_all_tensor], {})
        k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_die.set_wbarrier([7])
        k_write_data_to_other_die.set_sbarrier([2])
        k_write_data_to_other_die.set_inter_wbarrier([13])
        k_write_data_to_other_die.set_inter_sbarrier([12])

        hub_broadcast_data_to_other_tile = KlTDMA('hub_broadcast_data_to_other_tile')
        hub_broadcast_data_to_other_tile.construct([remote_tcm_tensor], [broadcast_tcm_tensor], {})  ##### Hub tile to other tile
        hub_broadcast_data_to_other_tile.set_head_addr_id(5)
        hub_broadcast_data_to_other_tile.set_wbarrier([1])
        hub_broadcast_data_to_other_tile.set_sbarrier([2])
        hub_broadcast_data_to_other_tile.set_inter_wbarrier([12])

        all_write_data0_to_l2 = KlRDMA('write_data0_to_l2')
        all_write_data0_to_l2.construct([tile_tensor], [data0_l2_4core], {})
        all_write_data0_to_l2.set_wbarrier([2])
        all_write_data0_to_l2.set_sbarrier([3])

        all_write_data1_to_l2 = KlRDMA('write_data1_to_l2')
        all_write_data1_to_l2.construct([broadcast_tcm_tensor], [data1_l2_4core], {})
        all_write_data1_to_l2.set_sbarrier([4])

        # reduce
        k_reduce_data_all_tile = AddKernel('reduce_data_all_tile')
        k_reduce_data_all_tile.construct([data0_l2_tensor, data1_l2_tensor], [reduce_l2_tensor], {})
        k_reduce_data_all_tile.set_wbarrier([3, 4])
        k_reduce_data_all_tile.set_sbarrier([5])

        k_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_write_data_to_local_die.construct([reduce_l2_4core], [reduce_tcm_tensor], {})
        k_write_data_to_local_die.set_wbarrier([5])
        if self.sbarrier is not None:
            k_write_data_to_local_die.set_sbarrier(self.sbarrier)

        # all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        all_reduce_job.set_inter_barrier_semaphore(13, tile_num - 1)

        HUB_TILE_ID = 0
        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job._fn(hub_broadcast_data_to_other_tile)
            # all_reduce_job.scalar_wait(False, [2])
            # all_reduce_job.scalar_set([15])

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job._fn(k_hub_data_to_tmpspce)  # tcm tmp space, all shape
            # all_reduce_job.scalar_wait(False, [6])
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([11])

            all_reduce_job._fn(k_write_data_to_other_die)
            all_reduce_job.scalar_wait(False, [2])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([2])
            all_reduce_job.scalar_wait(True, [12])  # d2d sync
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([12])
            # all_reduce_job.scalar_wait(False, [2])
            # all_reduce_job.scalar_set([15])

        all_reduce_job._fn(all_write_data0_to_l2)
        all_reduce_job._fn(all_write_data1_to_l2)
        all_reduce_job._fn(k_reduce_data_all_tile)
        all_reduce_job._fn(k_write_data_to_local_die)
        all_reduce_job.set_inter_barrier_semaphore(13, 1)

        return all_reduce_job

    def lower_2d_l2(self):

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
                                   addr=tmp_space_0,
                                   location=BufferType.L2,
                                   strides=load_strides)

        hub_l2_tensor = SHTensor(name='hub_l2_tensor',
                                 dtype=self.dtype,
                                 shape=tile_tensor.shape,
                                 addr=tmp_space_0 + offset,
                                 location=BufferType.NOC_L2,
                                 strides=None,
                                 inter_addr_id=5)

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
            addr=local_l2_tensor.addr,
            location=local_l2_tensor.loc,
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
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])

        k_write_data_to_other_die = KlWDMA('write_data_to_other_die')
        k_write_data_to_other_die.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
        k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_die.set_inter_wbarrier([1])
        k_write_data_to_other_die.set_inter_sbarrier([11])
        k_write_data_to_other_die.set_wbarrier([0])
        k_write_data_to_other_die.set_sbarrier([12])

        # reduce
        k_reduce_data_all_die = AddKernel('reduce_data_all_die')
        k_reduce_data_all_die.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
        k_reduce_data_all_die.set_inter_wbarrier([11])
        k_reduce_data_all_die.set_wbarrier([12])
        k_reduce_data_all_die.set_sbarrier([13])

        k_hub_broadcast_data_to_other_die = KlWDMA('hub_broadcast_data_to_other_die')
        k_hub_broadcast_data_to_other_die.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_die.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_die.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_die.set_wbarrier([13])
        k_hub_broadcast_data_to_other_die.set_sbarrier([11])

        k_write_data_to_local_die = KlWDMA('write_data_to_local_die')
        k_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        k_write_data_to_local_die.set_inter_wbarrier([3])
        k_write_data_to_local_die.set_wbarrier([5])
        if self.sbarrier is not None:
            k_write_data_to_local_die.set_sbarrier(self.sbarrier)

        k_hub_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_hub_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        # k_hub_write_data_to_local_die.set_inter_wbarrier([11])
        k_hub_write_data_to_local_die.set_wbarrier([11])
        if self.sbarrier is not None:
            k_hub_write_data_to_local_die.set_sbarrier(self.sbarrier)

        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        all_reduce_job._fn(k_read_data)

        HUB_TILE_ID = 0
        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job._fn(k_write_data_to_local_die)
        #
        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job._fn(k_write_data_to_other_die)
            all_reduce_job.scalar_wait(False, [12])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([12])
            all_reduce_job._fn(k_reduce_data_all_die)
            all_reduce_job._fn(k_hub_broadcast_data_to_other_die)
            all_reduce_job._fn(k_hub_write_data_to_local_die)
        all_reduce_job.set_inter_barrier_semaphore(1, 1)

        return all_reduce_job

    def lower_2d(self):
        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        if self.tensor_in_list[0].shape[1] % 2 == 0:
            mode = 5
        else:
            mode = 3
        mode = 3

        if mode == 1:
            job._job(self.lower_2d_l2())
        elif mode == 2:
            job._job(self.lower_2d_tiling_v1())
        elif mode == 3:
            job._job(self.lower_2d_tiling_v2())
        elif mode == 4:
            job._job(self.lower_2d_tiling_v3())
        elif mode == 5:
            job._job(self.lower_2d_tiling_v4())
        else:
            job._job(self.lower_2d_tdma())
        return job

    def gen_kernels_4d_tcm(self, lid, tcm_space, sbarrier, core_num):

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        tcm_space0, tcm_region0 = tcm_space[0]  # in
        tcm_space1, tcm_region1 = tcm_space[1]
        tcm_space2, tcm_region2 = tcm_space[2]
        tcm_space3, tcm_region3 = tcm_space[3]  # out
        # tcm_space4, tcm_region4 = tcm_space[4]

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000

        ele_bytes = self.tensor_in_list[0].ele_bytes

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        core_shape = (1, tile_shape[-1] // core_num)
        strides_4core = [
            [
                core_shape[-1] * ele_bytes // L2.DMA_UNITS,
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
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        #### tensor&kernel
        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
            addr=tcm_space0,
            tcm_region=tcm_region0,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size

        local_tcm_tensor = SHTensor(name='local_tcm_tensor',
                                    dtype=self.dtype,
                                    shape=tile_tensor.shape,
                                    addr=tcm_space1,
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
                                  inter_addr_id=5)

        hub_tcm_all_tensor = SHTensor(name='hub_tcm_all_tensor',
                                      dtype=self.dtype,
                                      shape=all_shape,
                                      addr=hub_tcm_tensor.addr,
                                      location=BufferType.TCM,
                                      strides=None,
                                      tcm_region=hub_tcm_tensor.tcm_region)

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
                                     inter_addr_id=5)

        broadcast_tcm_tensor = SHTensor(
            name='broadcast_tcm_tensor',
            dtype=self.dtype,
            shape=tile_tensor.shape,
            addr=remote_tcm_tensor.addr,
            location=BufferType.TCM,
            strides=None,
            tcm_region=remote_tcm_tensor.tcm_region,
        )

        ori_tensor = in_tensor.clone(
            name='ori_tcm_tensor',
            shape=tile_shape,
            #  addr=tcm_space4, tcm_region=tcm_region4,
        )

        data0_l2_4core = SHTensor(
            name='data0_l2_4core',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_0,
            location=BufferType.L2,
            strides=strides_4core,
        )

        data1_l2_4core = SHTensor(
            name='data1_l2_4core',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_1,
            location=BufferType.L2,
            strides=strides_4core,
        )

        data0_l2_tensor = data0_l2_4core.clone(
            name='data0_l2_tensor',
            strides=None,
            core_map=v_core_map,
        )
        # SHTensor(name='data0_l2_tensor', dtype=self.dtype,
        #                             shape=tile_shape, addr=data0_l2_4core.addr, location=BufferType.L2, strides=None,
        #                             core_map=v_core_map,)

        data1_l2_tensor = data1_l2_4core.clone(
            name='data0_l2_tensor',
            strides=None,
            core_map=v_core_map,
        )
        # SHTensor(name='data1_l2_tensor', dtype=self.dtype,
        #                             shape=tile_shape, addr=data1_l2_4core.addr, location=BufferType.L2, strides=None,
        #                             core_map=v_core_map,)

        reduce_l2_tensor = SHTensor(
            name='reduce_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )

        reduce_l2_4core = SHTensor(
            name='reduce_l2_tensor',
            dtype=self.dtype,
            shape=tile_shape,
            addr=tmp_space_2,
            location=BufferType.L2,
            strides=strides_4core,
        )

        reduce_tcm_tensor = out_tensor.clone(
            name='reduce_tcm_tensor',
            shape=tile_shape,
            addr=tcm_space3,
            tcm_region=tcm_region3,
        )

        ####Gen kernel
        kernels = {}
        k_hub_data_to_tmpspce = KlTDMA('hub_data_to_hub_tmpspce')
        k_hub_data_to_tmpspce.construct([tile_tensor], [local_tcm_tensor], {})
        k_hub_data_to_tmpspce.set_sbarrier([7])
        kernels['hub_data_to_hub_tmpspce'] = k_hub_data_to_tmpspce

        k_write_data_to_hub = KlTDMA('write_data_to_hub')
        k_write_data_to_hub.construct([tile_tensor], [hub_tcm_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_sbarrier([1])
        k_write_data_to_hub.set_inter_sbarrier([13])
        k_write_data_to_hub.set_inter_wbarrier([11])
        kernels['write_data_to_hub'] = k_write_data_to_hub

        k_write_data_to_other_die = KlTDMA('write_data_to_other_die')
        k_write_data_to_other_die.construct([hub_tcm_all_tensor], [remote_tcm_all_tensor], {})
        k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
        k_write_data_to_other_die.set_wbarrier([7])
        k_write_data_to_other_die.set_sbarrier([2])
        k_write_data_to_other_die.set_inter_wbarrier([13])
        k_write_data_to_other_die.set_inter_sbarrier([12])
        kernels['write_data_to_other_die'] = k_write_data_to_other_die

        hub_broadcast_data_to_other_tile = KlTDMA('hub_broadcast_data_to_other_tile')
        hub_broadcast_data_to_other_tile.construct([remote_tcm_tensor], [broadcast_tcm_tensor], {})  ##### Hub tile to other tile
        hub_broadcast_data_to_other_tile.set_head_addr_id(5)
        hub_broadcast_data_to_other_tile.set_wbarrier([1])
        hub_broadcast_data_to_other_tile.set_sbarrier([2])
        hub_broadcast_data_to_other_tile.set_inter_wbarrier([12])
        kernels['hub_broadcast_data_to_other_tile'] = hub_broadcast_data_to_other_tile

        all_write_data0_to_l2 = KlRDMA('write_data0_to_l2')
        all_write_data0_to_l2.construct([ori_tensor], [data0_l2_4core], {})
        all_write_data0_to_l2.set_wbarrier([2])
        all_write_data0_to_l2.set_sbarrier([3])
        kernels['write_data0_to_l2'] = all_write_data0_to_l2

        all_write_data1_to_l2 = KlRDMA('write_data1_to_l2')
        all_write_data1_to_l2.construct([broadcast_tcm_tensor], [data1_l2_4core], {})
        all_write_data1_to_l2.set_sbarrier([4])
        kernels['write_data1_to_l2'] = all_write_data1_to_l2

        # reduce
        k_reduce_data_all_tile = AddKernel('reduce_data_all_tile')
        k_reduce_data_all_tile.construct([data0_l2_tensor, data1_l2_tensor], [reduce_l2_tensor], {})
        k_reduce_data_all_tile.set_wbarrier([3, 4])
        k_reduce_data_all_tile.set_sbarrier([5])
        kernels['reduce_data_all_tile'] = k_reduce_data_all_tile

        k_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_write_data_to_local_die.construct([reduce_l2_4core], [reduce_tcm_tensor], {})
        k_write_data_to_local_die.set_wbarrier([5])
        if sbarrier is not None:
            k_write_data_to_local_die.set_sbarrier(sbarrier)
        kernels['hub_write_data_to_local_die'] = k_write_data_to_local_die

        return kernels

    def gen_jobs_4d_tcm(self, kernels, lid, HUB_TILE_ID):
        all_reduce_job = SHJob()
        k_write_data_to_hub = kernels['write_data_to_hub']
        hub_broadcast_data_to_other_tile = kernels['hub_broadcast_data_to_other_tile']
        k_hub_data_to_tmpspce = kernels['hub_data_to_hub_tmpspce']
        k_write_data_to_other_die = kernels['write_data_to_other_die']
        all_write_data0_to_l2 = kernels['write_data0_to_l2']
        all_write_data1_to_l2 = kernels['write_data1_to_l2']
        k_reduce_data_all_tile = kernels['reduce_data_all_tile']
        k_write_data_to_local_die = kernels['hub_write_data_to_local_die']

        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job._fn(hub_broadcast_data_to_other_tile)

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job._fn(k_hub_data_to_tmpspce)  # tcm tmp space, all shape
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([11])

            all_reduce_job._fn(k_write_data_to_other_die)
            all_reduce_job.scalar_wait(False, [2])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([2])
            all_reduce_job.scalar_wait(True, [12])  # d2d sync
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([12])

        all_reduce_job._fn(all_write_data0_to_l2)
        all_reduce_job._fn(all_write_data1_to_l2)
        all_reduce_job._fn(k_reduce_data_all_tile)
        all_reduce_job._fn(k_write_data_to_local_die)
        return all_reduce_job

    def lower_4d_tdma(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        lid = Var("lid", SHType.int32)

        tcm_space1 = self.tensor_out_list[1].addr
        tcm_region1 = self.tensor_out_list[1].tcm_region
        tcm_space2 = self.tensor_out_list[2].addr
        tcm_region2 = self.tensor_out_list[2].tcm_region
        # tcm_space3 = self.tensor_out_list[3].addr
        # tcm_region3 = self.tensor_out_list[3].tcm_region

        # core_num = L2.CORE_NUM
        core_num = 1

        all_reduce_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            all_reduce_job.loading_variable(vars_list, self.vars_address)
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        all_reduce_job.set_inter_barrier_semaphore(13, tile_num - 1)
        HUB_TILE_ID = 0
        # 1
        kernels = self.gen_kernels_4d_tcm(
            lid,
            [
                [self.tensor_in_list[0].addr, self.tensor_in_list[0].tcm_region],
                [tcm_space1, tcm_region1],
                [tcm_space2, tcm_region2],
                [self.tensor_out_list[0].addr, self.tensor_out_list[0].tcm_region],
            ],
            [6],
            core_num,
        )
        all_reduce_job._job(self.gen_jobs_4d_tcm(kernels, lid, HUB_TILE_ID))

        # 2
        kernels = self.gen_kernels_4d_tcm(
            lid,
            [[self.tensor_out_list[0].addr, self.tensor_out_list[0].tcm_region], [tcm_space1, tcm_region1], [tcm_space2, tcm_region2],
             [self.tensor_out_list[0].addr, self.tensor_out_list[0].tcm_region]],
            [6],
            core_num,
        )
        all_reduce_job.scalar_wait(False, [6])
        all_reduce_job._job(self.gen_jobs_4d_tcm(kernels, lid, HUB_TILE_ID))

        # 3
        kernels = self.gen_kernels_4d_tcm(
            lid,
            [[self.tensor_out_list[0].addr, self.tensor_out_list[0].tcm_region], [tcm_space1, tcm_region1], [tcm_space2, tcm_region2],
             [self.tensor_out_list[0].addr, self.tensor_out_list[0].tcm_region]],
            self.sbarrier,
            core_num,
        )
        all_reduce_job.scalar_wait(False, [6])
        all_reduce_job._job(self.gen_jobs_4d_tcm(kernels, lid, HUB_TILE_ID))
        all_reduce_job.set_inter_barrier_semaphore(13, 1)

        return all_reduce_job

    def gen_kernel_4d_l2(self, tile_shape, all_shape, loops_i, loops_size, lid, core_num):

        def d2d_add(local_l2_addr, remote_l2_addr, data0_addr, data1_addr, reduce_addr, barriers):
            hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                         dtype=self.dtype,
                                         shape=all_shape,
                                         addr=local_l2_addr,
                                         location=BufferType.L2,
                                         strides=None)
            remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                            dtype=self.dtype,
                                            shape=all_shape,
                                            addr=remote_l2_addr,
                                            location=BufferType.NOC_L2,
                                            strides=None,
                                            inter_addr_id=9)
            k_write_data_to_other_die = KlWDMA('write_data_to_other_die')
            k_write_data_to_other_die.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
            k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile
            k_write_data_to_other_die.set_inter_sbarrier([barriers[0]])
            k_write_data_to_other_die.set_wbarrier([13])
            k_write_data_to_other_die.set_sbarrier([12])

            data0_l2_all_tensor = SHTensor(
                name='data0_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=data0_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            data1_l2_all_tensor = SHTensor(
                name='data0_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=data1_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            reduce_l2_all_tensor = SHTensor(
                name='reduce_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=reduce_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            k_reduce_data_all_die = AddKernel('reduce_data_all_die')
            k_reduce_data_all_die.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
            k_reduce_data_all_die.set_inter_wbarrier([barriers[0]])
            k_reduce_data_all_die.set_wbarrier([12])
            k_reduce_data_all_die.set_sbarrier([13])
            return k_write_data_to_other_die, k_reduce_data_all_die

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000
        tmp_space_3 = 0x30000

        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        #### Tensor & Kernel
        kernels = {}

        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
            addr=in_tensor.addr + loops_i * loops_size,
            tcm_region=in_tensor.tcm_region,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size
        local_l2_tensor = SHTensor(name='local_tcm_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0,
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
                                 inter_addr_id=5)
        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        kernels['k_write_data_to_hub'] = k_write_data_to_hub

        # local_l2_addr, remote_l2_addr, data0_addr, data1_addr, reduce_addr
        k_write_data_to_other_die1, k_reduce_data_all_die1 = d2d_add(tmp_space_0, tmp_space_1, tmp_space_0, tmp_space_1, tmp_space_2, [12])
        kernels['k_write_data_to_other_die1'] = k_write_data_to_other_die1
        kernels['k_reduce_data_all_die1'] = k_reduce_data_all_die1
        k_write_data_to_other_die2, k_reduce_data_all_die2 = d2d_add(tmp_space_1, tmp_space_3, tmp_space_2, tmp_space_3, tmp_space_1, [11])
        kernels['k_write_data_to_other_die2'] = k_write_data_to_other_die2
        kernels['k_reduce_data_all_die2'] = k_reduce_data_all_die2
        k_write_data_to_other_die3, k_reduce_data_all_die3 = d2d_add(tmp_space_3, tmp_space_0, tmp_space_0, tmp_space_1, tmp_space_2, [10])
        kernels['k_write_data_to_other_die3'] = k_write_data_to_other_die3
        kernels['k_reduce_data_all_die3'] = k_reduce_data_all_die3

        broadcast_addr = tmp_space_2
        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=broadcast_addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )
        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=broadcast_addr,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)
        k_hub_broadcast_data_to_other_die = KlWDMA('hub_broadcast_data_to_other_die')
        k_hub_broadcast_data_to_other_die.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_die.set_head_addr_id(6)  ##### Hub tile broadcast
        kernels['k_hub_broadcast_data_to_other_die'] = k_hub_broadcast_data_to_other_die

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_2,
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

        k_hub_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_hub_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        kernels['k_hub_write_data_to_local_die'] = k_hub_write_data_to_local_die
        return kernels

    def gen_jobs_4d_l2_multi_tile(self, kernels, lid, HUB_TILE_ID):
        k_read_data = kernels['k_read_data']
        k_write_data_to_hub = kernels['k_write_data_to_hub']
        k_write_data_to_other_die1 = kernels['k_write_data_to_other_die1']
        k_reduce_data_all_die1 = kernels['k_reduce_data_all_die1']
        k_write_data_to_other_die2 = kernels['k_write_data_to_other_die2']
        k_reduce_data_all_die2 = kernels['k_reduce_data_all_die2']
        k_write_data_to_other_die3 = kernels['k_write_data_to_other_die3']
        k_reduce_data_all_die3 = kernels['k_reduce_data_all_die3']
        k_hub_broadcast_data_to_other_die = kernels['k_hub_broadcast_data_to_other_die']
        k_hub_write_data_to_local_die = kernels['k_hub_write_data_to_local_die']

        all_reduce_job = SHJob()

        k_read_data.set_sbarrier([0])
        all_reduce_job._fn(k_read_data)
        with all_reduce_job._if(lid != HUB_TILE_ID):
            k_write_data_to_hub.set_wbarrier([0])
            k_write_data_to_hub.set_sbarrier([5])
            k_write_data_to_hub.set_inter_wbarrier([2])
            k_write_data_to_hub.set_inter_sbarrier([1])
            all_reduce_job._fn(k_write_data_to_hub)
            all_reduce_job.scalar_wait(False, [5])
            all_reduce_job.scalar_wait(True, [3])

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job.set_scalar_addr_id(6)
            all_reduce_job.scalar_set_inter_barrier([2])

            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")

            all_reduce_job.scalar_wait(True, [1])
            all_reduce_job.scalar_wait(False, [0])
            all_reduce_job.scalar_set([13])
            all_reduce_job._fn(k_write_data_to_other_die1)
            all_reduce_job._fn(k_reduce_data_all_die1)
            all_reduce_job._fn(k_write_data_to_other_die2)
            all_reduce_job._fn(k_reduce_data_all_die2)
            all_reduce_job._fn(k_write_data_to_other_die3)
            all_reduce_job._fn(k_reduce_data_all_die3)
            all_reduce_job.scalar_wait(False, [13])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([13])

            k_hub_broadcast_data_to_other_die.set_inter_sbarrier([3])
            k_hub_broadcast_data_to_other_die.set_wbarrier([13])
            k_hub_broadcast_data_to_other_die.set_sbarrier([11])
            all_reduce_job._fn(k_hub_broadcast_data_to_other_die)
            all_reduce_job.scalar_wait(False, [11])
        k_hub_write_data_to_local_die.set_sbarrier([14])
        all_reduce_job._fn(k_hub_write_data_to_local_die)
        return all_reduce_job

    def gen_jobs_4d_l2_single_tile(self, kernels, lid, HUB_TILE_ID):
        k_read_data = kernels['k_read_data']
        k_write_data_to_hub = kernels['k_write_data_to_hub']
        k_write_data_to_other_die1 = kernels['k_write_data_to_other_die1']
        k_reduce_data_all_die1 = kernels['k_reduce_data_all_die1']
        k_write_data_to_other_die2 = kernels['k_write_data_to_other_die2']
        k_reduce_data_all_die2 = kernels['k_reduce_data_all_die2']
        k_write_data_to_other_die3 = kernels['k_write_data_to_other_die3']
        k_reduce_data_all_die3 = kernels['k_reduce_data_all_die3']
        k_hub_broadcast_data_to_other_die = kernels['k_hub_broadcast_data_to_other_die']
        k_hub_write_data_to_local_die = kernels['k_hub_write_data_to_local_die']

        all_reduce_job = SHJob()

        k_read_data.set_sbarrier([0])
        all_reduce_job._fn(k_read_data)

        all_reduce_job.scalar_wait(False, [0])
        all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
        all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
        all_reduce_job.set_scalar_addr_id(9)  # to other die
        all_reduce_job.scalar_set_dnoc_inter_barrier([3])
        all_reduce_job.scalar_wait(True, [3])
        all_reduce_job.scalar_set([13])
        all_reduce_job._fn(k_write_data_to_other_die1)
        all_reduce_job._fn(k_reduce_data_all_die1)
        all_reduce_job._fn(k_write_data_to_other_die2)
        all_reduce_job._fn(k_reduce_data_all_die2)
        all_reduce_job._fn(k_write_data_to_other_die3)
        all_reduce_job._fn(k_reduce_data_all_die3)
        all_reduce_job.scalar_wait(False, [13])
        all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
        all_reduce_job.scalar_set([13])

        k_hub_write_data_to_local_die.set_wbarrier([13])
        k_hub_write_data_to_local_die.set_sbarrier([14])
        all_reduce_job._fn(k_hub_write_data_to_local_die)
        return all_reduce_job

    def gen_jobs_4d_l2(self, kernels, lid, HUB_TILE_ID, tile_num):
        if tile_num > 1:
            return self.gen_jobs_4d_l2_multi_tile(kernels, lid, HUB_TILE_ID)
        elif tile_num == 1:
            return self.gen_jobs_4d_l2_single_tile(kernels, lid, HUB_TILE_ID)
        else:
            assert False, f"tile_num == {tile_num} not support !"

    def lower_4d_tiling(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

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

        all_reduce_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            all_reduce_job.loading_variable(vars_list, self.vars_address)

        die_id = Var('die_id', SHType.int32)
        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        HUB_TILE_ID = 0

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            all_reduce_job._job(self.c1dn_fetch_en(lid, 0, 9, die_id, 4))

        if tile_num > 1:
            all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        all_reduce_job.scalar_set([14])
        kernels = self.gen_kernel_4d_l2(tile_shape, all_shape, loops_i, np.prod(tile_shape) * ele_bytes, lid, core_num)
        loops = all_reduce_job._var_init('loops', SHType.int32, loops_)
        with all_reduce_job._for(loops_i, 0, loops_i < loops, 1):
            all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(self.gen_jobs_4d_l2(kernels, lid, HUB_TILE_ID, tile_num))
            # all_reduce_job.scalar_set([14])

        kernels = self.gen_kernel_4d_l2(rest_tile_shape, rest_all_shape, loops, np.prod(tile_shape) * ele_bytes, lid, core_num)
        rest = all_reduce_job._var_init('rest', SHType.int32, rest_)
        with all_reduce_job._if(rest != 0):
            all_reduce_job.scalar_wait(False, [14])
            all_reduce_job._job(self.gen_jobs_4d_l2(kernels, lid, HUB_TILE_ID, tile_num))
            # all_reduce_job.scalar_set([14])
        all_reduce_job.scalar_wait(False, [14])

        if tile_num > 1:
            all_reduce_job.set_inter_barrier_semaphore(1, 1)
        if self.sbarrier is not None:
            all_reduce_job.scalar_set(self.sbarrier)

        return all_reduce_job

    def lower_4d_l2(self):

        def d2d_add(local_l2_addr, remote_l2_addr, data0_addr, data1_addr, reduce_addr):
            hub_l2_all_tensor = SHTensor(name='hub_l2_all_tensor',
                                         dtype=self.dtype,
                                         shape=all_shape,
                                         addr=local_l2_addr,
                                         location=BufferType.L2,
                                         strides=None)
            remote_l2_all_tensor = SHTensor(name='remote_l2_tensor',
                                            dtype=self.dtype,
                                            shape=all_shape,
                                            addr=remote_l2_addr,
                                            location=BufferType.NOC_L2,
                                            strides=None,
                                            inter_addr_id=9)
            k_write_data_to_other_die = KlWDMA('write_data_to_other_die')
            k_write_data_to_other_die.construct([hub_l2_all_tensor], [remote_l2_all_tensor], {})
            k_write_data_to_other_die.set_head_addr_id(9)  ###### send to D2D tile

            # k_write_data_to_other_die.set_inter_wbarrier([1])
            k_write_data_to_other_die.set_inter_sbarrier([11])
            k_write_data_to_other_die.set_wbarrier([13])
            k_write_data_to_other_die.set_sbarrier([12])

            data0_l2_all_tensor = SHTensor(
                name='data0_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=data0_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            data1_l2_all_tensor = SHTensor(
                name='data0_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=data1_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            reduce_l2_all_tensor = SHTensor(
                name='reduce_l2_all_tensor',
                dtype=self.dtype,
                shape=all_shape,
                addr=reduce_addr,
                location=BufferType.L2,
                strides=None,
                core_map=v_core_map,
            )
            k_reduce_data_all_die = AddKernel('reduce_data_all_die')
            k_reduce_data_all_die.construct([data0_l2_all_tensor, data1_l2_all_tensor], [reduce_l2_all_tensor], {})
            k_reduce_data_all_die.set_inter_wbarrier([11])
            k_reduce_data_all_die.set_wbarrier([12])
            k_reduce_data_all_die.set_sbarrier([13])
            return k_write_data_to_other_die, k_reduce_data_all_die

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        lid = Var("lid", SHType.int32)
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        tmp_space_0 = 0x0
        tmp_space_1 = 0x10000
        tmp_space_2 = 0x20000
        tmp_space_3 = 0x30000

        ele_bytes = self.tensor_in_list[0].ele_bytes
        # core_num = L2.CORE_NUM
        core_num = 1
        tile_num = self.tensor_in_list[0].tile_map.tile_num

        all_shape = in_tensor.shape
        tile_shape = (1, np.prod(in_tensor.shape[1:]))
        core_shape = (1, tile_shape[-1] // core_num)
        v_core_map = ParallelDataMap(1, core_num, [i for i in range(core_num)])

        #### Tensor & Kernel
        tile_tensor = in_tensor.clone(
            name='send_tcm_tensor',
            shape=tile_shape,
            addr=in_tensor.addr,
            tcm_region=in_tensor.tcm_region,
        )
        tile_size = tile_tensor.size
        offset = lid * tile_size
        local_l2_tensor = SHTensor(name='local_tcm_tensor',
                                   dtype=self.dtype,
                                   shape=tile_tensor.shape,
                                   addr=tmp_space_0,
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
                                 inter_addr_id=5)
        k_write_data_to_hub = KlWDMA('write_data_to_hub')
        k_write_data_to_hub.construct([local_l2_tensor], [hub_l2_tensor], {})
        k_write_data_to_hub.set_head_addr_id(5)  ###### to HUB tile 0
        k_write_data_to_hub.set_wbarrier([0])
        k_write_data_to_hub.set_sbarrier([5])
        k_write_data_to_hub.set_inter_sbarrier([1])

        # local_l2_addr, remote_l2_addr, data0_addr, data1_addr, reduce_addr
        k_write_data_to_other_die1, k_reduce_data_all_die1 = d2d_add(tmp_space_0, tmp_space_1, tmp_space_0, tmp_space_1, tmp_space_2)
        k_write_data_to_other_die2, k_reduce_data_all_die2 = d2d_add(tmp_space_1, tmp_space_3, tmp_space_2, tmp_space_3, tmp_space_1)
        k_write_data_to_other_die3, k_reduce_data_all_die3 = d2d_add(tmp_space_3, tmp_space_0, tmp_space_0, tmp_space_1, tmp_space_2)

        broadcast_addr = tmp_space_2
        reduce_l2_all_tensor = SHTensor(
            name='reduce_l2_all_tensor',
            dtype=self.dtype,
            shape=all_shape,
            addr=broadcast_addr,
            location=BufferType.L2,
            strides=None,
            core_map=v_core_map,
        )
        broadcast_l2_all_tensor = SHTensor(name='broadcast_l2_all_tensor',
                                           dtype=self.dtype,
                                           shape=all_shape,
                                           addr=broadcast_addr,
                                           location=BufferType.NOC_L2,
                                           strides=None,
                                           inter_addr_id=6)
        k_hub_broadcast_data_to_other_die = KlWDMA('hub_broadcast_data_to_other_die')
        k_hub_broadcast_data_to_other_die.construct([reduce_l2_all_tensor], [broadcast_l2_all_tensor], {})
        k_hub_broadcast_data_to_other_die.set_head_addr_id(6)  ##### Hub tile broadcast
        k_hub_broadcast_data_to_other_die.set_inter_sbarrier([3])
        k_hub_broadcast_data_to_other_die.set_wbarrier([13])
        k_hub_broadcast_data_to_other_die.set_sbarrier([11])

        local_out_l2_tensor = SHTensor(name='out_l2_tensor_buffer',
                                       dtype=self.dtype,
                                       shape=tile_tensor.shape,
                                       addr=offset + tmp_space_2,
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
        # k_write_data_to_local_die = KlWDMA('write_data_to_local_die')
        # k_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        # k_write_data_to_local_die.set_inter_wbarrier([3])
        # k_write_data_to_local_die.set_wbarrier([5])
        # if self.sbarrier is not None:
        #     k_write_data_to_local_die.set_sbarrier(self.sbarrier)

        k_hub_write_data_to_local_die = KlWDMA('hub_write_data_to_local_die')
        k_hub_write_data_to_local_die.construct([local_out_l2_tensor], [tile_out_tensor], {})
        ## k_hub_write_data_to_local_die.set_inter_wbarrier([11])
        # k_hub_write_data_to_local_die.set_wbarrier([11])
        if self.sbarrier is not None:
            k_hub_write_data_to_local_die.set_sbarrier(self.sbarrier)

        ####Gen job
        all_reduce_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            all_reduce_job.loading_variable(vars_list, self.vars_address)

        lid = Var('lid', SHType.int32)

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")
        all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        all_reduce_job.set_cross_die([9])
        all_reduce_job.set_inter_barrier_semaphore(1, tile_num - 1)

        all_reduce_job._fn(k_read_data)

        HUB_TILE_ID = 0
        with all_reduce_job._if(lid != HUB_TILE_ID):
            all_reduce_job._fn(k_write_data_to_hub)
            # all_reduce_job._fn(k_write_data_to_local_die)
            all_reduce_job.scalar_wait(False, [5])
            all_reduce_job.scalar_wait(True, [3])

        with all_reduce_job._if(lid == HUB_TILE_ID):
            all_reduce_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")

            all_reduce_job.scalar_wait(True, [1])
            all_reduce_job.scalar_wait(False, [0])
            all_reduce_job.scalar_set([13])
            all_reduce_job._fn(k_write_data_to_other_die1)
            all_reduce_job._fn(k_reduce_data_all_die1)
            all_reduce_job._fn(k_write_data_to_other_die2)
            all_reduce_job._fn(k_reduce_data_all_die2)
            all_reduce_job._fn(k_write_data_to_other_die3)
            all_reduce_job._fn(k_reduce_data_all_die3)

            all_reduce_job._fn(k_hub_broadcast_data_to_other_die)
            # all_reduce_job._fn(k_hub_write_data_to_local_die)
            all_reduce_job.scalar_wait(False, [11])
            all_reduce_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            all_reduce_job.scalar_set([11])
            all_reduce_job.scalar_wait(False, [11])
        all_reduce_job._fn(k_hub_write_data_to_local_die)
        all_reduce_job.set_inter_barrier_semaphore(1, 1)

        return all_reduce_job

    def lower_4d(self):
        mode = 1
        if mode == 1:
            return self.lower_4d_tiling()
        elif mode == 2:
            return self.lower_4d_tdma()
        else:
            return self.lower_4d_l2()

    def lower(self):
        self.dtype = self.tensor_in_list[0].dtype
        if self.attrs['server_chip_die_info'][2] == 2:
            return self.lower_2d()
        elif self.attrs['server_chip_die_info'][2] == 4:
            return self.lower_4d()
        else:
            assert False, 'Not Support!'
