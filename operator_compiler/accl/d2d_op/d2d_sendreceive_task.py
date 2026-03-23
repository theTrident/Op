import numpy as np
from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType, L2
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA

NET_SYNC_FLAG = True


class D2DSendReceiveTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def d2d_fetch_en(self, lid, center_tile, communication_id):
        job = SHJob()
        with job._if(lid == center_tile):
            job.set_scalar_addr_id(communication_id)
            job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
            job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[0]);\n")
            job._fn(f"SCALAR_DNOC_SET_CUSTOM_REG(1, 1);\n")
            job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
            job._fn(f"while(GET_CUSTOM_REG(1)==0){{}};\n")
            job._fn(f"SET_CUSTOM_REG(1, 0);\n")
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

    def lower_l2(self):
        # die0 -> die1, multi tile L2
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        die0 = self.attrs['D2D_from'][0]
        die1 = self.attrs['D2D_to'][0]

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
        k_send_data.set_head_addr_id(9)  ###### send to other die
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
        if self.sbarrier is not None:
            k_write_data_to_out_addr.set_sbarrier(self.sbarrier)

        d2d_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            d2d_job.loading_variable(vars_list, self.vars_address)

        die_id = Var('die_id', SHType.int32)
        d2d_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        d2d_job.set_inter_barrier_semaphore(1, tile_num - 1)
        d2d_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        d2d_job.set_cross_die([9])
        HUB_TILE_ID = 0
        with d2d_job._if((die_id & 0xf) == die0):
            d2d_job._fn(k_read_data)
            with d2d_job._if(lid != HUB_TILE_ID):
                d2d_job._fn(k_write_data_to_hub)
            with d2d_job._if(lid == HUB_TILE_ID):
                d2d_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
                d2d_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
                d2d_job._fn(k_send_data)
                d2d_job.scalar_wait(False, [3])
                d2d_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
                d2d_job.scalar_set([3])
            d2d_job.scalar_wait(False, [3])
            if self.sbarrier is not None:
                d2d_job.scalar_set(self.sbarrier)
        with d2d_job._if((die_id & 0xf) == die1):
            with d2d_job._if(lid == HUB_TILE_ID):
                d2d_job._fn(k_hub_broadcast_data_to_other_tile)
            with d2d_job._if(lid != HUB_TILE_ID):
                d2d_job.scalar_wait(True, [4])
                d2d_job.scalar_set([5])
            d2d_job._fn(k_write_data_to_out_addr)
        d2d_job.set_inter_barrier_semaphore(1, 1)
        return d2d_job

    def gen_kernel_2d_l2(self, tile_shape, loops_i, loops_size, lid):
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
        k_send_data.set_head_addr_id(9)  ###### send to other die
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

    def gen_jobs_2d_l2(self, kernels, die_id, lid, HUB_TILE_ID, die):
        k_read_data = kernels['k_read_data']
        k_write_data_to_hub = kernels['k_write_data_to_hub']
        k_send_data = kernels['k_send_data']
        k_hub_broadcast_data_to_other_tile = kernels['k_hub_broadcast_data_to_other_tile']
        k_write_data_to_out_addr = kernels['k_write_data_to_out_addr']

        die0 = self.attrs['D2D_from'][0]
        die1 = self.attrs['D2D_to'][0]

        d2d_job = SHJob()
        with d2d_job._if((die_id & 0xf) == die0):
            k_read_data.set_sbarrier([0])
            d2d_job._fn(k_read_data)
            with d2d_job._if(lid != HUB_TILE_ID):
                k_write_data_to_hub.set_wbarrier([0])
                k_write_data_to_hub.set_sbarrier([3])
                k_write_data_to_hub.set_inter_wbarrier([5])
                k_write_data_to_hub.set_inter_sbarrier([1])
                d2d_job._fn(k_write_data_to_hub)
            with d2d_job._if(lid == HUB_TILE_ID):
                d2d_job.scalar_wait(False, [0])
                d2d_job.set_scalar_addr_id(6)
                d2d_job.scalar_set_inter_barrier([5])
                d2d_job._fn(f"while(!SCALAR_REQUIRE_D2D_LOCK(1,0));\n")
                d2d_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
                d2d_job.scalar_set([7])
                k_send_data.set_inter_wbarrier([1, 6])
                k_send_data.set_inter_sbarrier([2])
                k_send_data.set_wbarrier([7])
                k_send_data.set_sbarrier([3])
                d2d_job._fn(k_send_data)
                d2d_job.scalar_wait(False, [3])
                d2d_job._fn(f"SCALAR_RELEASE_D2D_LOCK(1,0);\n")
                d2d_job.scalar_set([3])
            d2d_job.scalar_wait(False, [3])
            d2d_job.scalar_set([6])
        with d2d_job._if((die_id & 0xf) == die1):
            with d2d_job._if(lid == HUB_TILE_ID):
                d2d_job.set_scalar_addr_id(9)  # to other die
                d2d_job.scalar_set_dnoc_inter_barrier([6])
                k_hub_broadcast_data_to_other_tile.set_inter_wbarrier([1, 2])
                k_hub_broadcast_data_to_other_tile.set_inter_sbarrier([4])
                k_hub_broadcast_data_to_other_tile.set_sbarrier([5])
                d2d_job._fn(k_hub_broadcast_data_to_other_tile)
            with d2d_job._if(lid != HUB_TILE_ID):
                d2d_job.set_scalar_addr_id(5)
                d2d_job.scalar_set_inter_barrier([1])
                d2d_job.scalar_wait(True, [4])
                d2d_job.scalar_set([5])
            k_write_data_to_out_addr.set_wbarrier([5])
            k_write_data_to_out_addr.set_sbarrier([6])
            d2d_job._fn(k_write_data_to_out_addr)
        d2d_job.scalar_wait(False, [6])
        return d2d_job

    def lower_tiling(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        lid = Var("lid", SHType.int32)

        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]

        # core_num = L2.CORE_NUM
        core_num = 1
        ele_bytes = in_tensor.ele_bytes
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        limit = (((L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // 2) // tile_num) // 16) * 16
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

        d2d_job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            d2d_job.loading_variable(vars_list, self.vars_address)

        die_id = Var('die_id', SHType.int32)
        d2d_job._fn(f"int8_t die_id = GET_DIE_ID();\n")
        d2d_job.set_inter_barrier_semaphore(1, tile_num - 1)
        noc_id = 5
        sync_barrier = 9
        d2d_job.set_inter_barrier_semaphore(sync_barrier, tile_num - 1)
        d2d_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
        d2d_job.set_cross_die([9])
        HUB_TILE_ID = 0
        d2d_job.scalar_set([14])

        if 'fetch_en' in self.attrs and self.attrs['fetch_en'] == 0:
            pass
        else:
            d2d_job._job(self.d2d_fetch_en(lid, 0, 9))

        if NET_SYNC_FLAG:
            with d2d_job._if((die_id & 0xf) == 1):
                d2d_job._fn(f"while(GET_CUSTOM_REG(2)==1){{}};\n")
                d2d_job._fn(f"SET_CUSTOM_REG(2, 1);\n")

        kernels = self.gen_kernel_2d_l2(tile_shape, loops_i, np.prod(tile_shape) * ele_bytes, lid)
        loops = d2d_job._var_init('loops', SHType.int32, loops_)
        with d2d_job._for(loops_i, 0, loops_i < loops, 1):
            d2d_job.scalar_wait(False, [14])
            d2d_job._job(self.gen_jobs_2d_l2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            # d2d_job._job(self.global_sync(lid, HUB_TILE_ID, noc_id, sync_barrier, 8))
            d2d_job.scalar_set([14])

        kernels = self.gen_kernel_2d_l2(rest_tile_shape, loops, np.prod(tile_shape) * ele_bytes, lid)
        rest = d2d_job._var_init('rest', SHType.int32, rest_)
        with d2d_job._if(rest != 0):
            d2d_job.scalar_wait(False, [14])
            d2d_job._job(self.gen_jobs_2d_l2(kernels, die_id, lid, HUB_TILE_ID, [0, 1]))
            # d2d_job._job(self.global_sync(lid, HUB_TILE_ID, noc_id, sync_barrier, 8))
            d2d_job.scalar_set([14])

        d2d_job.scalar_wait(False, [14])
        d2d_job.set_inter_barrier_semaphore(1, 1)
        d2d_job.set_inter_barrier_semaphore(sync_barrier, 1)

        if self.sbarrier is not None:
            d2d_job.scalar_set(self.sbarrier)

        return d2d_job

    def lower(self):
        self.dtype = self.tensor_in_list[0].dtype
        mode = 1
        if mode == 1:
            return self.lower_tiling()
        else:
            return self.lower_l2()
