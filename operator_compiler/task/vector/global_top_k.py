from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.operator_compiler.task.vector.helper.schedule import NocKind
from AGOPS.utility import L2, SHType, Var, ParallelDataMap, SHTensor, BufferType, VectorAttrs
from AGOPS.operator_compiler.kernel import KTop16, KlWDMA, KlRDMA, KlTDMA


class GlobalTopKTask(VecTask):
    """
    Global Top-K Task
    
    Data flow (aligned wrapper):
    1. Each tile executes local topk, outputs [values(k), local_indices(k)]
    2. Convert local_indices to global_indices: global_idx = local_idx + tile_id * input_len
    3. Gather [values, global_indices] from all tiles to tile 0
    4. Tile 0 executes global topk, outputs [final_values(k), positions(k)]
    5. Tile 0 uses positions to index gathered global_indices, gets final_global_indices
    6. Broadcast [final_values, final_global_indices] to all tiles
    7. All tiles store results
    
    """

    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE * 4]  # input
        self.block_1 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 5]  # local topk
        self.block_2 = [L2.L2_GROUP_SIZE * 5, L2.L2_GROUP_SIZE * 7]  # noc gather
        self.block_3 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # global topk
    
    def shape_norm(self):
        s = self.tensor_in_list[0].shape
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, 4, s[-1] // 4))

    def create_load_kernel(self, sch: VecSchedule):
        l_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        t1 = self.tensor_in_list[0]
        k_load, t_in = sch.load_pattern(t1, self.block_0[0], l_info)
        return k_load, t_in
    
    def create_local_top16_kernel(self, sch: VecSchedule, t_in: SHTensor):
        # local topk
        k_top16, t_top16 = sch.compute(KTop16, [t_in], self.block_1[0], attrs=self.attrs, dst_dtype=SHType.fp32)
        return k_top16, t_top16
    
    def create_gather_kernel(self, sch: VecSchedule, t_top16: SHTensor, lid: Var, 
                              k_aligned: int, data_per_tile_aligned: int):
        # noc gather
        t_src = t_top16.clone(
            name='gather_src',
            shape=(1, 2 * k_aligned),
            addr=self.block_1[0],
            strides=None
        )
        noc_dst_addr = self.block_2[0] + lid * data_per_tile_aligned
        k_gather, t_gathered = sch.noc_write(t_src, noc_dst_addr, NocKind.noc_gather)
        return k_gather

    def create_local_copy_kernel(self, sch: VecSchedule, t_top16: SHTensor, k_aligned: int):
        # local copy in tile 0(tdma)
        t_src = t_top16.clone(
            name='local_copy_src',
            shape=(1, 2 * k_aligned),
            addr=self.block_1[0],
            strides=None,
            loc=BufferType.L2
        )
        dst_addr = self.block_2[0]
        t_dst = t_src.clone(name='local_copy_dst', addr=dst_addr, loc=BufferType.L2)
        k_local_copy = KlTDMA('local_copy')
        k_local_copy.construct([t_src], [t_dst], {})
        return k_local_copy
    
    def create_global_top16_kernel(self, sch: VecSchedule, tile_num: int, k_aligned: int):
        # global topk
        total_floats = tile_num * 2 * k_aligned
        total_floats_padded = ((total_floats + 3) // 4) * 4
        
        t_all = SHTensor(
            name='all_data',
            dtype=SHType.fp32,
            shape=(1, 4, total_floats_padded // 4),
            strides=None,
            addr=self.block_2[0],
            location=BufferType.L2
        )
        
        k_global_top16, t_global_result = sch.compute(
            KTop16, [t_all], self.block_3[0], 
            attrs=self.attrs, dst_dtype=SHType.fp32
        )
        return k_global_top16, t_global_result
    
    def create_broadcast_kernel(self, sch: VecSchedule, t_global_result: SHTensor, k_aligned: int):
        # broadcast
        broadcast_size = 2 * k_aligned
        t_broadcast_src = t_global_result.clone(
            name='broadcast_src',
            shape=(1, broadcast_size)
        )
        k_broadcast, t_broadcast = sch.noc_write(
            t_broadcast_src, self.block_3[0], NocKind.noc_broadcast
        )
        return k_broadcast, t_broadcast
    
    def create_store_kernels(self, sch: VecSchedule, t_result: SHTensor, k: int, k_aligned: int):
        # store kernel
        s_info = SplitInfo(LayoutKind.ELEMENT_WISE)
        t_final = sch.reshape(t_result, (2, k_aligned))
        
        pad_size = 32
        k_pad, t_pad = sch.pad(t_final, 1, pad_size, self.block_0[0], fack=False)
        tl = sch.split(t_pad, 0, 1)
        k_s_v, _ = sch.store_pattern(tl[0], self.tensor_out_list[0].addr, split_info=s_info)
        t_idx = tl[1].clone(dtype=SHType.int32)
        k_s_i, _ = sch.store_pattern(t_idx, self.tensor_out_list[1].addr, split_info=s_info)
        return k_pad, k_s_v, k_s_i
    
    def setup_barriers(self, k_load, k_top16, k_gather, k_global_top16, k_broadcast, k_pad, k_s_v, k_s_i):
        # load + local topk
        k_load.set_wbarrier(self.wbarrier)
        k_load.set_sbarrier([1])
        k_top16.set_wbarrier([1])
        k_top16.set_sbarrier([2])
        
        # noc gather(not tile 0)
        k_gather.set_wbarrier([2])
        k_gather.set_inter_sbarrier([4])
        
        # global topk(tile 0 only)
        k_global_top16.set_wbarrier([5])
        k_global_top16.set_sbarrier([6])
        
        # broadcast(tile 0 only)
        k_broadcast.set_wbarrier([7])
        k_broadcast.set_sbarrier([8])
        k_broadcast.set_inter_sbarrier([9])
        
        # store(all tiles)
        k_pad.set_wbarrier([10])
        k_pad.set_sbarrier([11])
        k_s_v.set_wbarrier([11])
        k_s_v.set_sbarrier([12])
        k_s_i.set_wbarrier([12])
        k_s_i.set_sbarrier(self.sbarrier)
    
    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        
        sch = VecSchedule()
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        k = self.attrs.get(VectorAttrs.K, 8)
        lid = Var('lid', SHType.int32)
        input_len = self.tensor_in_list[0].shape[-1] * 4
        
        # 1.calculate memory layout parameters
        topk_align_k = ((k + 15) // 16) * 16
        data_per_tile = 2 * topk_align_k * 4
        data_per_tile_aligned = ((data_per_tile + 127) // 128) * 128
        floats_per_tile = data_per_tile_aligned // 4  # actual float nums each tile
        
        k_load, t_in = self.create_load_kernel(sch)
        k_top16, t_top16 = self.create_local_top16_kernel(sch, t_in)
        k_gather = self.create_gather_kernel(sch, t_top16, lid, topk_align_k, data_per_tile_aligned)
        k_global_top16, t_global_result = self.create_global_top16_kernel(sch, tile_num, topk_align_k)
        k_broadcast, t_broadcast = self.create_broadcast_kernel(sch, t_global_result, topk_align_k)
        k_pad, k_s_v, k_s_i = self.create_store_kernels(sch, t_broadcast, k, topk_align_k)
        
        self.setup_barriers(k_load, k_top16, k_gather, k_global_top16, k_broadcast, k_pad, k_s_v, k_s_i)
        
        # initialize noc
        self.job._restore_map(tile_num)
        
        # execute stage 1: all tiles execute local topk
        self.job._fn(k_load)
        self.job._fn(k_top16)
        
        # 2.collect
        # tile 0: local copy
        with self.job._if(lid == 0):
            k_local_copy = self.create_local_copy_kernel(sch, t_top16, topk_align_k)
            k_local_copy.set_wbarrier([2])
            k_local_copy.set_sbarrier([3])
            self.job._fn(k_local_copy)
            self.job.set_inter_barrier_semaphore(4, tile_num - 1)
        
        # non tile 0: noc
        with self.job._if(lid != 0):
            self.job._fn(k_gather)
            self.job.set_inter_barrier_semaphore(9, 1)
            
        # 3.global topk
        with self.job._if(lid == 0):
            # wait for collect done
            self.job.scalar_wait(False, [3])
            self.job.scalar_wait(True, [4])
            
            # globla topk
            self.job.scalar_set([5])
            self.job._fn(k_global_top16)
            
            # wait for global topk done
            self.job.scalar_wait(False, [6])
            
            # l2 absolute address base
            l2_abs_addr = L2.L2_ABS_ADDR
            positions_base = l2_abs_addr + self.block_3[0] + topk_align_k * 4
            indices_base = l2_abs_addr + self.block_2[0]
            
            # use reg32 to access l2 memory
            code = "{\n"
            code += "uint32_t pos, tile_id_val, value_rank, local_idx_addr, local_index, global_index;\n"
            for i in range(k):
                pos_addr = positions_base + i * 4
                code += f"// position {i}: compute global_index\n"
                code += f"pos = reg32({pos_addr});\n"
                code += f"tile_id_val = pos / {floats_per_tile};\n"
                code += f"value_rank = pos % {floats_per_tile};\n"
                # local_index stored in: indices_base + tile_id * data_per_tile_aligned + topk_align_k * 4 + value_rank * 4
                code += f"local_idx_addr = {indices_base} + tile_id_val * {data_per_tile_aligned} + {topk_align_k * 4} + value_rank * 4;\n"
                code += f"local_index = reg32(local_idx_addr);\n"
                code += f"global_index = local_index + tile_id_val * {input_len};\n"
                code += f"reg32({pos_addr}) = global_index;\n"
            code += "}\n"
            self.job._fn(code)
            
            # broadcast result
            self.job.scalar_set([7])
            self.job._fn(k_broadcast)
        
        # 4.non tile 0 wait for broadcast
        with self.job._if(lid != 0):
            self.job.scalar_wait(True, [9])
            self.job.scalar_set([10])
        
        # tile0 set barrier 10
        with self.job._if(lid == 0):
            self.job.scalar_wait(False, [8])
            self.job.scalar_set([10])
        
        # 5.store res
        self.job._fn(k_pad)
        self.job._fn(k_s_v)
        self.job._fn(k_s_i)
        
        return self.job
