from copy import deepcopy
from json.encoder import py_encode_basestring_ascii
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.operator_compiler.task.vector.helper.schedule import NocKind
from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs, SHTensor
from AGOPS.operator_compiler.kernel import KTop16, KlRDMA, KlTDMA


class GlobalTopKMTask(VecTask):
    """
    Global Top-K M Task(global version of topk new)
    
    Data flow (aligned wrapper):
    1. Each tile executes local topk, outputs [values(k), local_indices(k)]
    2. Convert local_indices to global_indices: global_idx = local_idx + tile_id * vocab_size
    3. Gather [values, local_indices] from all tiles to tile 0
    4. Tile 0 executes global topk on gathered values, outputs [final_values(k), positions(k)]
    5. Tile 0 uses positions to index gathered local_indices, then adds tile offset
    6. Broadcast [final_values, final_global_indices] to all tiles
    7. All tiles store results
    """
   
    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE * 3] # input
        self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 5]  # topk (local/global)
        self.block_2 = [L2.L2_GROUP_SIZE * 5, L2.L2_GROUP_SIZE * 6]  # noc gather
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # val
        self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # idx

    def shape_norm(self):
        shape = self.tensor_in_list[0].shape
        assert len(shape) == 4 and shape[-1] == 16, (
            "only support (tile, c1, m, 16) shape"
        )
        c1 = shape[1]
        assert isinstance(c1, int) and c1 > 0, "c1 must be positive"
    
    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()
        
        tensor_list = self.tile_parallel()
        t_in = tensor_list[0]
    
        c1 = t_in.shape[1]
        M = t_in.shape[2]
        k = self.attrs.get(VectorAttrs.K, 8)
        tile_num = self.tensor_in_list[0].tile_map.tile_num
        assert isinstance(tile_num, int), "tile_num must be static"
        vocab_size = c1 * 16
        
        # output tensor & tiling M (need tile_m for load address)
        t_out_val = self.tensor_out_list[0]
        t_out_idx = self.tensor_out_list[1]
        out_val_bytes = t_out_val.ele_bytes
        out_idx_bytes = 4
        max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
        tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
        tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
        assert tile_m > 0, "tile_m is too small for current k and dtype"
        full_tile_cnt = M // tile_m
        rem_m = M % tile_m
        rem_base = (M / tile_m) * tile_m

        m_stride = t_in.shape[3] * t_in.ele_bytes
        stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
        stride_c1 = stride_bytes // 128
        
        topk_align_k = ((k + 15) // 16) * 16
        data_per_tile = 2 * topk_align_k * 4
        data_per_tile_aligned = ((data_per_tile + 127) // 128) * 128
        pack_floats_per_tile = topk_align_k
        pack_tile_bytes = topk_align_k * 4
        total_pack_bytes = tile_num * pack_tile_bytes
        
        lid = Var("lid", dtype=SHType.int32)
        i = Var("i", dtype=SHType.int32)
        mb = Var("mb", dtype=SHType.int32)

        # load address (per-tile base: mb * tile_m)
        base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)
        base_m_addr_odd = t_in.addr + m_stride * (mb * tile_m + (i - 1))
        
        # load source tensor configuration (load one row, c1*16 elements)   
        t_m_src_even = t_in.clone(
            shape=(1, c1, 1, 32),
            addr=base_m_addr_even,
            strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
        )
        t_m_src_odd = t_in.clone(
            shape=(1, c1, 1, 32),
            addr=base_m_addr_odd,
            strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
        )
        
        # target tensor (L2)
        t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
        
        k_load_even = KlRDMA("load_m_even")
        k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})
        
        k_load_odd = KlRDMA("load_m_odd")
        k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})
        
        # transform tensor for topk computation
        t_trans_even = t_m_dst.clone(
            shape=(1, c1, 1, 16),
            addr=self.block_0[0],
            strides=[[2, 1, c1, 1], [1, 0, 4, 0]],
        )
        t_trans_odd = t_trans_even.clone(addr=self.block_0[0] + m_stride)
        
        top_out_addr = self.block_1[0]
        k_top_even, t_top = sch.compute(
            KTop16,
            [t_trans_even],
            top_out_addr,
            attrs={VectorAttrs.K: k},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )
        k_top_odd, _ = sch.compute(
            KTop16,
            [t_trans_odd],
            top_out_addr,
            attrs={VectorAttrs.K: k},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )

        t_top_out = t_top.clone(
            name="topk_out",
            shape=(1, 2 * topk_align_k),
            addr=top_out_addr,
            strides=None,
        )

        noc_dst_addr = self.block_2[0] + lid * data_per_tile_aligned
        k_gather, _ = sch.noc_write(t_top_out, noc_dst_addr, NocKind.noc_gather)

        t_local_src = t_top_out.clone(
            name="local_copy_src",
            loc=BufferType.L2,
            addr=top_out_addr,
            strides=None,
        )
        t_local_dst = t_local_src.clone(
            name="local_copy_dst",
            loc=BufferType.L2,
            addr=self.block_2[0],
        )
        k_local_copy = KlTDMA("local_copy")
        k_local_copy.construct([t_local_src], [t_local_dst], {})

        total_floats = tile_num * topk_align_k
        total_floats_padded = ((total_floats + 3) // 4) * 4
        t_all = SHTensor(
            name="all_data",
            dtype=SHType.fp32,
            shape=(1, 4, total_floats_padded // 4),
            strides=None,
            addr=self.block_0[0],
            location=BufferType.L2,
        )
        k_global_topk, t_global_result = sch.compute(
            KTop16,
            [t_all],
            top_out_addr,
            attrs={VectorAttrs.K: k},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )
        t_broadcast_src = t_global_result.clone(
            name="broadcast_src",
            shape=(1, 2 * topk_align_k),
            addr=top_out_addr,
        )
        k_broadcast, _ = sch.noc_write(
            t_broadcast_src, top_out_addr, NocKind.noc_broadcast
        )
        
        t_pack_val = t_out_val.clone(
            loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
        )
        t_pack_idx = t_out_idx.clone(
            loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
        )
        # store the full tiles
        full_tile_base = mb * tile_m

        k_store_val, _ = sch.store_pattern(
            t_pack_val, t_out_val.addr + full_tile_base * (k * out_val_bytes), SplitInfo(LayoutKind.ELEMENT_WISE)
        )
        k_store_idx, _ = sch.store_pattern(
            t_pack_idx, t_out_idx.addr + full_tile_base * (k * out_idx_bytes), SplitInfo(LayoutKind.ELEMENT_WISE)
        )
        
        # store for remain
        t_pack_val_rem = t_out_val.clone(
            loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
        )
        t_pack_idx_rem = t_out_idx.clone(
            loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
        )
        k_store_val_rem, _ = sch.store_pattern(
            t_pack_val_rem, t_out_val.addr + rem_base * k * out_val_bytes, SplitInfo(LayoutKind.ELEMENT_WISE)
        )
        k_store_idx_rem, _ = sch.store_pattern(
            t_pack_idx_rem, t_out_idx.addr + rem_base * k * out_idx_bytes, SplitInfo(LayoutKind.ELEMENT_WISE)
        )
        
        k_load_even.set_wbarrier(self.wbarrier)
        k_load_even.set_sbarrier([2])
        k_load_odd.set_wbarrier(self.wbarrier)
        k_load_odd.set_sbarrier([2])
        
        k_top_even.set_wbarrier([2])
        k_top_even.set_sbarrier([3])
        k_top_odd.set_wbarrier([2])
        k_top_odd.set_sbarrier([3])

        k_gather.set_wbarrier([3])
        k_gather.set_sbarrier([4])
        k_local_copy.set_wbarrier([3])
        k_local_copy.set_sbarrier([4])

        k_global_topk.set_wbarrier([5])
        k_global_topk.set_sbarrier([6])

        k_broadcast.set_wbarrier([7])
        k_broadcast.set_sbarrier([8])
        
        k_store_val.set_wbarrier([9])
        k_store_val.set_sbarrier([10])
        k_store_idx.set_wbarrier([10])
        k_store_idx.set_sbarrier([11])

        k_store_val_rem.set_wbarrier([9])
        k_store_val_rem.set_sbarrier([10])
        k_store_idx_rem.set_wbarrier([10])
        k_store_idx_rem.set_sbarrier([11])
        

        l2_abs_addr = L2.L2_ABS_ADDR
        top_val_base = l2_abs_addr + top_out_addr
        top_idx_base = l2_abs_addr + top_out_addr + topk_align_k * 4
        gather_base = l2_abs_addr + self.block_2[0]
        pack_val_base = l2_abs_addr + self.block_0[0]
        pack_idx_base = pack_val_base + total_pack_bytes
        assert pack_idx_base + total_pack_bytes <= l2_abs_addr + self.block_0[1], (
            "pack buffers exceed L2 block_0 size"
        )
        out_val_base = l2_abs_addr + self.block_3[0]
        out_idx_base = l2_abs_addr + self.block_4[0]
    
        # Declare mb, i at function scope so modify (may be hoisted) can use them
        self.job._var_init("mb", SHType.int32, 0)
        self.job._var_init("i", SHType.int32, 0)

        gather_inter_id = 12
        broadcast_inter_id = 13

        # initialize noc routing
        self.job._restore_map(tile_num)

        index_conv_code = "{\n"
        index_conv_code += "uint32_t pos, global_index;\n"
        for j in range(k):
            pos_addr = top_idx_base + j * 4
            index_conv_code += f"pos = reg32({pos_addr});\n"
            index_conv_code += f"global_index = reg32({pack_idx_base} + pos * 4);\n"
            index_conv_code += f"reg32({pos_addr}) = global_index;\n"
        index_conv_code += "}\n"

        pack_values_code = "{\n"
        pack_values_code += "uint32_t v, local_index, global_index;\n"
        for t in range(tile_num):
            gather_tile_base = gather_base + t * data_per_tile_aligned
            pack_tile_base = pack_val_base + t * topk_align_k * 4
            pack_idx_tile_base = pack_idx_base + t * topk_align_k * 4
            for j in range(topk_align_k):
                if j < k:
                    pack_values_code += f"v = reg32({gather_tile_base} + {j * 4});\n"
                    pack_values_code += f"reg32({pack_tile_base} + {j * 4}) = v;\n"
                    pack_values_code += f"local_index = reg32({gather_tile_base} + {topk_align_k * 4} + {j * 4});\n"
                    pack_values_code += f"global_index = local_index + {t} * {vocab_size};\n"
                    pack_values_code += f"reg32({pack_idx_tile_base} + {j * 4}) = global_index;\n"
                else:
                    pack_values_code += f"reg32({pack_tile_base} + {j * 4}) = 0xff800000;\n"
                    pack_values_code += f"reg32({pack_idx_tile_base} + {j * 4}) = 0;\n"
        pack_values_code += "}\n"

        pack_copy_code = "{\n"
        pack_copy_code += "uint32_t v;\n"
        for j in range(k):
            pack_copy_code += f"v = reg32({top_val_base} + {j * 4});\n"
            pack_copy_code += f"reg32({out_val_base} + {i} * {k * 4} + {j * 4}) = v;\n"
            pack_copy_code += f"v = reg32({top_idx_base} + {j * 4});\n"
            pack_copy_code += f"reg32({out_idx_base} + {i} * {k * 4} + {j * 4}) = v;\n"
        pack_copy_code += "}\n"

        # process full tiles (deepcopy kernels so each add has its own config, avoid "already set")
        with self.job._initial_for(mb, mb < full_tile_cnt, 1):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < tile_m, 1):
                with self.job._if(lid == 0):
                    self.job.set_inter_barrier_semaphore(gather_inter_id, tile_num - 1)
                    self.job.set_inter_barrier_semaphore(broadcast_inter_id, 1)

                with self.job._if(i & 1 == 0):
                    self.job._fn(deepcopy(k_load_even))
                    self.job._fn(deepcopy(k_top_even))
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    self.job._fn(deepcopy(k_top_odd))
  
                with self.job._if(lid != 0):
                    self.job._fn(deepcopy(k_gather))
                    self.job.scalar_wait(False, [4])
                    self.job.scalar_set_inter_barrier([gather_inter_id])
                    self.job.scalar_wait(True, [broadcast_inter_id])
                with self.job._else():
                    self.job._fn(deepcopy(k_local_copy))
                    self.job.scalar_wait(False, [4])
                    self.job.scalar_wait(True, [gather_inter_id])
                    self.job._fn(pack_values_code)
                    self.job.scalar_set([5])
                    self.job._fn(deepcopy(k_global_topk))
                    self.job.scalar_wait(False, [6])
                    self.job._fn(index_conv_code)
                    self.job.scalar_set([7])
                    self.job._fn(deepcopy(k_broadcast))
                    self.job.scalar_wait(False, [8])
                    self.job.scalar_set_inter_barrier([broadcast_inter_id])

                # copy to pack area
                self.job._fn(pack_copy_code)
  
            # store tile result
            self.job.scalar_set([9])
            self.job._fn(deepcopy(k_store_val))
            self.job._fn(deepcopy(k_store_idx))
            self.job.scalar_wait(False, [11])

        # process remainder (deepcopy kernels for same reason)
        with self.job._if(rem_m != 0):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < rem_m, 1):
                with self.job._if(lid == 0):
                    self.job.set_inter_barrier_semaphore(gather_inter_id, tile_num - 1)
                    self.job.set_inter_barrier_semaphore(broadcast_inter_id, 1)

                with self.job._if(i & 1 == 0):
                    self.job._fn(deepcopy(k_load_even))
                    self.job._fn(deepcopy(k_top_even))
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    self.job._fn(deepcopy(k_top_odd))
  
                with self.job._if(lid != 0):
                    self.job._fn(deepcopy(k_gather))
                    self.job.scalar_wait(False, [4])
                    self.job.scalar_set_inter_barrier([gather_inter_id])
                    self.job.scalar_wait(True, [broadcast_inter_id])
                with self.job._else():
                    self.job._fn(deepcopy(k_local_copy))
                    self.job.scalar_wait(False, [4])
                    self.job.scalar_wait(True, [gather_inter_id])
                    self.job._fn(pack_values_code)
                    self.job.scalar_set([5])
                    self.job._fn(deepcopy(k_global_topk))
                    self.job.scalar_wait(False, [6])
                    self.job._fn(index_conv_code)
                    self.job.scalar_set([7])
                    self.job._fn(deepcopy(k_broadcast))
                    self.job.scalar_wait(False, [8])
                    self.job.scalar_set_inter_barrier([broadcast_inter_id])

                # copy to pack area
                self.job._fn(pack_copy_code)
 
            # store remainder result
            self.job.scalar_set([9])
            self.job._fn(deepcopy(k_store_val_rem))
            self.job._fn(deepcopy(k_store_idx_rem))
            self.job.scalar_wait(False, [11])
 
        # set final barrier
        self.job.scalar_set(self.sbarrier)
        return self.job
