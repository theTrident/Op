from copy import deepcopy
from json.encoder import py_encode_basestring_ascii
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
from AGOPS.operator_compiler.kernel import KTop16, KlRDMA


class GlobalTopKNewTask(VecTask):
   
    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE * 3] # input
        self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 5]  # topk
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
        
        k_store_val.set_wbarrier([4])
        k_store_val.set_sbarrier([5])
        k_store_idx.set_wbarrier([5])
        # k_store_idx.set_sbarrier(self.sbarrier) #
        k_store_idx.set_sbarrier([6])

        k_store_val_rem.set_wbarrier([4])
        k_store_val_rem.set_sbarrier([5])
        k_store_idx_rem.set_wbarrier([5])
        k_store_idx_rem.set_sbarrier([6])
        

        l2_abs_addr = L2.L2_ABS_ADDR
        top_val_base = l2_abs_addr + top_out_addr
        top_idx_base = l2_abs_addr + top_out_addr + topk_align_k * 4
        out_val_base = l2_abs_addr + self.block_3[0]
        out_idx_base = l2_abs_addr + self.block_4[0]
    
        # Declare mb, i at function scope so modify (may be hoisted) can use them
        self.job._var_init("mb", SHType.int32, 0)
        self.job._var_init("i", SHType.int32, 0)

        # process full tiles (deepcopy kernels so each add has its own config, avoid "already set")
        with self.job._initial_for(mb, mb < full_tile_cnt, 1):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < tile_m, 1):
                with self.job._if(i & 1 == 0):
                    self.job._fn(deepcopy(k_load_even))
                    self.job._fn(deepcopy(k_top_even))
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    self.job._fn(deepcopy(k_top_odd))
  
                self.job.scalar_wait(False, [3])
  
                # copy to pack area
                code = "{\n"
                code += "uint32_t v;\n"
                for j in range(k):
                    # copy value
                    code += f"v = reg32({top_val_base} + {j * 4});\n"
                    code += f"reg32({out_val_base} + {i} * {k * 4} + {j * 4}) = v;\n"
                    # copy index
                    code += f"v = reg32({top_idx_base} + {j * 4});\n"
                    code += f"reg32({out_idx_base} + {i} * {k * 4} + {j * 4}) = v;\n"
                code += "}\n"
                self.job._fn(code)
  
            # store tile result
            self.job.scalar_set([4])
            self.job._fn(deepcopy(k_store_val))
            self.job._fn(deepcopy(k_store_idx))
            self.job.scalar_wait(False, [6])

        # process remainder (deepcopy kernels for same reason)
        with self.job._if(rem_m != 0):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < rem_m, 1):
                with self.job._if(i & 1 == 0):
                    self.job._fn(deepcopy(k_load_even))
                    self.job._fn(deepcopy(k_top_even))
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    self.job._fn(deepcopy(k_top_odd))
  
                self.job.scalar_wait(False, [3])
  
                # copy to pack area
                code = "{\n"
                code += "uint32_t v;\n"
                for j in range(k):
                    # copy value
                    code += f"v = reg32({top_val_base} + {j * 4});\n"
                    code += f"reg32({out_val_base} + {i} * {k * 4} + {j * 4}) = v;\n"
                    # copy index
                    code += f"v = reg32({top_idx_base} + {j * 4});\n"
                    code += f"reg32({out_idx_base} + {i} * {k * 4} + {j * 4}) = v;\n"
                code += "}\n"
                self.job._fn(code)
 
            # store remainder result
            self.job.scalar_set([4])
            self.job._fn(deepcopy(k_store_val_rem))
            self.job._fn(deepcopy(k_store_idx_rem))
            self.job.scalar_wait(False, [6])
 
         # set final barrier
        self.job.scalar_set(self.sbarrier)
        return self.job


        ####
        # # load address
        # base_m_addr_even = t_in.addr + m_stride * i
        # base_m_addr_odd = t_in.addr + m_stride * (i - 1)
        
        # # load source tensor configuration (load one row, c1*16 elements)   
        # t_m_src_even = t_in.clone(
        #     shape=(1, c1, 1, 32),
        #     addr=base_m_addr_even,
        #     strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
        # )
        # t_m_src_odd = t_in.clone(
        #     shape=(1, c1, 1, 32),
        #     addr=base_m_addr_odd,
        #     strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
        # )
        
        # # target tensor (L2)
        # t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
        
        # k_load_even = KlRDMA("load_m_even")
        # k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})
        
        # k_load_odd = KlRDMA("load_m_odd")
        # k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})
        
        # # transform tensor for topk computation
        # t_trans_even = t_m_dst.clone(
        #     shape=(1, c1, 1, 16),
        #     addr=self.block_0[0],
        #     strides=[[2, 1, c1, 1], [1, 0, 4, 0]],
        # )
        # t_trans_odd = t_trans_even.clone(addr=self.block_0[0] + m_stride)
        
        # top_out_addr = self.block_1[0]
        # k_top_even, t_top = sch.compute(
        #     KTop16,
        #     [t_trans_even],
        #     top_out_addr,
        #     attrs={VectorAttrs.K: k},
        #     dst_dtype=SHType.fp32,
        #     no_trans=False,
        # )
        # k_top_odd, _ = sch.compute(
        #     KTop16,
        #     [t_trans_odd],
        #     top_out_addr,
        #     attrs={VectorAttrs.K: k},
        #     dst_dtype=SHType.fp32,
        #     no_trans=False,
        # )
        
        # # output tensor (use original output tensor address)
        # t_out_val = self.tensor_out_list[0]
        # t_out_idx = self.tensor_out_list[1]
        
        # t_pack_val = t_out_val.clone(
        #     loc=BufferType.L2, addr=self.block_3[0], shape=(M, k)
        # )
        # t_pack_idx = t_out_idx.clone(
        #     loc=BufferType.L2, addr=self.block_4[0], shape=(M, k)
        # )

        # k_store_val, _ = sch.store_pattern(
        #     t_pack_val, t_out_val.addr, SplitInfo(LayoutKind.ELEMENT_WISE)
        # )
        # k_store_idx, _ = sch.store_pattern(
        #     t_pack_idx, t_out_idx.addr, SplitInfo(LayoutKind.ELEMENT_WISE)
        # )
        
        # k_load_even.set_wbarrier(self.wbarrier)
        # k_load_even.set_sbarrier([2])
        # k_load_odd.set_wbarrier(self.wbarrier)
        # k_load_odd.set_sbarrier([2])
        
        # k_top_even.set_wbarrier([2])
        # k_top_even.set_sbarrier([3])
        # k_top_odd.set_wbarrier([2])
        # k_top_odd.set_sbarrier([3])
        
        # k_store_val.set_wbarrier([4])
        # k_store_val.set_sbarrier([5])
        # k_store_idx.set_wbarrier([5])
        # k_store_idx.set_sbarrier(self.sbarrier)
        
        # l2_abs_addr = L2.L2_ABS_ADDR
        # top_val_base = l2_abs_addr + top_out_addr
        # top_idx_base = l2_abs_addr + top_out_addr + topk_align_k * 4
        # out_val_base = l2_abs_addr + self.block_3[0]
        # out_idx_base = l2_abs_addr + self.block_4[0]
        
        # # process M
        # with self.job._for(i, 0, i < M, 1):
        #     with self.job._if(i & 1 == 0):
        #         self.job._fn(k_load_even)
        #         self.job._fn(k_top_even)
        #     with self.job._else():
        #         self.job._fn(k_load_odd)
        #         self.job._fn(k_top_odd)
            
        #     self.job.scalar_wait(False, [3])
            
        #     # copy to pack area
        #     code = "{\n"
        #     code += "uint32_t v;\n"
        #     for j in range(k):
        #         # copy value
        #         code += f"v = reg32({top_val_base} + {j * 4});\n"
        #         code += f"reg32({out_val_base} + {i} * {k * 4} + {j * 4}) = v;\n"
        #         # copy index
        #         code += f"v = reg32({top_idx_base} + {j * 4});\n"
        #         code += f"reg32({out_idx_base} + {i} * {k * 4} + {j * 4}) = v;\n"
        #     code += "}\n"
        #     self.job._fn(code)
        
        # # store result
        # self.job.scalar_set([4])
        # self.job._fn(k_store_val)
        # self.job._fn(k_store_idx)
        
        # return self.job