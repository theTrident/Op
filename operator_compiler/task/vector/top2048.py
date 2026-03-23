# from copy import deepcopy
# from json.encoder import py_encode_basestring, py_encode_basestring_ascii
# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KTop16, KlRDMA


# class Top2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3] # input
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 5]  # topk
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # val
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # idx

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = (M / tile_m) * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         topk_round_k = 16
#         topk_align_k = 16
#         rounds = k // topk_round_k

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)
#         base_m_addr_odd = t_in.addr + m_stride * (mb * tile_m + (i - 1))

#         # load source tensor configuration (load one row, c1*16 elements)
#         t_m_src_even = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_even,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )
#         t_m_src_odd = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_odd,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )

#         # target tensor (L2)
#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_odd = KlRDMA("load_m_odd")
#         k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})

#         # transform tensor for topk computation
#         t_trans_even = t_m_dst.clone(
#             shape=(1, c1, 1, 16),
#             addr=self.block_0[0],
#             strides=[[2, 1, c1, 1], [1, 0, 4, 0]],
#         )
#         t_trans_odd = t_trans_even.clone(addr=self.block_0[0] + m_stride)

#         top_out_addr = self.block_1[0]
#         k_top_even, _ = sch.compute(
#             KTop16,
#             [t_trans_even],
#             top_out_addr,
#             attrs={VectorAttrs.K: topk_round_k},
#             dst_dtype=SHType.fp32,
#             no_trans=False,
#         )
#         k_top_odd, _ = sch.compute(
#             KTop16,
#             [t_trans_odd],
#             top_out_addr,
#             attrs={VectorAttrs.K: topk_round_k},
#             dst_dtype=SHType.fp32,
#             no_trans=False,
#         )

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         # store the full tiles
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val, t_out_val.addr + full_tile_base * (k * out_val_bytes), SplitInfo(LayoutKind.ELEMENT_WISE)
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx, t_out_idx.addr + full_tile_base * (k * out_idx_bytes), SplitInfo(LayoutKind.ELEMENT_WISE)
#         )

#         # store for remain
#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem, t_out_val.addr + rem_base * k * out_val_bytes, SplitInfo(LayoutKind.ELEMENT_WISE)
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem, t_out_idx.addr + rem_base * k * out_idx_bytes, SplitInfo(LayoutKind.ELEMENT_WISE)
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_odd.set_wbarrier(self.wbarrier)
#         k_load_odd.set_sbarrier([2])

#         k_top_even.set_wbarrier([2])
#         k_top_even.set_sbarrier([3])
#         k_top_odd.set_wbarrier([2])
#         k_top_odd.set_sbarrier([3])

#         k_top_even_nowait = deepcopy(k_top_even)
#         k_top_even_nowait.set_wbarrier([])
#         k_top_odd_nowait = deepcopy(k_top_odd)
#         k_top_odd_nowait.set_wbarrier([])

#         k_store_val.set_wbarrier([4])
#         k_store_val.set_sbarrier([5])
#         k_store_idx.set_wbarrier([5])
#         k_store_idx.set_sbarrier([6])

#         k_store_val_rem.set_wbarrier([4])
#         k_store_val_rem.set_sbarrier([5])
#         k_store_idx_rem.set_wbarrier([5])
#         k_store_idx_rem.set_sbarrier([6])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         top_val_base = l2_abs_addr + top_out_addr
#         top_idx_base = l2_abs_addr + top_out_addr + topk_align_k * 4
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         c1_stride_bytes = 32 * t_in.ele_bytes

#         if t_in.dtype == SHType.bf16:
#             neg_inf = 0xff80
#             mask_reg = "reg16"
#         elif t_in.dtype == SHType.fp16:
#             neg_inf = 0xfc00
#             mask_reg = "reg16"
#         elif t_in.dtype == SHType.fp32:
#             neg_inf = 0xff800000
#             mask_reg = "reg32"
#         else:
#             assert False, f"Unsupported input dtype for top2048: {t_in.dtype}"

#         def emit_rounds(k_top_first, k_top_next, row_base):
#             for r in range(rounds):
#                 if r == 0:
#                     self.job._fn(deepcopy(k_top_first))
#                 else:
#                     self.job._fn(deepcopy(k_top_next))
#                 self.job.scalar_wait(False, [3])
#                 base_off = r * topk_round_k * out_val_bytes
#                 code = "{\n"
#                 code += "uint32_t v, idx, c1_id, inner;\n"
#                 code += f"uint32_t base_off = {base_off};\n"
#                 code += "int j;\n"
#                 code += "for (j = 0; j < 16; ++j) {\n"
#                 code += f"v = reg32({top_val_base} + j * 4);\n"
#                 code += f"reg32({out_val_base} + {i} * {k * out_val_bytes} + base_off + j * {out_val_bytes}) = v;\n"
#                 code += f"idx = reg32({top_idx_base} + j * 4);\n"
#                 code += f"reg32({out_idx_base} + {i} * {k * out_idx_bytes} + base_off + j * {out_idx_bytes}) = idx;\n"
#                 code += "c1_id = idx >> 4;\n"
#                 code += "inner = idx & 0xF;\n"
#                 code += f"{mask_reg}({row_base} + c1_id * {c1_stride_bytes} + inner * {t_in.ele_bytes}) = {neg_inf};\n"
#                 code += "}\n"
#                 code += "}\n"
#                 self.job._fn(code)

#         # Declare mb, i at function scope so modify (may be hoisted) can use them
#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)

#         # process full tiles
#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     emit_rounds(k_top_even, k_top_even_nowait, row_base_even)
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     emit_rounds(k_top_odd, k_top_odd_nowait, row_base_odd)

#             # store tile result
#             self.job.scalar_set([4])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [6])

#         # process remainder
#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     emit_rounds(k_top_even, k_top_even_nowait, row_base_even)
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     emit_rounds(k_top_odd, k_top_odd_nowait, row_base_odd)

#             # store remainder result
#             self.job.scalar_set([4])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [6])

#         # set final barrier
#         self.job.scalar_set(self.sbarrier)
#         return self.job


from copy import deepcopy
from json.encoder import py_encode_basestring, py_encode_basestring_ascii
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
from AGOPS.operator_compiler.kernel import KTop16, KlRDMA


class Top2048Task(VecTask):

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
        k = self.attrs.get(VectorAttrs.K, 2048)
        assert isinstance(k, int) and k > 0, "K must be positive"
        assert k % 16 == 0, "K must be multiple of 16 for top2048"
        vocab_size = c1 * 16
        assert k <= vocab_size, "K must be <= vocab size"

        # output tensor & tiling M (need tile_m for load address)
        t_out_val = self.tensor_out_list[0]
        t_out_idx = self.tensor_out_list[1]
        out_val_bytes = t_out_val.ele_bytes
        out_idx_bytes = 4
        assert out_val_bytes == 4, "top2048 output values must be fp32"
        max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
        tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
        tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
        assert tile_m > 0, "tile_m is too small for current k and dtype"
        full_tile_cnt = M // tile_m
        rem_m = M % tile_m
        rem_base = full_tile_cnt * tile_m

        m_stride = t_in.shape[3] * t_in.ele_bytes
        stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
        stride_c1 = stride_bytes // 128

        topk_round_k = 16
        topk_align_k = 16
        rounds = k // topk_round_k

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
        # single-row load (for odd remainder tail)
        single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
        t_m_src_single = t_in.clone(
            shape=(1, c1, 1, 16),
            addr=base_m_addr_even,
            strides=single_src_strides,
        )
        t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

        k_load_even = KlRDMA("load_m_even")
        k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

        k_load_odd = KlRDMA("load_m_odd")
        k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})

        k_load_single = KlRDMA("load_m_single")
        k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

        # transform tensor for topk computation
        t_trans_even = t_m_dst.clone(
            shape=(1, c1, 1, 16),
            addr=self.block_0[0],
            strides=[[2, 1, c1, 1], [1, 0, 4, 0]],
        )
        t_trans_odd = t_trans_even.clone(addr=self.block_0[0] + m_stride)
        t_trans_single = t_m_dst_single.clone(
            shape=(1, c1, 1, 16),
            addr=self.block_0[0],
            strides=None,
        )

        top_out_addr = self.block_1[0]
        k_top_even, _ = sch.compute(
            KTop16,
            [t_trans_even],
            top_out_addr,
            attrs={VectorAttrs.K: topk_round_k},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )
        k_top_odd, _ = sch.compute(
            KTop16,
            [t_trans_odd],
            top_out_addr,
            attrs={VectorAttrs.K: topk_round_k},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )
        k_top_single, _ = sch.compute(
            KTop16,
            [t_trans_single],
            top_out_addr,
            attrs={VectorAttrs.K: topk_round_k},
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
        k_load_single.set_wbarrier(self.wbarrier)
        k_load_single.set_sbarrier([2])

        k_top_even.set_wbarrier([2])
        k_top_even.set_sbarrier([3])
        k_top_odd.set_wbarrier([2])
        k_top_odd.set_sbarrier([3])
        k_top_single.set_wbarrier([2])
        k_top_single.set_sbarrier([3])

        k_top_even_nowait = deepcopy(k_top_even)
        k_top_even_nowait.set_wbarrier([])
        k_top_odd_nowait = deepcopy(k_top_odd)
        k_top_odd_nowait.set_wbarrier([])
        k_top_single_nowait = deepcopy(k_top_single)
        k_top_single_nowait.set_wbarrier([])

        k_store_val.set_wbarrier([4])
        k_store_val.set_sbarrier([5])
        k_store_idx.set_wbarrier([5])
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
        row_base_even = l2_abs_addr + self.block_0[0]
        row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
        c1_stride_bytes = 32 * t_in.ele_bytes
        c1_stride_bytes_single = 16 * t_in.ele_bytes

        if t_in.dtype == SHType.bf16:
            neg_inf = 0xff80
            mask_reg = "reg16"
        elif t_in.dtype == SHType.fp16:
            neg_inf = 0xfc00
            mask_reg = "reg16"
        elif t_in.dtype == SHType.fp32:
            neg_inf = 0xff800000
            mask_reg = "reg32"
        else:
            assert False, f"Unsupported input dtype for top2048: {t_in.dtype}"

        def emit_rounds(k_top_first, k_top_next, row_base):
            for r in range(rounds):
                if r == 0:
                    self.job._fn(deepcopy(k_top_first))
                else:
                    self.job._fn(deepcopy(k_top_next))
                self.job.scalar_wait(False, [3])
                base_off = r * topk_round_k * out_val_bytes
                code = "{\n"
                code += "uint32_t v, idx, c1_id, inner;\n"
                code += f"uint32_t base_off = {base_off};\n"
                code += "int j;\n"
                code += "for (j = 0; j < 16; ++j) {\n"
                code += f"v = reg32({top_val_base} + j * 4);\n"
                code += f"reg32({out_val_base} + {i} * {k * out_val_bytes} + base_off + j * {out_val_bytes}) = v;\n"
                code += f"idx = reg32({top_idx_base} + j * 4);\n"
                code += f"reg32({out_idx_base} + {i} * {k * out_idx_bytes} + base_off + j * {out_idx_bytes}) = idx;\n"
                code += "c1_id = idx >> 4;\n"
                code += "inner = idx & 0xF;\n"
                code += f"{mask_reg}({row_base} + c1_id * {c1_stride_bytes} + inner * {t_in.ele_bytes}) = {neg_inf};\n"
                code += "}\n"
                code += "}\n"
                self.job._fn(code)

        def emit_rounds_single(k_top_first, k_top_next, row_base):
            for r in range(rounds):
                if r == 0:
                    self.job._fn(deepcopy(k_top_first))
                else:
                    self.job._fn(deepcopy(k_top_next))
                self.job.scalar_wait(False, [3])
                base_off = r * topk_round_k * out_val_bytes
                code = "{\n"
                code += "uint32_t v, idx, c1_id, inner;\n"
                code += f"uint32_t base_off = {base_off};\n"
                code += "int j;\n"
                code += "for (j = 0; j < 16; ++j) {\n"
                code += f"v = reg32({top_val_base} + j * 4);\n"
                code += f"reg32({out_val_base} + {i} * {k * out_val_bytes} + base_off + j * {out_val_bytes}) = v;\n"
                code += f"idx = reg32({top_idx_base} + j * 4);\n"
                code += f"reg32({out_idx_base} + {i} * {k * out_idx_bytes} + base_off + j * {out_idx_bytes}) = idx;\n"
                code += "c1_id = idx >> 4;\n"
                code += "inner = idx & 0xF;\n"
                code += f"{mask_reg}({row_base} + c1_id * {c1_stride_bytes_single} + inner * {t_in.ele_bytes}) = {neg_inf};\n"
                code += "}\n"
                code += "}\n"
                self.job._fn(code)

        # Declare mb, i at function scope so modify (may be hoisted) can use them
        self.job._var_init("mb", SHType.int32, 0)
        self.job._var_init("i", SHType.int32, 0)

        # process full tiles
        with self.job._initial_for(mb, mb < full_tile_cnt, 1):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < tile_m, 1):
                with self.job._if(i & 1 == 0):
                    self.job._fn(deepcopy(k_load_even))
                    emit_rounds(k_top_even, k_top_even_nowait, row_base_even)
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    emit_rounds(k_top_odd, k_top_odd_nowait, row_base_odd)

            # store tile result
            self.job.scalar_set([4])
            self.job._fn(deepcopy(k_store_val))
            self.job._fn(deepcopy(k_store_idx))
            self.job.scalar_wait(False, [6])

        # process remainder
        with self.job._if(rem_m != 0):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < rem_m, 1):
                with self.job._if(i & 1 == 0):
                    with self.job._if((rem_m & 1) and (i == rem_m - 1)):
                        self.job._fn(deepcopy(k_load_single))
                        emit_rounds_single(k_top_single, k_top_single_nowait, row_base_even)
                    with self.job._else():
                        self.job._fn(deepcopy(k_load_even))
                        emit_rounds(k_top_even, k_top_even_nowait, row_base_even)
                with self.job._else():
                    self.job._fn(deepcopy(k_load_odd))
                    emit_rounds(k_top_odd, k_top_odd_nowait, row_base_odd)

            # store remainder result
            self.job.scalar_set([4])
            self.job._fn(deepcopy(k_store_val_rem))
            self.job._fn(deepcopy(k_store_idx_rem))
            self.job.scalar_wait(False, [6])

        # set final barrier
        self.job.scalar_set(self.sbarrier)
        return self.job
