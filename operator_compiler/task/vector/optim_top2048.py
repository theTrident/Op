# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # top16 out
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) defer remaining selection to KTop16 kernel
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "float v;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b < 0) b = 0;\n"
#         code += "  if (b >= BIN_NUM) b = BIN_NUM - 1;\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"

#         code += "int p;\n"
#         code += "int worst_pos;\n"
#         code += "float cur_v, worst_v;\n"
#         code += "uint32_t cur_idx, worst_idx;\n"
#         code += "int high_cnt;\n"
#         code += "int th_cnt;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  v = *(float*)(uint32_t*)&v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b < 0) b = 0;\n"
#         code += "  if (b >= BIN_NUM) b = BIN_NUM - 1;\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    if (cand_cnt < K) {\n"
#         code += f"      reg32({cand_val_base} + cand_cnt * 4) = v_bits;\n"
#         code += f"      reg32({cand_idx_base} + cand_cnt * 4) = (uint32_t)j;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "high_cnt = cand_cnt;\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "if (th_cnt > 0) {\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  v = *(float*)(uint32_t*)&v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b < 0) b = 0;\n"
#         code += "  if (b >= BIN_NUM) b = BIN_NUM - 1;\n"
#         code += "  if (b == threshold_bin) {\n"
#         code += "    if (cand_cnt < K) {\n"
#         code += f"      reg32({cand_val_base} + cand_cnt * 4) = v_bits;\n"
#         code += f"      reg32({cand_idx_base} + cand_cnt * 4) = (uint32_t)j;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "    } else {\n"
#         code += "      worst_pos = high_cnt;\n"
#         code += f"      v_bits = reg32({cand_val_base} + high_cnt * 4);\n"
#         code += "      worst_v = *(float*)(uint32_t*)&v_bits;\n"
#         code += f"      worst_idx = reg32({cand_idx_base} + high_cnt * 4);\n"
#         code += "      for (p = high_cnt + 1; p < cand_cnt; ++p) {\n"
#         code += f"        v_bits = reg32({cand_val_base} + p * 4);\n"
#         code += "        cur_v = *(float*)(uint32_t*)&v_bits;\n"
#         code += f"        cur_idx = reg32({cand_idx_base} + p * 4);\n"
#         code += "        if ((cur_v < worst_v) || ((cur_v == worst_v) && (cur_idx > worst_idx))) {\n"
#         code += "          worst_pos = p;\n"
#         code += "          worst_v = cur_v;\n"
#         code += "          worst_idx = cur_idx;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += "      cur_v = v;\n"
#         code += "      cur_idx = (uint32_t)j;\n"
#         code += "      if ((cur_v > worst_v) || ((cur_v == worst_v) && (cur_idx < worst_idx))) {\n"
#         code += f"        reg32({cand_val_base} + worst_pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + worst_pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < K; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096)) # test bin_num 256->2048
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)
#         base_m_addr_odd = t_in.addr + m_stride * (mb * tile_m + (i - 1))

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

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         c1_k = k // 16
#         t_cand = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_2[0], shape=(1, c1_k, 1, 16), strides=None
#         )
#         k_top_cand, _ = sch.compute(
#             KTop16,
#             [t_cand],
#             self.block_1[0],
#             attrs={VectorAttrs.K: 16},
#             dst_dtype=SHType.fp32,
#             no_trans=True,
#         )

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_odd = KlRDMA("load_m_odd")
#         k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_odd.set_wbarrier(self.wbarrier)
#         k_load_odd.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         k_top_cand.set_wbarrier([])
#         k_top_cand.set_sbarrier([3])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         top_val_base = l2_abs_addr + self.block_1[0]
#         top_idx_base = top_val_base + 16 * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_rounds_cand():
#             rounds = k // 16
#             for _ in range(rounds):
#                 self.job._fn(deepcopy(k_top_cand))
#                 self.job.scalar_wait(False, [3])
#                 code = "{\n"
#                 code += "uint32_t v_bits, idx, real_idx;\n"
#                 code += "int j;\n"
#                 code += "for (j = 0; j < 16; ++j) {\n"
#                 code += f"  if (out_cnt >= {k}) break;\n"
#                 code += f"  v_bits = reg32({top_val_base} + j * 4);\n"
#                 code += f"  idx = reg32({top_idx_base} + j * 4);\n"
#                 code += f"  reg32({out_val_base} + {k} * 4 * i + out_cnt * 4) = v_bits;\n"
#                 code += f"  real_idx = reg32({cand_idx_base} + idx * 4);\n"
#                 code += f"  reg32({out_idx_base} + {k} * 4 * i + out_cnt * 4) = real_idx;\n"
#                 code += f"  reg32({cand_val_base} + idx * 4) = {neg_inf};\n"
#                 code += "  out_cnt += 1;\n"
#                 code += "}\n"
#                 code += "}\n"
#                 self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_rounds_cand()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job


# v1 version
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # top16 out
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) defer remaining selection to KTop16 kernel
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "float v;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b < 0) b = 0;\n"
#         code += "  if (b >= BIN_NUM) b = BIN_NUM - 1;\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = 0;\n"
#         code += "for (b = threshold_bin + 1; b < BIN_NUM; ++b) { high_cnt += bin_cnt[b]; }\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int p;\n"
#         code += "int worst_pos;\n"
#         code += "float cur_v, worst_v;\n"
#         code += "uint32_t cur_idx, worst_idx;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  v = *(float*)(uint32_t*)&v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b < 0) b = 0;\n"
#         code += "  if (b >= BIN_NUM) b = BIN_NUM - 1;\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += f"    reg32({out_val_base} + {k} * 4 * i + out_cnt * 4) = v_bits;\n"
#         code += f"    reg32({out_idx_base} + {k} * 4 * i + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += f"      reg32({cand_val_base} + cand_cnt * 4) = v_bits;\n"
#         code += f"      reg32({cand_idx_base} + cand_cnt * 4) = (uint32_t)j;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "    } else {\n"
#         code += "      worst_pos = 0;\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += "      worst_v = *(float*)(uint32_t*)&v_bits;\n"
#         code += f"      worst_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      for (p = 1; p < cand_cnt; ++p) {\n"
#         code += f"        v_bits = reg32({cand_val_base} + p * 4);\n"
#         code += "        cur_v = *(float*)(uint32_t*)&v_bits;\n"
#         code += f"        cur_idx = reg32({cand_idx_base} + p * 4);\n"
#         code += "        if ((cur_v < worst_v) || ((cur_v == worst_v) && (cur_idx > worst_idx))) {\n"
#         code += "          worst_pos = p;\n"
#         code += "          worst_v = cur_v;\n"
#         code += "          worst_idx = cur_idx;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += "      cur_v = v;\n"
#         code += "      cur_idx = (uint32_t)j;\n"
#         code += "      if ((cur_v > worst_v) || ((cur_v == worst_v) && (cur_idx < worst_idx))) {\n"
#         code += f"        reg32({cand_val_base} + worst_pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + worst_pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < th_cnt; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096))
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)
#         base_m_addr_odd = t_in.addr + m_stride * (mb * tile_m + (i - 1))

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

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         c1_k = k // 16
#         t_cand = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_2[0], shape=(1, c1_k, 1, 16), strides=None
#         )
#         k_top_cand, _ = sch.compute(
#             KTop16,
#             [t_cand],
#             self.block_1[0],
#             attrs={VectorAttrs.K: 16},
#             dst_dtype=SHType.fp32,
#             no_trans=True,
#         )

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_odd = KlRDMA("load_m_odd")
#         k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_odd.set_wbarrier(self.wbarrier)
#         k_load_odd.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         k_top_cand.set_wbarrier([])
#         k_top_cand.set_sbarrier([3])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         top_val_base = l2_abs_addr + self.block_1[0]
#         top_idx_base = top_val_base + 16 * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_rounds_cand():
#             rounds = (th_cnt + 15) // 16
#             for r in range(k // 16):
#                 with self.job._if(r < rounds):
#                     self.job._fn(deepcopy(k_top_cand))
#                     self.job.scalar_wait(False, [3])
#                     code = "{\n"
#                     code += "uint32_t v_bits, idx, real_idx;\n"
#                     code += "int j;\n"
#                     code += "for (j = 0; j < 16; ++j) {\n"
#                     code += f"  if (out_cnt >= {k}) break;\n"
#                     code += f"  v_bits = reg32({top_val_base} + j * 4);\n"
#                     code += f"  idx = reg32({top_idx_base} + j * 4);\n"
#                     code += f"  reg32({out_val_base} + {k} * 4 * i + out_cnt * 4) = v_bits;\n"
#                     code += f"  real_idx = reg32({cand_idx_base} + idx * 4);\n"
#                     code += f"  reg32({out_idx_base} + {k} * 4 * i + out_cnt * 4) = real_idx;\n"
#                     code += f"  reg32({cand_val_base} + idx * 4) = {neg_inf};\n"
#                     code += "  out_cnt += 1;\n"
#                     code += "}\n"
#                     code += "}\n"
#                     self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_rounds_cand()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    


# v2 version
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # top16 out
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) defer remaining selection to KTop16 kernel
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "uint32_t cur_key, worst_key;\n"
#         code += "uint32_t row_out_val_base;\n"
#         code += "uint32_t row_out_idx_base;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = 0;\n"
#         code += "for (b = threshold_bin + 1; b < BIN_NUM; ++b) { high_cnt += bin_cnt[b]; }\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int p;\n"
#         code += "int worst_pos;\n"
#         code += "uint32_t cur_idx, worst_idx;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#         code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += f"      reg32({cand_val_base} + cand_cnt * 4) = v_bits;\n"
#         code += f"      reg32({cand_idx_base} + cand_cnt * 4) = (uint32_t)j;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "    } else {\n"
#         code += "      worst_pos = 0;\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += "      worst_key = v_bits;\n"
#         code += "      if (worst_key & 0x80000000u) { worst_key = ~worst_key; } else { worst_key |= 0x80000000u; }\n"
#         code += f"      worst_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      for (p = 1; p < cand_cnt; ++p) {\n"
#         code += f"        v_bits = reg32({cand_val_base} + p * 4);\n"
#         code += "        cur_key = v_bits;\n"
#         code += "        if (cur_key & 0x80000000u) { cur_key = ~cur_key; } else { cur_key |= 0x80000000u; }\n"
#         code += f"        cur_idx = reg32({cand_idx_base} + p * 4);\n"
#         code += "        if ((cur_key < worst_key) || ((cur_key == worst_key) && (cur_idx > worst_idx))) {\n"
#         code += "          worst_pos = p;\n"
#         code += "          worst_key = cur_key;\n"
#         code += "          worst_idx = cur_idx;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += "      cur_idx = (uint32_t)j;\n"
#         code += "      if ((u_bits > worst_key) || ((u_bits == worst_key) && (cur_idx < worst_idx))) {\n"
#         code += f"        reg32({cand_val_base} + worst_pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + worst_pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < th_cnt; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096))
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)
#         base_m_addr_odd = t_in.addr + m_stride * (mb * tile_m + (i - 1))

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

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         c1_k = k // 16
#         t_cand = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_2[0], shape=(1, c1_k, 1, 16), strides=None
#         )
#         k_top_cand, _ = sch.compute(
#             KTop16,
#             [t_cand],
#             self.block_1[0],
#             attrs={VectorAttrs.K: 16},
#             dst_dtype=SHType.fp32,
#             no_trans=True,
#         )

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_odd = KlRDMA("load_m_odd")
#         k_load_odd.construct([deepcopy(t_m_src_odd)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_odd.set_wbarrier(self.wbarrier)
#         k_load_odd.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         k_top_cand.set_wbarrier([])
#         k_top_cand.set_sbarrier([3])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         top_val_base = l2_abs_addr + self.block_1[0]
#         top_idx_base = top_val_base + 16 * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_rounds_cand():
#             rounds = (th_cnt + 15) // 16
#             with self.job._if(th_cnt > 0):
#                 for r in range(k // 16):
#                     with self.job._if(r < rounds):
#                         self.job._fn(deepcopy(k_top_cand))
#                         self.job.scalar_wait(False, [3])
#                         code = "{\n"
#                         code += "uint32_t v_bits, idx, real_idx;\n"
#                         code += "uint32_t row_out_val_base, row_out_idx_base;\n"
#                         code += "int j;\n"
#                         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#                         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#                         code += "for (j = 0; j < 16; ++j) {\n"
#                         code += f"  if (out_cnt >= {k}) break;\n"
#                         code += f"  v_bits = reg32({top_val_base} + j * 4);\n"
#                         code += f"  idx = reg32({top_idx_base} + j * 4);\n"
#                         code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#                         code += f"  real_idx = reg32({cand_idx_base} + idx * 4);\n"
#                         code += "  reg32(row_out_idx_base + out_cnt * 4) = real_idx;\n"
#                         code += f"  reg32({cand_val_base} + idx * 4) = {neg_inf};\n"
#                         code += "  out_cnt += 1;\n"
#                         code += "}\n"
#                         code += "}\n"
#                         self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_rounds_cand()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_rounds_cand()
#                 with self.job._else():
#                     self.job._fn(deepcopy(k_load_odd))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    


# v3 version
# little change, remove some code load_odd code
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # top16 out
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) defer remaining selection to KTop16 kernel
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "uint32_t cur_key, worst_key;\n"
#         code += "uint32_t row_out_val_base;\n"
#         code += "uint32_t row_out_idx_base;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = 0;\n"
#         code += "for (b = threshold_bin + 1; b < BIN_NUM; ++b) { high_cnt += bin_cnt[b]; }\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int p;\n"
#         code += "int worst_pos;\n"
#         code += "uint32_t cur_idx, worst_idx;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#         code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += f"      reg32({cand_val_base} + cand_cnt * 4) = v_bits;\n"
#         code += f"      reg32({cand_idx_base} + cand_cnt * 4) = (uint32_t)j;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "    } else {\n"
#         code += "      worst_pos = 0;\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += "      worst_key = v_bits;\n"
#         code += "      if (worst_key & 0x80000000u) { worst_key = ~worst_key; } else { worst_key |= 0x80000000u; }\n"
#         code += f"      worst_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      for (p = 1; p < cand_cnt; ++p) {\n"
#         code += f"        v_bits = reg32({cand_val_base} + p * 4);\n"
#         code += "        cur_key = v_bits;\n"
#         code += "        if (cur_key & 0x80000000u) { cur_key = ~cur_key; } else { cur_key |= 0x80000000u; }\n"
#         code += f"        cur_idx = reg32({cand_idx_base} + p * 4);\n"
#         code += "        if ((cur_key < worst_key) || ((cur_key == worst_key) && (cur_idx > worst_idx))) {\n"
#         code += "          worst_pos = p;\n"
#         code += "          worst_key = cur_key;\n"
#         code += "          worst_idx = cur_idx;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += "      cur_idx = (uint32_t)j;\n"
#         code += "      if ((u_bits > worst_key) || ((u_bits == worst_key) && (cur_idx < worst_idx))) {\n"
#         code += f"        reg32({cand_val_base} + worst_pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + worst_pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < th_cnt; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096))
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)

#         t_m_src_even = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_even,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         c1_k = k // 16
#         t_cand = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_2[0], shape=(1, c1_k, 1, 16), strides=None
#         )
#         k_top_cand, _ = sch.compute(
#             KTop16,
#             [t_cand],
#             self.block_1[0],
#             attrs={VectorAttrs.K: 16},
#             dst_dtype=SHType.fp32,
#             no_trans=True,
#         )

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         k_top_cand.set_wbarrier([])
#         k_top_cand.set_sbarrier([3])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         top_val_base = l2_abs_addr + self.block_1[0]
#         top_idx_base = top_val_base + 16 * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_rounds_cand():
#             rounds = (th_cnt + 15) // 16
#             with self.job._if(th_cnt > 0):
#                 for r in range(k // 16):
#                     with self.job._if(r < rounds):
#                         self.job._fn(deepcopy(k_top_cand))
#                         self.job.scalar_wait(False, [3])
#                         code = "{\n"
#                         code += "uint32_t v_bits, idx, real_idx;\n"
#                         code += "uint32_t row_out_val_base, row_out_idx_base;\n"
#                         code += "int j;\n"
#                         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#                         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#                         code += "for (j = 0; j < 16; ++j) {\n"
#                         code += f"  if (out_cnt >= {k}) break;\n"
#                         code += f"  v_bits = reg32({top_val_base} + j * 4);\n"
#                         code += f"  idx = reg32({top_idx_base} + j * 4);\n"
#                         code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#                         code += f"  real_idx = reg32({cand_idx_base} + idx * 4);\n"
#                         code += "  reg32(row_out_idx_base + out_cnt * 4) = real_idx;\n"
#                         code += f"  reg32({cand_val_base} + idx * 4) = {neg_inf};\n"
#                         code += "  out_cnt += 1;\n"
#                         code += "}\n"
#                         code += "}\n"
#                         self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_rounds_cand()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_rounds_cand()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_rounds_cand()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    

# v4 version
# use minimum-heap 
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # top16 out
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) defer remaining selection to KTop16 kernel
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t right_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "uint32_t row_out_val_base;\n"
#         code += "uint32_t row_out_idx_base;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = 0;\n"
#         code += "for (b = threshold_bin + 1; b < BIN_NUM; ++b) { high_cnt += bin_cnt[b]; }\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int pos, parent, left, right, child;\n"
#         code += "uint32_t cur_idx, parent_idx, child_idx, right_idx, root_idx;\n"
#         code += "uint32_t parent_key, child_key, right_key, root_key;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#         code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    cur_idx = (uint32_t)j;\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += "      pos = cand_cnt;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "      while (pos > 0) {\n"
#         code += "        parent = (pos - 1) >> 1;\n"
#         code += f"        v_bits = reg32({cand_val_base} + parent * 4);\n"
#         code += "        parent_key = v_bits;\n"
#         code += "        if (parent_key & 0x80000000u) { parent_key = ~parent_key; } else { parent_key |= 0x80000000u; }\n"
#         code += f"        parent_idx = reg32({cand_idx_base} + parent * 4);\n"
#         code += "        if ((u_bits < parent_key) || ((u_bits == parent_key) && (cur_idx > parent_idx))) {\n"
#         code += f"          reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"          reg32({cand_idx_base} + pos * 4) = parent_idx;\n"
#         code += "          pos = parent;\n"
#         code += "        } else {\n"
#         code += "          break;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += f"      reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"      reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += "    } else {\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += "      root_key = v_bits;\n"
#         code += "      if (root_key & 0x80000000u) { root_key = ~root_key; } else { root_key |= 0x80000000u; }\n"
#         code += f"      root_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      if ((u_bits > root_key) || ((u_bits == root_key) && (cur_idx < root_idx))) {\n"
#         code += "        pos = 0;\n"
#         code += "        while (1) {\n"
#         code += "          left = (pos << 1) + 1;\n"
#         code += "          if (left >= th_cnt) break;\n"
#         code += "          child = left;\n"
#         code += f"          v_bits = reg32({cand_val_base} + left * 4);\n"
#         code += "          child_key = v_bits;\n"
#         code += "          if (child_key & 0x80000000u) { child_key = ~child_key; } else { child_key |= 0x80000000u; }\n"
#         code += f"          child_idx = reg32({cand_idx_base} + left * 4);\n"
#         code += "          right = left + 1;\n"
#         code += "          if (right < th_cnt) {\n"
#         code += f"            right_bits = reg32({cand_val_base} + right * 4);\n"
#         code += "            right_key = right_bits;\n"
#         code += "            if (right_key & 0x80000000u) { right_key = ~right_key; } else { right_key |= 0x80000000u; }\n"
#         code += f"            right_idx = reg32({cand_idx_base} + right * 4);\n"
#         code += "            if ((right_key < child_key) || ((right_key == child_key) && (right_idx > child_idx))) {\n"
#         code += "              child = right;\n"
#         code += "              child_key = right_key;\n"
#         code += "              child_idx = right_idx;\n"
#         code += "              v_bits = right_bits;\n"
#         code += "            }\n"
#         code += "          }\n"
#         code += "          if ((child_key < u_bits) || ((child_key == u_bits) && (child_idx > cur_idx))) {\n"
#         code += f"            reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"            reg32({cand_idx_base} + pos * 4) = child_idx;\n"
#         code += "            pos = child;\n"
#         code += "          } else {\n"
#         code += "            break;\n"
#         code += "          }\n"
#         code += "        }\n"
#         code += f"        reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < th_cnt; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096)) # test bin_num 256->2048
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)

#         t_m_src_even = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_even,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         c1_k = k // 16
#         t_cand = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_2[0], shape=(1, c1_k, 1, 16), strides=None
#         )
#         k_top_cand, _ = sch.compute(
#             KTop16,
#             [t_cand],
#             self.block_1[0],
#             attrs={VectorAttrs.K: 16},
#             dst_dtype=SHType.fp32,
#             no_trans=True,
#         )

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         k_top_cand.set_wbarrier([])
#         k_top_cand.set_sbarrier([3])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         top_val_base = l2_abs_addr + self.block_1[0]
#         top_idx_base = top_val_base + 16 * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_rounds_cand():
#             rounds = (th_cnt + 15) // 16
#             with self.job._if(th_cnt > 0):
#                 for r in range(k // 16):
#                     with self.job._if(r < rounds):
#                         self.job._fn(deepcopy(k_top_cand))
#                         self.job.scalar_wait(False, [3])
#                         code = "{\n"
#                         code += "uint32_t v_bits, idx, real_idx;\n"
#                         code += "uint32_t row_out_val_base, row_out_idx_base;\n"
#                         code += "int j;\n"
#                         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#                         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#                         code += "for (j = 0; j < 16; ++j) {\n"
#                         code += f"  if (out_cnt >= {k}) break;\n"
#                         code += f"  v_bits = reg32({top_val_base} + j * 4);\n"
#                         code += f"  idx = reg32({top_idx_base} + j * 4);\n"
#                         code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#                         code += f"  real_idx = reg32({cand_idx_base} + idx * 4);\n"
#                         code += "  reg32(row_out_idx_base + out_cnt * 4) = real_idx;\n"
#                         code += f"  reg32({cand_val_base} + idx * 4) = {neg_inf};\n"
#                         code += "  out_cnt += 1;\n"
#                         code += "}\n"
#                         code += "}\n"
#                         self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_rounds_cand()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_rounds_cand()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_rounds_cand()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_rounds_cand()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    


# v5 version  580000 ns fastest
# use minimum-heap and dropoff ktop16 in threshold bin
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         # Keep [3,4) as spare gap for future tuning.
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         neg_inf,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) append threshold-bin candidates directly (unordered output)
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t right_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "uint32_t row_out_val_base;\n"
#         code += "uint32_t row_out_idx_base;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "int cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  bin_cnt[b] += 1;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = 0;\n"
#         code += "for (b = threshold_bin + 1; b < BIN_NUM; ++b) { high_cnt += bin_cnt[b]; }\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int pos, parent, left, right, child;\n"
#         code += "uint32_t cur_idx, parent_idx, child_idx, right_idx, root_idx;\n"
#         code += "uint32_t parent_key, child_key, right_key, root_key;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#         code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    cur_idx = (uint32_t)j;\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += "      pos = cand_cnt;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "      while (pos > 0) {\n"
#         code += "        parent = (pos - 1) >> 1;\n"
#         code += f"        v_bits = reg32({cand_val_base} + parent * 4);\n"
#         code += "        parent_key = v_bits;\n"
#         code += "        if (parent_key & 0x80000000u) { parent_key = ~parent_key; } else { parent_key |= 0x80000000u; }\n"
#         code += f"        parent_idx = reg32({cand_idx_base} + parent * 4);\n"
#         code += "        if ((u_bits < parent_key) || ((u_bits == parent_key) && (cur_idx > parent_idx))) {\n"
#         code += f"          reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"          reg32({cand_idx_base} + pos * 4) = parent_idx;\n"
#         code += "          pos = parent;\n"
#         code += "        } else {\n"
#         code += "          break;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += f"      reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"      reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += "    } else {\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += "      root_key = v_bits;\n"
#         code += "      if (root_key & 0x80000000u) { root_key = ~root_key; } else { root_key |= 0x80000000u; }\n"
#         code += f"      root_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      if ((u_bits > root_key) || ((u_bits == root_key) && (cur_idx < root_idx))) {\n"
#         code += "        pos = 0;\n"
#         code += "        while (1) {\n"
#         code += "          left = (pos << 1) + 1;\n"
#         code += "          if (left >= th_cnt) break;\n"
#         code += "          child = left;\n"
#         code += f"          v_bits = reg32({cand_val_base} + left * 4);\n"
#         code += "          child_key = v_bits;\n"
#         code += "          if (child_key & 0x80000000u) { child_key = ~child_key; } else { child_key |= 0x80000000u; }\n"
#         code += f"          child_idx = reg32({cand_idx_base} + left * 4);\n"
#         code += "          right = left + 1;\n"
#         code += "          if (right < th_cnt) {\n"
#         code += f"            right_bits = reg32({cand_val_base} + right * 4);\n"
#         code += "            right_key = right_bits;\n"
#         code += "            if (right_key & 0x80000000u) { right_key = ~right_key; } else { right_key |= 0x80000000u; }\n"
#         code += f"            right_idx = reg32({cand_idx_base} + right * 4);\n"
#         code += "            if ((right_key < child_key) || ((right_key == child_key) && (right_idx > child_idx))) {\n"
#         code += "              child = right;\n"
#         code += "              child_key = right_key;\n"
#         code += "              child_idx = right_idx;\n"
#         code += "              v_bits = right_bits;\n"
#         code += "            }\n"
#         code += "          }\n"
#         code += "          if ((child_key < u_bits) || ((child_key == u_bits) && (child_idx > cur_idx))) {\n"
#         code += f"            reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"            reg32({cand_idx_base} + pos * 4) = child_idx;\n"
#         code += "            pos = child;\n"
#         code += "          } else {\n"
#         code += "            break;\n"
#         code += "          }\n"
#         code += "        }\n"
#         code += f"        reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"

#         code += "for (j = cand_cnt; j < th_cnt; ++j) {\n"
#         code += f"  reg32({cand_val_base} + j * 4) = {neg_inf};\n"
#         code += f"  reg32({cand_idx_base} + j * 4) = 0xffffffffu;\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096))
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)

#         t_m_src_even = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_even,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4

#         neg_inf = 0xff800000
#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             neg_inf,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_cand_direct():
#             with self.job._if(th_cnt > 0):
#                 code = "{\n"
#                 code += "uint32_t v_bits, idx;\n"
#                 code += "uint32_t row_out_val_base, row_out_idx_base;\n"
#                 code += "int j;\n"
#                 code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#                 code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#                 code += "for (j = 0; j < th_cnt; ++j) {\n"
#                 code += f"  if (out_cnt >= {k}) break;\n"
#                 code += f"  v_bits = reg32({cand_val_base} + j * 4);\n"
#                 code += f"  idx = reg32({cand_idx_base} + j * 4);\n"
#                 code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#                 code += "  reg32(row_out_idx_base + out_cnt * 4) = idx;\n"
#                 code += "  out_cnt += 1;\n"
#                 code += "}\n"
#                 code += "}\n"
#                 self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_cand_direct()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_cand_direct()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_cand_direct()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_cand_direct()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_cand_direct()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    


# v6 version  slower than v5 800000ns (25-03-20)
# add L2 bin-id buffer
# cand heap add key cache
# from copy import deepcopy
# import math

# from AGOPS.operator_compiler.task.vector.vector_task import VecTask
# from AGOPS.operator_compiler.task.vector.helper import VecSchedule
# from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
# from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
# from AGOPS.operator_compiler.kernel import KlRDMA


# class OptimTop2048Task(VecTask):

#     def alloc_l2(self):
#         self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
#         self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # bin-id cache
#         self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx+key)
#         self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
#         self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

#     def shape_norm(self):
#         shape = self.tensor_in_list[0].shape
#         assert len(shape) == 4 and shape[-1] == 16, (
#             "only support (tile, c1, m, 16) shape"
#         )
#         c1 = shape[1]
#         assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

#     def _emit_bucket_topk_code(
#         self,
#         row_base,
#         out_val_base,
#         out_idx_base,
#         cand_val_base,
#         cand_idx_base,
#         cand_key_base,
#         bin_cache_base,
#         use_bin_cache,
#         k,
#         vocab_size,
#         bin_num,
#         bin_shift,
#         c1_stride_bytes,
#         ele_bytes,
#     ):
#         # Local bucketed top-k selection in scalar code:
#         # 1) bit-based bucket mapping (no min/max scan)
#         # 2) find threshold bin by reverse prefix
#         # 3) keep bins above threshold + best from threshold bin
#         # 4) append threshold-bin candidates directly (unordered output)
#         code = "{\n"
#         code += "int j, b;\n"
#         code += "uint32_t v_bits;\n"
#         code += "uint32_t right_bits;\n"
#         code += "uint32_t cur_bits;\n"
#         code += "uint32_t u_bits;\n"
#         code += "uint32_t row_out_val_base;\n"
#         code += "uint32_t row_out_idx_base;\n"
#         code += "uint32_t c1_id;\n"
#         code += "uint32_t inner;\n"
#         code += f"const int K = {k};\n"
#         code += f"const int VOCAB = {vocab_size};\n"
#         code += f"const int BIN_NUM = {bin_num};\n"
#         code += f"const int BIN_SHIFT = {bin_shift};\n"
#         code += f"int bin_cnt[{bin_num}];\n"
#         code += "cand_cnt = 0;\n"
#         code += "out_cnt = 0;\n"
#         code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#         code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#         code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  bin_cnt[b] += 1;\n"
#         if use_bin_cache:
#             code += f"  reg16({bin_cache_base} + j * 2) = (uint32_t)b;\n"
#         code += "}\n"

#         code += "int threshold_bin = 0;\n"
#         code += "int acc = 0;\n"
#         code += "int high_cnt;\n"
#         code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
#         code += "  int c = bin_cnt[b];\n"
#         code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
#         code += "  acc += c;\n"
#         code += "}\n"
#         code += "high_cnt = acc;\n"
#         code += "th_cnt = K - high_cnt;\n"
#         code += "if (th_cnt < 0) th_cnt = 0;\n"

#         code += "int pos, parent, left, right, child;\n"
#         code += "uint32_t cur_idx, parent_idx, child_idx, right_idx, root_idx;\n"
#         code += "uint32_t parent_key, child_key, right_key, root_key;\n"
#         code += "for (j = 0; j < VOCAB; ++j) {\n"
#         code += "  c1_id = (uint32_t)j >> 4;\n"
#         code += "  inner = (uint32_t)j & 0xF;\n"
#         code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
#         code += "  cur_bits = v_bits;\n"
#         code += "  u_bits = v_bits;\n"
#         code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
#         if use_bin_cache:
#             code += f"  b = (int)reg16({bin_cache_base} + j * 2);\n"
#         else:
#             code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
#         code += "  if (b > threshold_bin) {\n"
#         code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#         code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
#         code += "    out_cnt += 1;\n"
#         code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
#         code += "    cur_idx = (uint32_t)j;\n"
#         code += "    if (cand_cnt < th_cnt) {\n"
#         code += "      pos = cand_cnt;\n"
#         code += "      cand_cnt += 1;\n"
#         code += "      while (pos > 0) {\n"
#         code += "        parent = (pos - 1) >> 1;\n"
#         code += f"        v_bits = reg32({cand_val_base} + parent * 4);\n"
#         code += f"        parent_key = reg32({cand_key_base} + parent * 4);\n"
#         code += f"        parent_idx = reg32({cand_idx_base} + parent * 4);\n"
#         code += "        if ((u_bits < parent_key) || ((u_bits == parent_key) && (cur_idx > parent_idx))) {\n"
#         code += f"          reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"          reg32({cand_idx_base} + pos * 4) = parent_idx;\n"
#         code += f"          reg32({cand_key_base} + pos * 4) = parent_key;\n"
#         code += "          pos = parent;\n"
#         code += "        } else {\n"
#         code += "          break;\n"
#         code += "        }\n"
#         code += "      }\n"
#         code += f"      reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"      reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += f"      reg32({cand_key_base} + pos * 4) = u_bits;\n"
#         code += "    } else {\n"
#         code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
#         code += f"      root_key = reg32({cand_key_base} + 0 * 4);\n"
#         code += f"      root_idx = reg32({cand_idx_base} + 0 * 4);\n"
#         code += "      if ((u_bits > root_key) || ((u_bits == root_key) && (cur_idx < root_idx))) {\n"
#         code += "        pos = 0;\n"
#         code += "        while (1) {\n"
#         code += "          left = (pos << 1) + 1;\n"
#         code += "          if (left >= th_cnt) break;\n"
#         code += "          child = left;\n"
#         code += f"          v_bits = reg32({cand_val_base} + left * 4);\n"
#         code += f"          child_key = reg32({cand_key_base} + left * 4);\n"
#         code += f"          child_idx = reg32({cand_idx_base} + left * 4);\n"
#         code += "          right = left + 1;\n"
#         code += "          if (right < th_cnt) {\n"
#         code += f"            right_bits = reg32({cand_val_base} + right * 4);\n"
#         code += f"            right_key = reg32({cand_key_base} + right * 4);\n"
#         code += f"            right_idx = reg32({cand_idx_base} + right * 4);\n"
#         code += "            if ((right_key < child_key) || ((right_key == child_key) && (right_idx > child_idx))) {\n"
#         code += "              child = right;\n"
#         code += "              child_key = right_key;\n"
#         code += "              child_idx = right_idx;\n"
#         code += "              v_bits = right_bits;\n"
#         code += "            }\n"
#         code += "          }\n"
#         code += "          if ((child_key < u_bits) || ((child_key == u_bits) && (child_idx > cur_idx))) {\n"
#         code += f"            reg32({cand_val_base} + pos * 4) = v_bits;\n"
#         code += f"            reg32({cand_idx_base} + pos * 4) = child_idx;\n"
#         code += f"            reg32({cand_key_base} + pos * 4) = child_key;\n"
#         code += "            pos = child;\n"
#         code += "          } else {\n"
#         code += "            break;\n"
#         code += "          }\n"
#         code += "        }\n"
#         code += f"        reg32({cand_val_base} + pos * 4) = cur_bits;\n"
#         code += f"        reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
#         code += f"        reg32({cand_key_base} + pos * 4) = u_bits;\n"
#         code += "      }\n"
#         code += "    }\n"
#         code += "  }\n"
#         code += "}\n"
#         code += "}\n"
#         return code

#     def lower(self):
#         self.job.loading_variable(self.search_vars(), self.vars_address)
#         self.shape_norm()
#         self.alloc_l2()
#         self.job.enable_float()
#         sch = VecSchedule()

#         tensor_list = self.tile_parallel()
#         t_in = tensor_list[0]
#         assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

#         c1 = t_in.shape[1]
#         M = t_in.shape[2]
#         k = self.attrs.get(VectorAttrs.K, 2048)
#         assert isinstance(k, int) and k > 0, "K must be positive"
#         assert k % 16 == 0, "K must be multiple of 16 for top2048"
#         vocab_size = c1 * 16
#         assert k <= vocab_size, "K must be <= vocab size"

#         bin_num = int(self.attrs.get("bin_num", 4096)) # test bin_num 256->2048
#         assert bin_num > 1, "bin_num must be > 1"
#         assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
#         bin_bits = int(math.log2(bin_num))
#         assert bin_bits <= 16, "bin_num too large"
#         bin_shift = 32 - bin_bits

#         # output tensor & tiling M (need tile_m for load address)
#         t_out_val = self.tensor_out_list[0]
#         t_out_idx = self.tensor_out_list[1]
#         out_val_bytes = t_out_val.ele_bytes
#         out_idx_bytes = 4
#         assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
#         max_bytes = out_val_bytes if out_val_bytes > out_idx_bytes else out_idx_bytes
#         tile_m_raw = L2.L2_GROUP_SIZE // (k * max_bytes)
#         tile_m = (tile_m_raw // 2) * 2  # keep even for 2-row load pattern
#         assert tile_m > 0, "tile_m is too small for current k and dtype"
#         full_tile_cnt = M // tile_m
#         rem_m = M % tile_m
#         rem_base = full_tile_cnt * tile_m

#         m_stride = t_in.shape[3] * t_in.ele_bytes
#         stride_bytes = M * t_in.shape[3] * t_in.ele_bytes
#         stride_c1 = stride_bytes // 128

#         i = Var("i", dtype=SHType.int32)
#         mb = Var("mb", dtype=SHType.int32)
#         out_cnt = Var("out_cnt", dtype=SHType.int32)
#         th_cnt = Var("th_cnt", dtype=SHType.int32)
#         cand_cnt = Var("cand_cnt", dtype=SHType.int32)

#         # load address (per-tile base: mb * tile_m)
#         base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)

#         t_m_src_even = t_in.clone(
#             shape=(1, c1, 1, 32),
#             addr=base_m_addr_even,
#             strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
#         )

#         t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
#         # single-row load (for odd remainder tail or M==1)
#         single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
#         t_m_src_single = t_in.clone(
#             shape=(1, c1, 1, 16),
#             addr=base_m_addr_even,
#             strides=single_src_strides,
#         )
#         t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

#         k_load_even = KlRDMA("load_m_even")
#         k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

#         k_load_single = KlRDMA("load_m_single")
#         k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

#         t_pack_val = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
#         )
#         t_pack_idx = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
#         )
#         full_tile_base = mb * tile_m

#         k_store_val, _ = sch.store_pattern(
#             t_pack_val,
#             t_out_val.addr + full_tile_base * (k * out_val_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx, _ = sch.store_pattern(
#             t_pack_idx,
#             t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         t_pack_val_rem = t_out_val.clone(
#             loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
#         )
#         t_pack_idx_rem = t_out_idx.clone(
#             loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
#         )
#         k_store_val_rem, _ = sch.store_pattern(
#             t_pack_val_rem,
#             t_out_val.addr + rem_base * k * out_val_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )
#         k_store_idx_rem, _ = sch.store_pattern(
#             t_pack_idx_rem,
#             t_out_idx.addr + rem_base * k * out_idx_bytes,
#             SplitInfo(LayoutKind.ELEMENT_WISE),
#         )

#         k_load_even.set_wbarrier(self.wbarrier)
#         k_load_even.set_sbarrier([2])
#         k_load_single.set_wbarrier(self.wbarrier)
#         k_load_single.set_sbarrier([2])

#         k_store_val.set_wbarrier([3])
#         k_store_val.set_sbarrier([4])
#         k_store_idx.set_wbarrier([4])
#         k_store_idx.set_sbarrier([5])

#         k_store_val_rem.set_wbarrier([3])
#         k_store_val_rem.set_sbarrier([4])
#         k_store_idx_rem.set_wbarrier([4])
#         k_store_idx_rem.set_sbarrier([5])

#         l2_abs_addr = L2.L2_ABS_ADDR
#         row_base_even = l2_abs_addr + self.block_0[0]
#         row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
#         out_val_base = l2_abs_addr + self.block_3[0]
#         out_idx_base = l2_abs_addr + self.block_4[0]
#         bin_cache_base = l2_abs_addr + self.block_1[0]
#         cand_val_base = l2_abs_addr + self.block_2[0]
#         cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
#         cand_key_base = l2_abs_addr + self.block_2[0] + k * 8

#         cand_buf_bytes = self.block_2[1] - self.block_2[0]
#         assert k * 12 <= cand_buf_bytes, "cand buffer is too small for val+idx+key"
#         bin_cache_capacity = (self.block_1[1] - self.block_1[0]) // 2
#         use_bin_cache = vocab_size <= bin_cache_capacity

#         c1_stride_bytes = 32 * t_in.ele_bytes
#         c1_stride_bytes_single = 16 * t_in.ele_bytes

#         self.job._var_init("mb", SHType.int32, 0)
#         self.job._var_init("i", SHType.int32, 0)
#         self.job._var_init("out_cnt", SHType.int32, 0)
#         self.job._var_init("th_cnt", SHType.int32, 0)
#         self.job._var_init("cand_cnt", SHType.int32, 0)

#         bucket_code_even = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             cand_key_base,
#             bin_cache_base,
#             use_bin_cache,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_odd = self._emit_bucket_topk_code(
#             row_base_odd,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             cand_key_base,
#             bin_cache_base,
#             use_bin_cache,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             c1_stride_bytes,
#             t_in.ele_bytes,
#         )
#         bucket_code_single = self._emit_bucket_topk_code(
#             row_base_even,
#             out_val_base,
#             out_idx_base,
#             cand_val_base,
#             cand_idx_base,
#             cand_key_base,
#             bin_cache_base,
#             use_bin_cache,
#             k,
#             vocab_size,
#             bin_num,
#             bin_shift,
#             c1_stride_bytes_single,
#             t_in.ele_bytes,
#         )

#         def emit_cand_direct():
#             with self.job._if(cand_cnt > 0):
#                 code = "{\n"
#                 code += "uint32_t v_bits, idx;\n"
#                 code += "uint32_t row_out_val_base, row_out_idx_base;\n"
#                 code += "int j;\n"
#                 code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
#                 code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
#                 code += "for (j = 0; j < cand_cnt; ++j) {\n"
#                 code += f"  if (out_cnt >= {k}) break;\n"
#                 code += f"  v_bits = reg32({cand_val_base} + j * 4);\n"
#                 code += f"  idx = reg32({cand_idx_base} + j * 4);\n"
#                 code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
#                 code += "  reg32(row_out_idx_base + out_cnt * 4) = idx;\n"
#                 code += "  out_cnt += 1;\n"
#                 code += "}\n"
#                 code += "}\n"
#                 self.job._fn(code)

#         with self.job._initial_for(mb, mb < full_tile_cnt, 1):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < tile_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     self.job._fn(deepcopy(k_load_even))
#                     self.job.scalar_wait(False, [2])
#                     self.job._fn(bucket_code_even)
#                     emit_cand_direct()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_cand_direct()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val))
#             self.job._fn(deepcopy(k_store_idx))
#             self.job.scalar_wait(False, [5])

#         with self.job._if(rem_m != 0):
#             self.job._fn("i = 0;\n")
#             with self.job._initial_for(i, i < rem_m, 1):
#                 with self.job._if(i & 1 == 0):
#                     with self.job._if((rem_m & 1) and (i == rem_m - 1)):
#                         self.job._fn(deepcopy(k_load_single))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_single)
#                         emit_cand_direct()
#                     with self.job._else():
#                         self.job._fn(deepcopy(k_load_even))
#                         self.job.scalar_wait(False, [2])
#                         self.job._fn(bucket_code_even)
#                         emit_cand_direct()
#                 with self.job._else():
#                     # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
#                     self.job._fn(bucket_code_odd)
#                     emit_cand_direct()

#             self.job.scalar_set([3])
#             self.job._fn(deepcopy(k_store_val_rem))
#             self.job._fn(deepcopy(k_store_idx_rem))
#             self.job.scalar_wait(False, [5])

#         self.job.scalar_set(self.sbarrier)
#         return self.job
    


# v7 version  bug need fix 450000
from copy import deepcopy
import math
import struct

from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
from AGOPS.operator_compiler.kernel import KlRDMA, FilteredReduceCountKernel


class OptimTop2048Task(VecTask):

    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE * 3]  # input scratch
        self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 4]  # bin-id cache
        self.block_2 = [L2.L2_GROUP_SIZE * 4, L2.L2_GROUP_SIZE * 6]  # cand buffer(val+idx+key)
        self.block_3 = [L2.L2_GROUP_SIZE * 6, L2.L2_GROUP_SIZE * 7]  # value scratch
        self.block_4 = [L2.L2_GROUP_SIZE * 7, L2.L2_GROUP_SIZE * 8]  # index scratch

    def shape_norm(self):
        shape = self.tensor_in_list[0].shape
        assert len(shape) == 4 and shape[-1] == 16, (
            "only support (tile, c1, m, 16) shape"
        )
        c1 = shape[1]
        assert isinstance(c1, int) and c1 > 0, "c1 must be positive"

    def _emit_bucket_topk_code(
        self,
        row_base,
        out_val_base,
        out_idx_base,
        cand_val_base,
        cand_idx_base,
        cand_key_base,
        bin_cache_base,
        use_bin_cache,
        k,
        vocab_size,
        bin_num,
        bin_shift,
        c1_stride_bytes,
        ele_bytes,
    ):
        # Local bucketed top-k selection in scalar code:
        # 1) bit-based bucket mapping (no min/max scan)
        # 2) find threshold bin by reverse prefix
        # 3) keep bins above threshold + best from threshold bin
        # 4) append threshold-bin candidates directly (unordered output)
        code = "{\n"
        code += "int j, b;\n"
        code += "uint32_t v_bits;\n"
        code += "uint32_t right_bits;\n"
        code += "uint32_t cur_bits;\n"
        code += "uint32_t u_bits;\n"
        code += "uint32_t row_out_val_base;\n"
        code += "uint32_t row_out_idx_base;\n"
        code += "uint32_t c1_id;\n"
        code += "uint32_t inner;\n"
        code += f"const int K = {k};\n"
        code += f"const int VOCAB = {vocab_size};\n"
        code += f"const int BIN_NUM = {bin_num};\n"
        code += f"const int BIN_SHIFT = {bin_shift};\n"
        code += f"int bin_cnt[{bin_num}];\n"
        code += "cand_cnt = 0;\n"
        code += "out_cnt = 0;\n"
        code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
        code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
        code += "for (b = 0; b < BIN_NUM; ++b) { bin_cnt[b] = 0; }\n"

        code += "for (j = 0; j < VOCAB; ++j) {\n"
        code += "  c1_id = (uint32_t)j >> 4;\n"
        code += "  inner = (uint32_t)j & 0xF;\n"
        code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
        code += "  u_bits = v_bits;\n"
        code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
        code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
        code += "  bin_cnt[b] += 1;\n"
        if use_bin_cache:
            code += f"  reg16({bin_cache_base} + j * 2) = (uint32_t)b;\n"
        code += "}\n"

        code += "int threshold_bin = 0;\n"
        code += "int acc = 0;\n"
        code += "int high_cnt;\n"
        code += "for (b = BIN_NUM - 1; b >= 0; --b) {\n"
        code += "  int c = bin_cnt[b];\n"
        code += "  if (acc + c >= K) { threshold_bin = b; break; }\n"
        code += "  acc += c;\n"
        code += "}\n"
        code += "high_cnt = acc;\n"
        code += "th_cnt = K - high_cnt;\n"
        code += "if (th_cnt < 0) th_cnt = 0;\n"

        code += "int pos, parent, left, right, child;\n"
        code += "uint32_t cur_idx, parent_idx, child_idx, right_idx, root_idx;\n"
        code += "uint32_t parent_key, child_key, right_key, root_key;\n"
        code += "for (j = 0; j < VOCAB; ++j) {\n"
        code += "  c1_id = (uint32_t)j >> 4;\n"
        code += "  inner = (uint32_t)j & 0xF;\n"
        code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
        code += "  cur_bits = v_bits;\n"
        code += "  u_bits = v_bits;\n"
        code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
        if use_bin_cache:
            code += f"  b = (int)reg16({bin_cache_base} + j * 2);\n"
        else:
            code += "  b = (int)(u_bits >> BIN_SHIFT);\n"
        code += "  if (b > threshold_bin) {\n"
        code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
        code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
        code += "    out_cnt += 1;\n"
        code += "  } else if (b == threshold_bin && th_cnt > 0) {\n"
        code += "    cur_idx = (uint32_t)j;\n"
        code += "    if (cand_cnt < th_cnt) {\n"
        code += "      pos = cand_cnt;\n"
        code += "      cand_cnt += 1;\n"
        code += "      while (pos > 0) {\n"
        code += "        parent = (pos - 1) >> 1;\n"
        code += f"        v_bits = reg32({cand_val_base} + parent * 4);\n"
        code += f"        parent_key = reg32({cand_key_base} + parent * 4);\n"
        code += f"        parent_idx = reg32({cand_idx_base} + parent * 4);\n"
        code += "        if ((u_bits < parent_key) || ((u_bits == parent_key) && (cur_idx > parent_idx))) {\n"
        code += f"          reg32({cand_val_base} + pos * 4) = v_bits;\n"
        code += f"          reg32({cand_idx_base} + pos * 4) = parent_idx;\n"
        code += f"          reg32({cand_key_base} + pos * 4) = parent_key;\n"
        code += "          pos = parent;\n"
        code += "        } else {\n"
        code += "          break;\n"
        code += "        }\n"
        code += "      }\n"
        code += f"      reg32({cand_val_base} + pos * 4) = cur_bits;\n"
        code += f"      reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
        code += f"      reg32({cand_key_base} + pos * 4) = u_bits;\n"
        code += "    } else {\n"
        code += f"      v_bits = reg32({cand_val_base} + 0 * 4);\n"
        code += f"      root_key = reg32({cand_key_base} + 0 * 4);\n"
        code += f"      root_idx = reg32({cand_idx_base} + 0 * 4);\n"
        code += "      if ((u_bits > root_key) || ((u_bits == root_key) && (cur_idx < root_idx))) {\n"
        code += "        pos = 0;\n"
        code += "        while (1) {\n"
        code += "          left = (pos << 1) + 1;\n"
        code += "          if (left >= th_cnt) break;\n"
        code += "          child = left;\n"
        code += f"          v_bits = reg32({cand_val_base} + left * 4);\n"
        code += f"          child_key = reg32({cand_key_base} + left * 4);\n"
        code += f"          child_idx = reg32({cand_idx_base} + left * 4);\n"
        code += "          right = left + 1;\n"
        code += "          if (right < th_cnt) {\n"
        code += f"            right_bits = reg32({cand_val_base} + right * 4);\n"
        code += f"            right_key = reg32({cand_key_base} + right * 4);\n"
        code += f"            right_idx = reg32({cand_idx_base} + right * 4);\n"
        code += "            if ((right_key < child_key) || ((right_key == child_key) && (right_idx > child_idx))) {\n"
        code += "              child = right;\n"
        code += "              child_key = right_key;\n"
        code += "              child_idx = right_idx;\n"
        code += "              v_bits = right_bits;\n"
        code += "            }\n"
        code += "          }\n"
        code += "          if ((child_key < u_bits) || ((child_key == u_bits) && (child_idx > cur_idx))) {\n"
        code += f"            reg32({cand_val_base} + pos * 4) = v_bits;\n"
        code += f"            reg32({cand_idx_base} + pos * 4) = child_idx;\n"
        code += f"            reg32({cand_key_base} + pos * 4) = child_key;\n"
        code += "            pos = child;\n"
        code += "          } else {\n"
        code += "            break;\n"
        code += "          }\n"
        code += "        }\n"
        code += f"        reg32({cand_val_base} + pos * 4) = cur_bits;\n"
        code += f"        reg32({cand_idx_base} + pos * 4) = cur_idx;\n"
        code += f"        reg32({cand_key_base} + pos * 4) = u_bits;\n"
        code += "      }\n"
        code += "    }\n"
        code += "  }\n"
        code += "}\n"
        code += "}\n"
        return code

    def _emit_threshold_scan_code(
        self,
        row_base,
        out_val_base,
        out_idx_base,
        k,
        vocab_size,
        c1_stride_bytes,
        ele_bytes,
        threshold_key_var,
    ):
        code = "{\n"
        code += "int j;\n"
        code += "uint32_t v_bits;\n"
        code += "uint32_t u_bits;\n"
        code += "uint32_t row_out_val_base;\n"
        code += "uint32_t row_out_idx_base;\n"
        code += "uint32_t c1_id;\n"
        code += "uint32_t inner;\n"
        code += f"const int K = {k};\n"
        code += f"const int VOCAB = {vocab_size};\n"
        code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
        code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
        code += "out_cnt = 0;\n"
        code += "for (j = 0; j < VOCAB; ++j) {\n"
        code += "  c1_id = (uint32_t)j >> 4;\n"
        code += "  inner = (uint32_t)j & 0xF;\n"
        code += f"  v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
        code += "  u_bits = v_bits;\n"
        code += "  if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
        code += f"  if (u_bits > {threshold_key_var}) {{\n"
        code += "    reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
        code += "    reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
        code += "    out_cnt += 1;\n"
        code += "  }\n"
        code += "}\n"
        code += "if (out_cnt < K) {\n"
        code += "  for (j = 0; j < VOCAB; ++j) {\n"
        code += "    c1_id = (uint32_t)j >> 4;\n"
        code += "    inner = (uint32_t)j & 0xF;\n"
        code += f"    v_bits = reg32({row_base} + c1_id * {c1_stride_bytes} + inner * {ele_bytes});\n"
        code += "    u_bits = v_bits;\n"
        code += "    if (u_bits & 0x80000000u) { u_bits = ~u_bits; } else { u_bits |= 0x80000000u; }\n"
        code += f"    if (u_bits == {threshold_key_var}) {{\n"
        code += "      reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
        code += "      reg32(row_out_idx_base + out_cnt * 4) = (uint32_t)j;\n"
        code += "      out_cnt += 1;\n"
        code += "      if (out_cnt >= K) break;\n"
        code += "    }\n"
        code += "  }\n"
        code += "}\n"
        code += "}\n"
        return code

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        self.job.enable_float()
        sch = VecSchedule()

        tensor_list = self.tile_parallel()
        t_in = tensor_list[0]
        assert t_in.dtype == SHType.fp32, "optim_top2048 currently only supports fp32 input for correctness"

        c1 = t_in.shape[1]
        M = t_in.shape[2]
        k = self.attrs.get(VectorAttrs.K, 2048)
        assert isinstance(k, int) and k > 0, "K must be positive"
        assert k % 16 == 0, "K must be multiple of 16 for top2048"
        vocab_size = c1 * 16
        assert k <= vocab_size, "K must be <= vocab size"

        use_count_kernel = bool(self.attrs.get("use_count_kernel", False))
        count_iters = int(self.attrs.get("count_iters", 32))
        assert count_iters > 0, "count_iters must be positive"

        bin_num = int(self.attrs.get("bin_num", 4096)) # test bin_num 256->2048
        assert bin_num > 1, "bin_num must be > 1"
        assert (bin_num & (bin_num - 1)) == 0, "bin_num must be power of two"
        bin_bits = int(math.log2(bin_num))
        assert bin_bits <= 16, "bin_num too large"
        bin_shift = 32 - bin_bits

        # output tensor & tiling M (need tile_m for load address)
        t_out_val = self.tensor_out_list[0]
        t_out_idx = self.tensor_out_list[1]
        out_val_bytes = t_out_val.ele_bytes
        out_idx_bytes = 4
        assert out_val_bytes == 4, "optim_top2048 output values must be fp32"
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

        i = Var("i", dtype=SHType.int32)
        mb = Var("mb", dtype=SHType.int32)
        out_cnt = Var("out_cnt", dtype=SHType.int32)
        th_cnt = Var("th_cnt", dtype=SHType.int32)
        cand_cnt = Var("cand_cnt", dtype=SHType.int32)
        lo_key = Var("lo_key", dtype=SHType.uint32)
        hi_key = Var("hi_key", dtype=SHType.uint32)
        mid_key = Var("mid_key", dtype=SHType.uint32)
        threshold_key = Var("threshold_key", dtype=SHType.uint32)
        threshold_bits = Var("threshold_bits", dtype=SHType.uint32)
        count_bits = Var("count_bits", dtype=SHType.uint32)
        iter_idx = Var("iter_idx", dtype=SHType.int32)

        # load address (per-tile base: mb * tile_m)
        base_m_addr_even = t_in.addr + m_stride * (mb * tile_m + i)

        t_m_src_even = t_in.clone(
            shape=(1, c1, 1, 32),
            addr=base_m_addr_even,
            strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
        )

        t_m_dst = t_m_src_even.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
        # single-row load (for odd remainder tail or M==1)
        single_src_strides = None if M == 1 else [[1, 1, c1, 1], [1, 0, stride_c1, 0]]
        t_m_src_single = t_in.clone(
            shape=(1, c1, 1, 16),
            addr=base_m_addr_even,
            strides=single_src_strides,
        )
        t_m_dst_single = t_m_src_single.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)

        k_load_even = KlRDMA("load_m_even")
        k_load_even.construct([deepcopy(t_m_src_even)], [deepcopy(t_m_dst)], {})

        k_load_single = KlRDMA("load_m_single")
        k_load_single.construct([deepcopy(t_m_src_single)], [deepcopy(t_m_dst_single)], {})

        t_pack_val = t_out_val.clone(
            loc=BufferType.L2, addr=self.block_3[0], shape=(tile_m, k)
        )
        t_pack_idx = t_out_idx.clone(
            loc=BufferType.L2, addr=self.block_4[0], shape=(tile_m, k)
        )
        full_tile_base = mb * tile_m

        k_store_val, _ = sch.store_pattern(
            t_pack_val,
            t_out_val.addr + full_tile_base * (k * out_val_bytes),
            SplitInfo(LayoutKind.ELEMENT_WISE),
        )
        k_store_idx, _ = sch.store_pattern(
            t_pack_idx,
            t_out_idx.addr + full_tile_base * (k * out_idx_bytes),
            SplitInfo(LayoutKind.ELEMENT_WISE),
        )

        t_pack_val_rem = t_out_val.clone(
            loc=BufferType.L2, addr=self.block_3[0], shape=(rem_m, k)
        )
        t_pack_idx_rem = t_out_idx.clone(
            loc=BufferType.L2, addr=self.block_4[0], shape=(rem_m, k)
        )
        k_store_val_rem, _ = sch.store_pattern(
            t_pack_val_rem,
            t_out_val.addr + rem_base * k * out_val_bytes,
            SplitInfo(LayoutKind.ELEMENT_WISE),
        )
        k_store_idx_rem, _ = sch.store_pattern(
            t_pack_idx_rem,
            t_out_idx.addr + rem_base * k * out_idx_bytes,
            SplitInfo(LayoutKind.ELEMENT_WISE),
        )

        k_load_even.set_wbarrier(self.wbarrier)
        k_load_even.set_sbarrier([2])
        k_load_single.set_wbarrier(self.wbarrier)
        k_load_single.set_sbarrier([2])

        k_store_val.set_wbarrier([3])
        k_store_val.set_sbarrier([4])
        k_store_idx.set_wbarrier([4])
        k_store_idx.set_sbarrier([5])

        k_store_val_rem.set_wbarrier([3])
        k_store_val_rem.set_sbarrier([4])
        k_store_idx_rem.set_wbarrier([4])
        k_store_idx_rem.set_sbarrier([5])

        l2_abs_addr = L2.L2_ABS_ADDR
        row_base_even = l2_abs_addr + self.block_0[0]
        row_base_odd = l2_abs_addr + self.block_0[0] + m_stride
        out_val_base = l2_abs_addr + self.block_3[0]
        out_idx_base = l2_abs_addr + self.block_4[0]
        bin_cache_base = l2_abs_addr + self.block_1[0]
        cand_val_base = l2_abs_addr + self.block_2[0]
        cand_idx_base = l2_abs_addr + self.block_2[0] + k * 4
        cand_key_base = l2_abs_addr + self.block_2[0] + k * 8
        count_param_base = l2_abs_addr + self.block_1[0]
        count_out_base = l2_abs_addr + self.block_2[0] + 64
        count_ones_base = l2_abs_addr + self.block_1[0] + 128

        cand_buf_bytes = self.block_2[1] - self.block_2[0]
        assert k * 12 <= cand_buf_bytes, "cand buffer is too small for val+idx+key"
        bin_cache_capacity = (self.block_1[1] - self.block_1[0]) // 2
        use_bin_cache = vocab_size <= bin_cache_capacity

        c1_stride_bytes = 32 * t_in.ele_bytes
        c1_stride_bytes_single = 16 * t_in.ele_bytes

        self.job._var_init("mb", SHType.int32, 0)
        self.job._var_init("i", SHType.int32, 0)
        self.job._var_init("out_cnt", SHType.int32, 0)
        self.job._var_init("th_cnt", SHType.int32, 0)
        self.job._var_init("cand_cnt", SHType.int32, 0)
        self.job._var_init("lo_key", SHType.uint32, 0)
        self.job._var_init("hi_key", SHType.uint32, 0)
        self.job._var_init("mid_key", SHType.uint32, 0)
        self.job._var_init("threshold_key", SHType.uint32, 0)
        self.job._var_init("threshold_bits", SHType.uint32, 0)
        self.job._var_init("count_bits", SHType.uint32, 0)
        self.job._var_init("iter_idx", SHType.int32, 0)

        k_fp_bits = struct.unpack("<I", struct.pack("<f", float(k)))[0]

        bucket_code_even = None
        bucket_code_odd = None
        bucket_code_single = None
        if not use_count_kernel:
            bucket_code_even = self._emit_bucket_topk_code(
                row_base_even,
                out_val_base,
                out_idx_base,
                cand_val_base,
                cand_idx_base,
                cand_key_base,
                bin_cache_base,
                use_bin_cache,
                k,
                vocab_size,
                bin_num,
                bin_shift,
                c1_stride_bytes,
                t_in.ele_bytes,
            )
            bucket_code_odd = self._emit_bucket_topk_code(
                row_base_odd,
                out_val_base,
                out_idx_base,
                cand_val_base,
                cand_idx_base,
                cand_key_base,
                bin_cache_base,
                use_bin_cache,
                k,
                vocab_size,
                bin_num,
                bin_shift,
                c1_stride_bytes,
                t_in.ele_bytes,
            )
            bucket_code_single = self._emit_bucket_topk_code(
                row_base_even,
                out_val_base,
                out_idx_base,
                cand_val_base,
                cand_idx_base,
                cand_key_base,
                bin_cache_base,
                use_bin_cache,
                k,
                vocab_size,
                bin_num,
                bin_shift,
                c1_stride_bytes_single,
                t_in.ele_bytes,
            )

        if use_count_kernel:
            ones_bytes = vocab_size * 4
            ones_capacity = (self.block_1[1] - self.block_1[0]) - 128
            assert ones_bytes <= ones_capacity, "count ones buffer is too small in block_1"

            t_probs_flat_even = t_in.clone(
                name='probs_flat_even',
                shape=(vocab_size,),
                loc=BufferType.L2,
                addr=self.block_0[0]
            )
            t_count_param = t_in.clone(
                name='count_param',
                shape=(16,),
                dtype=SHType.fp32,
                loc=BufferType.L2,
                addr=self.block_1[0]
            )
            t_count_ones = t_in.clone(
                name='count_ones',
                shape=(vocab_size,),
                dtype=SHType.fp32,
                loc=BufferType.L2,
                addr=self.block_1[0] + 128
            )
            t_count_out = t_in.clone(
                name='count_out',
                shape=(16,),
                dtype=SHType.fp32,
                loc=BufferType.L2,
                addr=self.block_2[0] + 64
            )
            k_count_even = FilteredReduceCountKernel('filtered_reduce_count_even')
            k_count_even.construct(
                [deepcopy(t_probs_flat_even), deepcopy(t_count_ones), deepcopy(t_count_param)],
                [deepcopy(t_count_out)],
                attrs={'from_l1': True}
            )
            k_count_single = FilteredReduceCountKernel('filtered_reduce_count_single')
            k_count_single.construct(
                [deepcopy(t_probs_flat_even), deepcopy(t_count_ones), deepcopy(t_count_param)],
                [deepcopy(t_count_out)],
                attrs={'from_l1': True}
            )

            k_count_even.set_sbarrier([6])
            k_count_single.set_sbarrier([6])

        def emit_cand_direct():
            with self.job._if(cand_cnt > 0):
                code = "{\n"
                code += "uint32_t v_bits, idx;\n"
                code += "uint32_t row_out_val_base, row_out_idx_base;\n"
                code += "int j;\n"
                code += f"row_out_val_base = {out_val_base} + {k} * 4 * i;\n"
                code += f"row_out_idx_base = {out_idx_base} + {k} * 4 * i;\n"
                code += "for (j = 0; j < cand_cnt; ++j) {\n"
                code += f"  if (out_cnt >= {k}) break;\n"
                code += f"  v_bits = reg32({cand_val_base} + j * 4);\n"
                code += f"  idx = reg32({cand_idx_base} + j * 4);\n"
                code += "  reg32(row_out_val_base + out_cnt * 4) = v_bits;\n"
                code += "  reg32(row_out_idx_base + out_cnt * 4) = idx;\n"
                code += "  out_cnt += 1;\n"
                code += "}\n"
                code += "}\n"
                self.job._fn(code)

        def emit_count_topk(k_count_kernel, row_base, row_c1_stride_bytes):
            self.job._fn("lo_key = 0u; hi_key = 0xFFFFFFFFu;\n")
            with self.job._for(iter_idx, 0, iter_idx < count_iters, 1):
                self.job._fn("mid_key = lo_key + ((hi_key - lo_key) >> 1);\n")
                self.job._fn(
                    "threshold_bits = (mid_key & 0x80000000u) ? "
                    "(mid_key & 0x7FFFFFFFu) : (~mid_key);\n"
                )
                self.job._fn(f"reg32({count_param_base}) = threshold_bits;\n")
                self.job._fn(deepcopy(k_count_kernel))
                self.job.scalar_wait(False, [6])
                self.job._fn(f"count_bits = reg32({count_out_base});\n")
                self.job._fn(
                    f"if (count_bits < {k_fp_bits}u) hi_key = mid_key; "
                    "else lo_key = mid_key + 1;\n"
                )

            self.job._fn("threshold_key = (lo_key == 0u) ? 0u : (lo_key - 1u);\n")
            scan_code = self._emit_threshold_scan_code(
                row_base,
                out_val_base,
                out_idx_base,
                k,
                vocab_size,
                row_c1_stride_bytes,
                t_in.ele_bytes,
                "threshold_key",
            )
            self.job._fn(scan_code)

        if use_count_kernel:
            init_ones_code = "{\n"
            init_ones_code += "int j;\n"
            init_ones_code += f"for (j = 0; j < {vocab_size}; ++j) {{\n"
            init_ones_code += f"  reg32({count_ones_base} + j * 4) = 0x3F800000u;\n"
            init_ones_code += "}\n"
            init_ones_code += "}\n"
            self.job._fn(init_ones_code)

        with self.job._initial_for(mb, mb < full_tile_cnt, 1):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < tile_m, 1):
                if use_count_kernel:
                    # Count-kernel path requires contiguous single-row layout in block_0.
                    self.job._fn(deepcopy(k_load_single))
                    self.job.scalar_wait(False, [2])
                    emit_count_topk(k_count_single, row_base_even, c1_stride_bytes_single)
                else:
                    with self.job._if(i & 1 == 0):
                        self.job._fn(deepcopy(k_load_even))
                        self.job.scalar_wait(False, [2])
                        self.job._fn(bucket_code_even)
                        emit_cand_direct()
                    with self.job._else():
                        # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
                        self.job._fn(bucket_code_odd)
                        emit_cand_direct()

            self.job.scalar_set([3])
            self.job._fn(deepcopy(k_store_val))
            self.job._fn(deepcopy(k_store_idx))
            self.job.scalar_wait(False, [5])

        with self.job._if(rem_m != 0):
            self.job._fn("i = 0;\n")
            with self.job._initial_for(i, i < rem_m, 1):
                if use_count_kernel:
                    self.job._fn(deepcopy(k_load_single))
                    self.job.scalar_wait(False, [2])
                    emit_count_topk(k_count_single, row_base_even, c1_stride_bytes_single)
                else:
                    with self.job._if(i & 1 == 0):
                        with self.job._if((rem_m & 1) and (i == rem_m - 1)):
                            self.job._fn(deepcopy(k_load_single))
                            self.job.scalar_wait(False, [2])
                            self.job._fn(bucket_code_single)
                            emit_cand_direct()
                        with self.job._else():
                            self.job._fn(deepcopy(k_load_even))
                            self.job.scalar_wait(False, [2])
                            self.job._fn(bucket_code_even)
                            emit_cand_direct()
                    with self.job._else():
                        # Reuse data loaded by previous even-row load. Avoid duplicated RDMA.
                        self.job._fn(bucket_code_odd)
                        emit_cand_direct()

            self.job.scalar_set([3])
            self.job._fn(deepcopy(k_store_val_rem))
            self.job._fn(deepcopy(k_store_idx_rem))
            self.job.scalar_wait(False, [5])

        self.job.scalar_set(self.sbarrier)
        return self.job
    
