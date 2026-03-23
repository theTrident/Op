from copy import deepcopy
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, NocKind
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.utility import L2, SHType, Var, BufferType
from AGOPS.operator_compiler.kernel import (
    KlRDMA, KlDLT, KlWDMA,
    FilteredReduceSumKernel,
    InverseTransformSampleKernel,
    ReduceMaxKernel,
)

from AGOPS.operator_compiler.task.vector.helper.flash_infer_sampling import FlashInferSampling


class MinPSamplingTask(VecTask):
    """分布式 Min-P 采样算子，基于 FlashInfer 逆变换采样。

    Min-P 过滤策略: 保留所有满足 p_i >= p_base × p_max 的 token,
    然后在剩余 token 中按概率做分类采样。

    算法流程:
      1. ReduceMax: 计算 p_max = max(probs)
      2. 计算阈值: threshold = p_base × p_max, 设置 low = threshold
      3. FilteredReduceSum: s_total = sum(p_i | p_i > low)
      4. 跨 tile 归约: global_s_total
      5. ITS: 在 filtered token 中逆变换采样
      6. 跨 tile 全局解析: 确定全局 token_id
      7. 输出 token_id

    IO:
      输入:
        [0] probs:           (tile, vocab_size_, num_tokens, 16) bf16
        [1] min_p_values:    (tile, num_tokens) fp32
        [2] uniform_samples: (tile, num_tokens, 1) fp32

      输出:
        [0] output:          (tile, num_tokens) int32

    约束: num_tokens 必须是 (DMA_UNITS / K16_BYTES) 的倍数
            即 bf16 为4的倍数, fp32 为2的倍数
    """

    PROBS_CHUNK_SIZE = 256
    GROUP7_TOKENS = L2.L2_GROUP_SIZE // 4

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.tile_num = 0

    def alloc_l2(self):
        """
        L2 Group 分配 (每Core 256KB = 8 Group × 32KB):
        Group 0-1: DLT提取后的单token连续概率数据 (64KB)
        Group 2:   RDMA交织临时缓冲 (32KB)
        Group 3:   空闲 (32KB)
        Group 4:   VE kernel输出 (partial_sum, prefix_sum) (32KB)
        Group 5:   NOC汇聚数据 (global_sum, sampled) (32KB)
        Group 6:   参数区 (low, high, p_base_val, u, s_total) (32KB)
        Group 7:   输出区 (32KB)
        """
        self.probs_area_a = L2.L2_GROUP_SIZE * 0
        self.probs_area_b = L2.L2_GROUP_SIZE * 2
        self.intermediate = L2.L2_GROUP_SIZE * 4
        self.params_area = L2.L2_GROUP_SIZE * 6
        self.output_area = L2.L2_GROUP_SIZE * 7

    def shape_norm(self):
        probs = self.tensor_in_list[0]
        assert len(probs.shape) == 4, '[MinPSampling] probs must be 4D (tile, vocab_size_, num_tokens, 16)'
        self.tile_num = probs.shape[0]
        self.vocab_size_ = probs.shape[1]
        self.num_tokens = probs.shape[2]

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()

        tensor_list = self.tile_parallel()
        t_probs = tensor_list[0]
        t_mp = tensor_list[1]      # (num_tokens,) fp32 min_p_values
        t_u = tensor_list[2]       # (num_tokens, 1) fp32 uniform_samples

        tile_num = self.tile_num
        num_tokens = self.num_tokens
        vocab_size_ = self.vocab_size_
        vocab_total = vocab_size_ * 16 if isinstance(vocab_size_, int) else vocab_size_

        probs_ele_bytes = t_probs.ele_bytes
        K16_BYTES = 16 * probs_ele_bytes
        TOKENS_PER_DMA = L2.DMA_UNITS // K16_BYTES

        if isinstance(vocab_size_, int) and vocab_size_ <= self.PROBS_CHUNK_SIZE:
            CHUNK = vocab_size_
        else:
            CHUNK = self.PROBS_CHUNK_SIZE
            if isinstance(vocab_size_, int):
                assert vocab_size_ % CHUNK == 0, \
                    f'[MinPSampling] vocab_size_({vocab_size_}) must be divisible by CHUNK({CHUNK})'

        abs_base = L2.L2_ABS_ADDR

        # L2中间结果偏移量（复用 Top-K/Top-P 的布局，但不使用 count 字段）
        partial_sum_offset = self.intermediate
        prefix_sum_offset = self.intermediate + 768

        # Group 5: NOC汇聚数据
        gather_base = L2.L2_GROUP_SIZE * 5
        gather_field_stride = tile_num * 128
        assert not isinstance(tile_num, int) or 3 * gather_field_stride <= L2.L2_GROUP_SIZE, \
            f'[MinPSampling] Gather buffer overflow'
        sampled_id_offset = gather_base
        sampled_prob_offset = gather_base + gather_field_stride
        global_sum_offset = gather_base + 2 * gather_field_stride

        # Group 6: 参数区
        low_offset = self.params_area
        high_offset = self.params_area + 256
        pivot1_offset = self.params_area + 512
        pivot2_offset = self.params_area + 768
        s_total_offset = self.params_area + 1024
        accepted_offset = self.params_area + 1280
        mp_val_offset = self.params_area + 4096     # 128B for aligned min_p block
        u_offset = self.params_area + 4224           # 128B for per-token u (只需1个)

        output_offset = self.output_area

        lid = Var('lid', dtype=SHType.int32)
        token_idx = Var('token_idx', dtype=SHType.int32)
        chunk_idx = Var('chunk_idx', dtype=SHType.int32)
        chunk_start = Var('chunk_start', dtype=SHType.int32)
        GROUP7_TOKENS = self.GROUP7_TOKENS

        # ==============================================================
        # RDMA + DLT pipeline 
        # ==============================================================
        token_group_base = (token_idx // TOKENS_PER_DMA) * TOKENS_PER_DMA * K16_BYTES
        chunk_vocab_offset = chunk_idx * CHUNK * num_tokens * K16_BYTES
        rdma_src_addr = t_probs.addr + token_group_base + chunk_vocab_offset

        rdma_src_strides = [
            [1, 1, CHUNK, 1],
            [1, 0, num_tokens // TOKENS_PER_DMA, 0]
        ]
        t_rdma_src = t_probs.clone(
            name='probs_chunk_tcm', shape=(CHUNK * TOKENS_PER_DMA * 16,),
            addr=rdma_src_addr, strides=rdma_src_strides
        )
        t_rdma_dst = t_probs.clone(
            name='probs_chunk_l2', shape=(CHUNK * TOKENS_PER_DMA * 16,),
            loc=BufferType.L2, addr=self.probs_area_b
        )
        k_rdma_probs = KlRDMA('load_probs_chunk')
        k_rdma_probs.construct([deepcopy(t_rdma_src)], [deepcopy(t_rdma_dst)], {})

        token_in_group = token_idx % TOKENS_PER_DMA
        dlt_src_addr = self.probs_area_b + token_in_group * K16_BYTES
        dlt_dst_addr = self.probs_area_a + chunk_idx * CHUNK * K16_BYTES
        k16_dlt_units = K16_BYTES // L2.DLT_UNITS
        dma_dlt_units = L2.DMA_UNITS // L2.DLT_UNITS
        dlt_src_strides = [
            [k16_dlt_units, 1, CHUNK, 1],
            [1, 0, dma_dlt_units, 0]
        ]
        t_dlt_src = t_probs.clone(
            name='probs_extract_src', shape=(CHUNK * 16,),
            loc=BufferType.L2, addr=dlt_src_addr, strides=dlt_src_strides
        )
        t_dlt_dst = t_probs.clone(
            name='probs_extract_dst', shape=(CHUNK * 16,),
            loc=BufferType.L2, addr=dlt_dst_addr, strides=None
        )
        k_dlt_extract = KlDLT('extract_token_probs')
        k_dlt_extract.construct([deepcopy(t_dlt_src)], [deepcopy(t_dlt_dst)], {})

        # ==============================================================
        # Per-token min_p 加载
        # ==============================================================
        mp_align_base = (token_idx // 32) * 32 * 4
        t_mp_src = t_mp.clone(name='mp_aligned_src', shape=(32,), addr=t_mp.addr + mp_align_base)
        t_mp_l2 = t_mp.clone(name='mp_aligned_l2', shape=(32,), loc=BufferType.L2, addr=mp_val_offset)
        k_load_mp = KlRDMA('load_mp_token')
        k_load_mp.construct([deepcopy(t_mp_src)], [deepcopy(t_mp_l2)], {})

        # Per-token u加载: 只需1个fp32随机数, 但最小DMA粒度为128B
        # uniform_samples shape: (num_tokens, 1), 按每token 4字节步进
        u_align_base = (token_idx // 32) * 32 * 4
        t_u_src = t_u.clone(
            name='u_token_src', shape=(32,),
            addr=t_u.addr + u_align_base
        )
        t_u_l2 = t_u.clone(
            name='u_token_l2', shape=(32,),
            loc=BufferType.L2, addr=u_offset
        )
        k_load_u = KlRDMA('load_u_token')
        k_load_u.construct([deepcopy(t_u_src)], [deepcopy(t_u_l2)], {})

        # ==============================================================
        # VE Kernels
        # ==============================================================
        t_low_param = t_probs.clone(
            name='low_param', shape=(16,), dtype=SHType.fp32, loc=BufferType.L2, addr=low_offset
        )
        t_probs_flat = t_probs.clone(
            name='probs_flat', shape=(vocab_total,), loc=BufferType.L2, addr=self.probs_area_a
        )
        t_partial_sum_out = t_probs_flat.clone(
            name='partial_sum', shape=(16,), dtype=SHType.fp32, loc=BufferType.L2, addr=partial_sum_offset
        )
        k_filtered_sum = FilteredReduceSumKernel('filtered_reduce_sum')
        k_filtered_sum.construct(
            [deepcopy(t_probs_flat), deepcopy(t_low_param)],
            [deepcopy(t_partial_sum_out)],
            attrs={'from_l1': True}
        )

        t_prefix_sum_out = t_probs_flat.clone(
            name='prefix_sum', shape=(16,), dtype=SHType.fp32, loc=BufferType.L2, addr=prefix_sum_offset
        )
        k_inv_sample = InverseTransformSampleKernel('inverse_transform_sample')
        k_inv_sample.construct(
            [deepcopy(t_probs_flat), deepcopy(t_low_param)],
            [deepcopy(t_prefix_sum_out)],
            attrs={'from_l1': True}
        )

        t_reduce_max_in = t_probs_flat.clone(
            name='probs_for_max', shape=(1, vocab_total), loc=BufferType.L2, addr=self.probs_area_a
        )
        k_reduce_max, t_local_max = sch.reduce(
            ReduceMaxKernel, [t_reduce_max_in], high_offset, dst_dtype=SHType.fp32
        )

        # ==============================================================
        # NOC kernels
        # ==============================================================
        t_partial_sum_l2 = t_partial_sum_out.clone(addr=partial_sum_offset)
        k_noc_partial_sum, _ = sch.noc_write(
            t_partial_sum_l2, global_sum_offset + lid * 128, NocKind.noc_gather, strides=None
        )
        t_global_sum_l2 = t_partial_sum_out.clone(name='global_sum', addr=s_total_offset, shape=(16,))
        k_bcast_global, _ = sch.noc_write(
            t_global_sum_l2, s_total_offset, NocKind.noc_broadcast, strides=None
        )

        t_sampled_id_l2 = t_probs_flat.clone(
            name='sampled_id', shape=(16,), dtype=SHType.int32, loc=BufferType.L2, addr=sampled_id_offset
        )
        k_noc_sampled, _ = sch.noc_write(
            t_sampled_id_l2, sampled_id_offset + lid * 128, NocKind.noc_gather, strides=None
        )
        t_sampled_prob_l2 = t_probs_flat.clone(
            name='sampled_prob', shape=(16,), dtype=SHType.fp32, loc=BufferType.L2, addr=sampled_prob_offset
        )
        k_noc_sampled_prob, _ = sch.noc_write(
            t_sampled_prob_l2, sampled_prob_offset + lid * 128, NocKind.noc_gather, strides=None
        )
        k_bcast_sampled, _ = sch.noc_write(
            t_sampled_id_l2.clone(addr=sampled_id_offset), sampled_id_offset,
            NocKind.noc_broadcast, strides=None
        )
        k_bcast_sampled_prob, _ = sch.noc_write(
            t_sampled_prob_l2.clone(addr=sampled_prob_offset), sampled_prob_offset,
            NocKind.noc_broadcast, strides=None
        )

        # 初始max同步
        t_local_max_l2 = t_probs_flat.clone(
            name='local_max', shape=(16,), dtype=SHType.fp32, loc=BufferType.L2, addr=high_offset
        )
        k_noc_initial_max, _ = sch.noc_write(
            t_local_max_l2, global_sum_offset + lid * 128, NocKind.noc_gather, strides=None
        )
        k_bcast_initial_max, _ = sch.noc_write(
            t_local_max_l2.clone(addr=high_offset), high_offset, NocKind.noc_broadcast, strides=None
        )

        # 分块存储输出 (batch + tail)
        output_tcm_base = self.tensor_out_list[0].addr
        t_batch_l2 = self.tensor_out_list[0].clone(
            name='batch_output_l2', shape=(GROUP7_TOKENS,), loc=BufferType.L2, addr=output_offset
        )
        t_batch_tcm = self.tensor_out_list[0].clone(
            name='batch_output_tcm', shape=(GROUP7_TOKENS,), loc=BufferType.TCM,
            addr=output_tcm_base + chunk_start * 4
        )
        k_batch_store = KlWDMA('batch_store_output')
        k_batch_store.construct([deepcopy(t_batch_l2)], [deepcopy(t_batch_tcm)], {})

        tail_tokens = num_tokens - chunk_start
        t_tail_l2 = self.tensor_out_list[0].clone(
            name='tail_output_l2', shape=(tail_tokens,), loc=BufferType.L2, addr=output_offset
        )
        t_tail_tcm = self.tensor_out_list[0].clone(
            name='tail_output_tcm', shape=(tail_tokens,), loc=BufferType.TCM,
            addr=output_tcm_base + chunk_start * 4
        )
        k_tail_store = KlWDMA('tail_store_output')
        k_tail_store.construct([deepcopy(t_tail_l2)], [deepcopy(t_tail_tcm)], {})

        # ==============================================================
        # Barrier配置
        # ==============================================================
        k_rdma_probs.set_sbarrier([12])
        k_dlt_extract.set_sbarrier([13])
        k_load_u.set_sbarrier([14])

        k_filtered_sum.set_sbarrier([1])
        k_noc_partial_sum.set_wbarrier([1])
        k_noc_partial_sum.set_sbarrier([2, 11])

        k_inv_sample.set_wbarrier([2])
        k_inv_sample.set_sbarrier([3, 11])

        k_noc_sampled.set_wbarrier([3])
        k_noc_sampled_prob.set_sbarrier([4, 11])

        k_reduce_max.set_sbarrier([1])

        k_batch_store.set_wbarrier([7])
        k_batch_store.set_sbarrier([8])
        k_tail_store.set_wbarrier([7])
        k_tail_store.set_sbarrier([8])

        k_bcast_global.set_sbarrier([2, 8])
        k_bcast_global.set_inter_sbarrier([6])
        k_bcast_sampled_prob.set_sbarrier([4, 10])
        k_bcast_sampled_prob.set_inter_sbarrier([8])

        k_noc_initial_max.set_sbarrier([1])
        k_bcast_initial_max.set_sbarrier([1])

        # ==============================================================
        # RISC-V codegen
        # ==============================================================
        abs_probs = abs_base + self.probs_area_a
        riscv_offsets = {
            'partial_sum': partial_sum_offset,
            'count1': partial_sum_offset,       # 不使用，占位
            'count2': partial_sum_offset,       # 不使用，占位
            'prefix_sum': prefix_sum_offset,
            'sampled_id': sampled_id_offset,
            'sampled_prob': sampled_prob_offset,
            'global_sum': global_sum_offset,
            'global_count1': global_sum_offset,  # 不使用，占位
            'global_count2': global_sum_offset,  # 不使用，占位
            'low': low_offset,
            'high': high_offset,
            'pivot1': pivot1_offset,
            'pivot2': pivot2_offset,
            's_total': s_total_offset,
            'accepted': accepted_offset,
            'k_val': mp_val_offset,
            'u_rounds': u_offset,
            'output': output_offset,
        }
        riscv_api = FlashInferSampling(abs_base, riscv_offsets, vocab_total, abs_probs)

        if 'single_tile' in self.attrs:
            return self._lower_single_tile(locals())

        self.job._fn(FlashInferSampling.software_float_helpers())

        if tile_num > 1:
            self.job.set_inter_barrier_semaphore(6, tile_num - 1)
            self.job.set_inter_barrier_semaphore(8, 1)
            self.job.set_inter_barrier_semaphore(10, 1)
            self.job.set_inter_barrier_semaphore(11, tile_num - 1)
            with self.job._if(lid != 0):
                self.job.set_inter_barrier_semaphore(6, 1)

        num_chunks = vocab_size_ // CHUNK

        # ==============================================================
        # 最外层循环：token分块处理
        # ==============================================================
        with self.job._for(chunk_start, 0, chunk_start < num_tokens, GROUP7_TOKENS):
            with self.job._for(token_idx, chunk_start,
                              (token_idx < num_tokens) & (token_idx < (chunk_start + GROUP7_TOKENS)), 1):

                # --- 加载 per-token 的 min_p 和 u ---
                self.job._fn(k_load_mp)
                self.job._fn(k_load_u)
                self.job.scalar_wait(False, [14])

                # --- 加载 per-token 概率 ---
                with self.job._for(chunk_idx, 0, chunk_idx < num_chunks, 1):
                    self.job._fn(k_rdma_probs)
                    self.job.scalar_wait(False, [12])
                    self.job._fn(k_dlt_extract)
                    self.job.scalar_wait(False, [13])

                # --- 计算 p_max = max(probs) ---
                self.job._fn(k_reduce_max)
                self.job.scalar_wait(False, [1])

                # --- 跨 tile GlobalReduce.max 同步 p_max ---
                if tile_num > 1:
                    with self.job._if(lid != 0):
                        self.job._fn(k_noc_initial_max)
                        self.job.scalar_wait(False, [1])
                        self.job.scalar_set_inter_barrier([6])
                        self.job.scalar_wait(True, [8])

                    with self.job._else():
                        self.job.scalar_wait(True, [6])
                        self.job._fn(riscv_api.copy_reg(high_offset, global_sum_offset))
                        self.job._fn(riscv_api.riscv_reduce_max(global_sum_offset, high_offset, tile_num))
                        self.job._fn(k_bcast_initial_max)
                        self.job.scalar_wait(False, [1])
                        self.job.scalar_set_inter_barrier([8])

                    self.job.set_inter_barrier_semaphore(6, tile_num - 1)
                    self.job.set_inter_barrier_semaphore(8, 1)
                    with self.job._if(lid != 0):
                        self.job.set_inter_barrier_semaphore(6, 1)

                # --- 计算 Min-P 阈值: low = p_base × p_max ---
                self.job._fn(riscv_api.riscv_compute_min_p_threshold(token_idx))

                # --- FilteredReduceSum: s_total = sum(p_i | p_i > low) ---
                self.job._fn(k_filtered_sum)

                # --- 跨 tile 归约 partial_sum ---
                with self.job._if(lid != 0):
                    self.job._fn(k_noc_partial_sum)
                    self.job.scalar_wait(False, [11])
                    self.job.scalar_set_inter_barrier([6])
                    self.job.scalar_wait(True, [8])

                with self.job._else():
                    if tile_num > 1:
                        self.job.scalar_wait(True, [6])
                    self.job.scalar_wait(False, [1])
                    self.job._fn(riscv_api.copy_reg(partial_sum_offset, global_sum_offset))
                    self.job._fn(riscv_api.riscv_reduce_float_sum(
                        global_sum_offset, s_total_offset, tile_num))
                    self.job._fn(k_bcast_global)
                    self.job.scalar_wait(False, [8])
                    if tile_num > 1:
                        self.job.scalar_set_inter_barrier([8])

                # --- ITS 采样 ---
                # u 数据按128B对齐块加载（含32个token的u值），
                # 当前token的u在块内偏移 (token_idx & 31)
                u_idx = f"({token_idx} & 31)"
                self.job._fn(k_inv_sample)
                self.job.scalar_wait(False, [11])
                self.job._fn(riscv_api.riscv_its_local_scan(u_idx))

                # --- 汇聚采样结果到 tile 0 ---
                with self.job._if(lid != 0):
                    self.job._fn(k_noc_sampled)
                    self.job._fn(k_noc_sampled_prob)
                    self.job.scalar_wait(False, [11])
                    self.job.scalar_set_inter_barrier([11])
                    self.job.scalar_wait(True, [10])

                with self.job._else():
                    self.job.scalar_wait(False, [3])
                    if tile_num > 1:
                        self.job.scalar_wait(True, [11])
                    self.job._fn(riscv_api.riscv_its_global_resolve(u_idx, tile_num))
                    self.job._fn(k_bcast_sampled)
                    self.job._fn(k_bcast_sampled_prob)
                    self.job.scalar_wait(False, [10])
                    if tile_num > 1:
                        self.job.scalar_set_inter_barrier([10])

                # 消费 B4 (由 k_noc_sampled_prob/k_bcast_sampled_prob 设置)
                self.job.scalar_wait(False, [4])

                # --- 写出采样结果 ---
                output_token_idx = token_idx % GROUP7_TOKENS
                self.job._fn(riscv_api.riscv_write_output(token_idx, output_token_idx=output_token_idx))

                # 消费远程tile上过期的inter barrier
                with self.job._if(lid != 0):
                    self.job.scalar_wait(True, [6])
                    self.job.scalar_wait(True, [8])

                # 重新初始化 ITS gather/broadcast 的 inter barrier semaphore
                # (bits 10/11 在循环外仅初始化一次，需要每次 token 迭代后重新设置)
                if tile_num > 1:
                    self.job.set_inter_barrier_semaphore(10, 1)
                    self.job.set_inter_barrier_semaphore(11, tile_num - 1)

            # --- 分块存储输出 ---
            self.job.scalar_set([7])
            with self.job._if((chunk_start + GROUP7_TOKENS) <= num_tokens):
                self.job._fn(k_batch_store)
            with self.job._else():
                self.job._fn(k_tail_store)
            self.job.scalar_wait(False, [8])

        if self.sbarrier is not None:
            self.job.scalar_set(self.sbarrier)

        if tile_num > 1:
            self.job.set_inter_barrier_semaphore(6, 1)
            self.job.set_inter_barrier_semaphore(8, 1)

        return self.job

    def _lower_single_tile(self, ctx):
        """单 tile 模式: 无跨 tile 通信，流程大幅简化。"""
        tile_id = self.attrs.get('execute_tile_id', 0)

        token_idx = ctx['token_idx']
        chunk_idx = ctx['chunk_idx']
        chunk_start = ctx['chunk_start']
        num_tokens = ctx['num_tokens']
        vocab_size_ = ctx['vocab_size_']
        CHUNK = ctx['CHUNK']
        GROUP7_TOKENS = ctx['GROUP7_TOKENS']

        partial_sum_offset = ctx['partial_sum_offset']
        s_total_offset = ctx['s_total_offset']

        k_load_mp = ctx['k_load_mp']
        k_load_u = ctx['k_load_u']
        k_rdma_probs = ctx['k_rdma_probs']
        k_dlt_extract = ctx['k_dlt_extract']
        k_reduce_max = ctx['k_reduce_max']
        k_filtered_sum = ctx['k_filtered_sum']
        k_inv_sample = ctx['k_inv_sample']
        k_batch_store = ctx['k_batch_store']
        k_tail_store = ctx['k_tail_store']

        riscv_api = ctx['riscv_api']

        num_chunks = vocab_size_ // CHUNK

        lid = Var("lid", SHType.int32)
        with self.job._if(lid == tile_id):

            self.job._fn(FlashInferSampling.software_float_helpers())

            with self.job._for(chunk_start, 0, chunk_start < num_tokens, GROUP7_TOKENS):
                with self.job._for(token_idx, chunk_start,
                                  (token_idx < num_tokens) & (token_idx < (chunk_start + GROUP7_TOKENS)), 1):

                    # --- 加载 per-token 的 min_p 和 u ---
                    self.job._fn(k_load_mp)
                    self.job._fn(k_load_u)
                    self.job.scalar_wait(False, [14])

                    # --- 加载 per-token 概率 ---
                    with self.job._for(chunk_idx, 0, chunk_idx < num_chunks, 1):
                        self.job._fn(k_rdma_probs)
                        self.job.scalar_wait(False, [12])
                        self.job._fn(k_dlt_extract)
                        self.job.scalar_wait(False, [13])

                    # --- 计算 p_max ---
                    self.job._fn(k_reduce_max)
                    self.job.scalar_wait(False, [1])

                    # --- 计算 Min-P 阈值: low = p_base × p_max ---
                    self.job._fn(riscv_api.riscv_compute_min_p_threshold(token_idx))

                    # --- FilteredReduceSum ---
                    self.job._fn(k_filtered_sum)

                    # --- S_total = partial_sum（单tile无需聚合）---
                    self.job.scalar_wait(False, [1])
                    self.job._fn(riscv_api.copy_reg(partial_sum_offset, s_total_offset))
                    self.job.scalar_set([2])

                    # --- ITS ---
                    self.job._fn(k_inv_sample)
                    self.job.scalar_wait(False, [3])
                    self.job.scalar_wait(False, [11])

                    # --- RISC-V ITS（单tile）---
                    # u 数据按128B对齐块加载，当前token的u在块内偏移 (token_idx & 31)
                    u_idx_st = f"({token_idx} & 31)"
                    self.job._fn(riscv_api.riscv_its_single_tile(u_idx_st))
                    self.job.scalar_set([4])

                    # 消费 B4 (由 ITS 步骤设置，保持barrier平衡)
                    self.job.scalar_wait(False, [4])

                    # --- 写出采样结果 ---
                    output_token_idx = token_idx % GROUP7_TOKENS
                    self.job._fn(riscv_api.riscv_write_output(token_idx, output_token_idx=output_token_idx))

                # --- 分块存储输出 ---
                self.job.scalar_set([7])
                with self.job._if((chunk_start + GROUP7_TOKENS) <= num_tokens):
                    self.job._fn(k_batch_store)
                with self.job._else():
                    self.job._fn(k_tail_store)
                self.job.scalar_wait(False, [8])

            if self.sbarrier is not None:
                self.job.scalar_set(self.sbarrier)

        if self.sbarrier is not None:
            with self.job._else():
                self.job.scalar_set(self.sbarrier)

        return self.job
