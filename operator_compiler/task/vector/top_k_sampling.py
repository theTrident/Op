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


class TopKSamplingTask(VecTask):
    """分布式 Top-K 采样算子，基于 FlashInfer Dual Pivot Rejection Sampling。

    算法流程:
      1. 初始化 low=0, high=global_max(probs)
      2. 每轮迭代:
         a. FilteredReduceSum: 计算 partial_sum = sum(p_i | p_i > low) (每tile)
         b. GlobalReduce: S_total = 所有tile的partial_sum之和
         c. InverseTransformSample: 用随机数u通过CDF采样token j
         d. GlobalReduce: 汇聚各tile的采样结果
         e. 计算 pivot_1 = sampled_prob, pivot_2 = (pivot_1 + high) / 2
         f. FilteredCount: count(p_i > pivot_1) 和 count(p_i > pivot_2) (每tile)
         g. GlobalReduce: global_count_1, global_count_2
         h. DualPivotUpdate: 更新 low/high，检查是否接受
      3. 返回接受的 token_id

    IO:
      输入:
        [0] probs:           (tile, vocab_size_, num_tokens, 16) bf16/fp16
        [1] k:               (tile, num_tokens) int32
        [2] uniform_samples: (tile, num_tokens, max_rounds) fp32

      输出:
        [0] output:          (tile, num_tokens) int32

    约束: num_tokens 必须是 (DMA_UNITS / K16_BYTES) 的倍数
            即 bf16 为4的倍数, fp32 为2的倍数
    """

    PROBS_CHUNK_SIZE = 256  # 每次RDMA加载的vocab块数 (256 * 128B = 32KB)
    GROUP7_TOKENS = L2.L2_GROUP_SIZE // 4  # Group 7最大容纳int32 token数 (32KB/4=8192)

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.tile_num = 0
        self.max_rounds = 32

    def alloc_l2(self):
        """
        L2 Group 分配 (每Core 256KB = 8 Group × 32KB):
        Group 0-1: DLT提取后的单token连续概率数据 (64KB)
        Group 2:   RDMA交织临时缓冲，4-token K16块 (32KB)
        Group 3:   空闲 (32KB)
        Group 4:   VE kernel输出 (partial_sum, counts, prefix_sum) (32KB)
        Group 5:   NOC汇聚数据 (global_sum, global_counts, sampled) (32KB)
        Group 6:   参数区 (low, high, pivot, k_val, u_rounds, S_total) (32KB)
        Group 7:   输出区 (32KB)
        """
        self.probs_area_a = L2.L2_GROUP_SIZE * 0       # Group 0-1: 64KB, DLT后连续概率
        self.probs_area_b = L2.L2_GROUP_SIZE * 2        # Group 2: 32KB, RDMA交织临时
        self.intermediate = L2.L2_GROUP_SIZE * 4         # Group 4: 32KB, VE输出
        self.params_area = L2.L2_GROUP_SIZE * 6          # Group 6: 32KB, 参数区
        self.output_area = L2.L2_GROUP_SIZE * 7          # Group 7: 32KB, 输出区

    def shape_norm(self):
        probs = self.tensor_in_list[0]
        assert len(probs.shape) == 4, '[TopKSampling] probs must be 4D (tile, vocab_size_, num_tokens, 16)'

        self.tile_num = probs.shape[0]
        self.vocab_size_ = probs.shape[1]
        self.num_tokens = probs.shape[2]

        # uniform_samples: (tile, num_tokens, max_rounds) -> per-tile
        u_tensor = self.tensor_in_list[2]
        if len(u_tensor.shape) == 3:
            self.max_rounds = u_tensor.shape[2]

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()

        tensor_list = self.tile_parallel()
        t_probs = tensor_list[0]   # (vocab_size_, num_tokens, 16) per tile
        t_k = tensor_list[1]       # (num_tokens,) per tile
        t_u = tensor_list[2]       # (num_tokens, max_rounds) per tile

        tile_num = self.tile_num
        num_tokens = self.num_tokens
        vocab_size_ = self.vocab_size_
        vocab_total = vocab_size_ * 16 if isinstance(vocab_size_, int) else vocab_size_

        probs_ele_bytes = t_probs.ele_bytes       # 2 for bf16
        K16_BYTES = 16 * probs_ele_bytes           # 32 for bf16
        TOKENS_PER_DMA = L2.DMA_UNITS // K16_BYTES  # 4 for bf16

        # 动态计算CHUNK: 小词汇量时直接使用vocab_size_
        if isinstance(vocab_size_, int) and vocab_size_ <= self.PROBS_CHUNK_SIZE:
            CHUNK = vocab_size_
        else:
            CHUNK = self.PROBS_CHUNK_SIZE
            if isinstance(vocab_size_, int):
                assert vocab_size_ % CHUNK == 0, \
                    f'[TopKSampling] vocab_size_({vocab_size_}) must be divisible by CHUNK({CHUNK})'

        # --- risc-v reg32()访问的L2绝对地址 ---
        abs_base = L2.L2_ABS_ADDR

        # L2中间结果偏移量
        partial_sum_offset = self.intermediate
        count1_offset = self.intermediate + 256       # 64B对齐
        count2_offset = self.intermediate + 512
        prefix_sum_offset = self.intermediate + 768
        # Group 5: NOC汇聚数据（仅NOC/WDMA写入，避免L2 group冲突）
        # 每tile在gather buffer中占128字节（NOC gather步长）。
        # 生命周期不重叠的字段复用同一区域以节省空间。
        # 生命周期分析（每轮）:
        #   Region 0: sampled_id        (Steps 4→8存活，持续到Step 7)
        #   Region 1: sampled_prob (S4) → global_count1 (S7)  (不并发，复用)
        #   Region 2: global_sum  (S2) → global_count2 (S7)   (不并发，复用)
        gather_base = L2.L2_GROUP_SIZE * 5
        gather_field_stride = tile_num * 128
        assert not isinstance(tile_num, int) or 3 * gather_field_stride <= L2.L2_GROUP_SIZE, \
            f'[TopKSampling] Gather buffer overflow: 3*{tile_num}*128={3*gather_field_stride} > {L2.L2_GROUP_SIZE}'
        sampled_id_offset = gather_base                            # region 0
        sampled_prob_offset = gather_base + gather_field_stride    # region 1
        global_count1_offset = gather_base + gather_field_stride   # region 1 (reuse)
        global_sum_offset = gather_base + 2 * gather_field_stride  # region 2
        global_count2_offset = gather_base + 2 * gather_field_stride  # region 2 (reuse)

        # Group 6内参数偏移量 - 每token单值
        low_offset = self.params_area
        high_offset = self.params_area + 256
        pivot1_offset = self.params_area + 512
        pivot2_offset = self.params_area + 768
        s_total_offset = self.params_area + 1024
        accepted_offset = self.params_area + 1280
        k_val_offset = self.params_area + 4096     # 128B for aligned k block
        u_rounds_offset = self.params_area + 4224  # 128B for per-token u rounds

        output_offset = self.output_area

        lid = Var('lid', dtype=SHType.int32)
        round_idx = Var('round_idx', dtype=SHType.int32)
        token_idx = Var('token_idx', dtype=SHType.int32)
        chunk_idx = Var('chunk_idx', dtype=SHType.int32)
        chunk_start = Var('chunk_start', dtype=SHType.int32)
        GROUP7_TOKENS = self.GROUP7_TOKENS

        # ==============================================================
        # 每token概率加载流水线: RDMA + DLT
        # ==============================================================
        # 阶段1: RDMA从TCM加载 连续vocab块间步长 = num_tokens / TOKENS_PER_DMA。
        # 阶段2: DLT从交织L2数据中提取单token的 (CHUNK, 16) 到 Group 0-1

        # RDMA源地址: base + token_group偏移 + chunk_vocab偏移
        token_group_base = (token_idx // TOKENS_PER_DMA) * TOKENS_PER_DMA * K16_BYTES
        chunk_vocab_offset = chunk_idx * CHUNK * num_tokens * K16_BYTES
        rdma_src_addr = t_probs.addr + token_group_base + chunk_vocab_offset

        rdma_src_strides = [
            [1, 1, CHUNK, 1],
            [1, 0, num_tokens // TOKENS_PER_DMA, 0]
        ]

        t_rdma_src = t_probs.clone(
            name='probs_chunk_tcm',
            shape=(CHUNK * TOKENS_PER_DMA * 16,),
            addr=rdma_src_addr,
            strides=rdma_src_strides
        )
        t_rdma_dst = t_probs.clone(
            name='probs_chunk_l2',
            shape=(CHUNK * TOKENS_PER_DMA * 16,),
            loc=BufferType.L2,
            addr=self.probs_area_b
        )
        k_rdma_probs = KlRDMA('load_probs_chunk')
        k_rdma_probs.construct([deepcopy(t_rdma_src)], [deepcopy(t_rdma_dst)], {})

        # DLT: 从交织L2数据中提取单token
        # Source strides: 每块读K16_BYTES/DLT_UNITS, 块间步长DMA_UNITS/DLT_UNITS
        token_in_group = token_idx % TOKENS_PER_DMA
        dlt_src_addr = self.probs_area_b + token_in_group * K16_BYTES
        dlt_dst_addr = self.probs_area_a + chunk_idx * CHUNK * K16_BYTES

        k16_dlt_units = K16_BYTES // L2.DLT_UNITS          # 2 for bf16
        dma_dlt_units = L2.DMA_UNITS // L2.DLT_UNITS       # 8

        dlt_src_strides = [
            [k16_dlt_units, 1, CHUNK, 1],
            [1, 0, dma_dlt_units, 0]
        ]

        t_dlt_src = t_probs.clone(
            name='probs_extract_src',
            shape=(CHUNK * 16,),
            loc=BufferType.L2,
            addr=dlt_src_addr,
            strides=dlt_src_strides
        )
        t_dlt_dst = t_probs.clone(
            name='probs_extract_dst',
            shape=(CHUNK * 16,),
            loc=BufferType.L2,
            addr=dlt_dst_addr,
            strides=None
        )
        k_dlt_extract = KlDLT('extract_token_probs')
        k_dlt_extract.construct([deepcopy(t_dlt_src)], [deepcopy(t_dlt_dst)], {})

        # ==============================================================
        # Per-token k加载: 包含k[token_idx]的128B对齐块
        # ==============================================================
        k_align_base = (token_idx // 32) * 32 * 4  # byte offset, aligned to 128B
        t_k_src = t_k.clone(
            name='k_aligned_src',
            shape=(32,),
            addr=t_k.addr + k_align_base
        )
        t_k_l2 = t_k.clone(
            name='k_aligned_l2',
            shape=(32,),
            loc=BufferType.L2,
            addr=k_val_offset
        )
        k_load_k = KlRDMA('load_k_token')
        k_load_k.construct([deepcopy(t_k_src)], [deepcopy(t_k_l2)], {})

        # ==============================================================
        # Per-token u加载: max_rounds * 4字节 = 128B (max_rounds=32时)
        # ==============================================================
        u_token_bytes = self.max_rounds * t_u.ele_bytes
        t_u_src = t_u.clone(
            name='u_token_src',
            shape=(self.max_rounds,),
            addr=t_u.addr + token_idx * u_token_bytes
        )
        t_u_l2 = t_u.clone(
            name='u_token_l2',
            shape=(self.max_rounds,),
            loc=BufferType.L2,
            addr=u_rounds_offset
        )
        k_load_u = KlRDMA('load_u_token')
        k_load_u.construct([deepcopy(t_u_src)], [deepcopy(t_u_l2)], {})

        # ==============================================================
        # 构建kernel流水线
        # ==============================================================
        # RDMA+DLT流水线完成后, probs_area_a包含连续的 (vocab_size_, 16) 单token数据

        # --- L2参数tensor（动态标量参数）---
        # 这些tensor指向L2 Group 6，risc-v每轮更新其值。
        # VE通过DMA→L1 (from_l1机制) 每轮加载。
        t_low_param = t_probs.clone(
            name='low_param',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=low_offset
        )

        # --- FilteredReduceSum kernel: sum(p_i | p_i > low) ---
        # 条件求和: 对大于low的概率求和
        t_probs_flat = t_probs.clone(
            name='probs_flat',
            shape=(vocab_total,),
            loc=BufferType.L2,
            addr=self.probs_area_a
        )
        t_partial_sum_out = t_probs_flat.clone(
            name='partial_sum',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=partial_sum_offset
        )
        k_filtered_sum = FilteredReduceSumKernel('filtered_reduce_sum')
        k_filtered_sum.construct(
            [deepcopy(t_probs_flat), deepcopy(t_low_param)],
            [deepcopy(t_partial_sum_out)],
            attrs={'from_l1': True}
        )

        # --- FilteredCount tensor（pivot_1）: count(p_i > pivot_1) ---
        # 实际计数由risc-v软件完成
        t_count1_out = t_probs_flat.clone(
            name='count_gt_pivot1',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=count1_offset
        )

        # --- FilteredCount tensor（pivot_2）: count(p_i > pivot_2) ---
        t_count2_out = t_probs_flat.clone(
            name='count_gt_pivot2',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=count2_offset
        )

        # --- 逆变换采样kernel ---
        t_prefix_sum_out = t_probs_flat.clone(
            name='prefix_sum',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=prefix_sum_offset
        )
        k_inv_sample = InverseTransformSampleKernel('inverse_transform_sample')
        k_inv_sample.construct(
            [deepcopy(t_probs_flat), deepcopy(t_low_param)],
            [deepcopy(t_prefix_sum_out)],
            attrs={'from_l1': True}
        )

        # --- ReduceMax: 计算初始全局最大值 ---
        t_reduce_max_in = t_probs_flat.clone(
            name='probs_for_max',
            shape=(vocab_size_, 16),
            loc=BufferType.L2,
            addr=self.probs_area_a
        )
        k_reduce_max, t_local_max = sch.reduce(
            ReduceMaxKernel,
            [t_reduce_max_in],
            high_offset,
            dst_dtype=SHType.fp32
        )

        t_reduce_max_in_fallback = t_probs_flat.clone(
            name='probs_for_max_fallback', shape=(vocab_size_, 16), loc=BufferType.L2, addr=self.probs_area_a
        )
        k_reduce_max_fallback, _ = sch.reduce(
            ReduceMaxKernel, [t_reduce_max_in_fallback], high_offset, dst_dtype=SHType.fp32
        )

        # --- GlobalReduce: noc_write partial_sum到汇聚tile ---
        # 将本地partial_sum写入tile 0用于归约
        t_partial_sum_l2 = t_partial_sum_out.clone(addr=partial_sum_offset)
        k_noc_partial_sum, t_noc_partial_sum = sch.noc_write(
            t_partial_sum_l2,
            global_sum_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )

        # --- 从tile 0广播全局结果到所有tile ---
        t_global_sum_l2 = t_partial_sum_out.clone(
            name='global_sum',
            addr=s_total_offset,
            shape=(16,)
        )
        k_bcast_global, _ = sch.noc_write(
            t_global_sum_l2,
            s_total_offset,
            NocKind.noc_broadcast,
            strides=None
        )

        # --- NOC gather: count汇聚 ---
        t_count1_l2 = t_count1_out.clone(addr=count1_offset)
        k_noc_count1, _ = sch.noc_write(
            t_count1_l2,
            global_count1_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )

        t_count2_l2 = t_count2_out.clone(addr=count2_offset)
        k_noc_count2, _ = sch.noc_write(
            t_count2_l2,
            global_count2_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )

        # --- 广播全局count ---
        t_global_count1_l2 = t_count1_out.clone(
            name='global_count1', addr=global_count1_offset, shape=(16,)
        )
        k_bcast_count1, _ = sch.noc_write(
            t_global_count1_l2,
            global_count1_offset,
            NocKind.noc_broadcast,
            strides=None
        )
        t_global_count2_l2 = t_count2_out.clone(
            name='global_count2', addr=global_count2_offset, shape=(16,)
        )
        k_bcast_count2, _ = sch.noc_write(
            t_global_count2_l2,
            global_count2_offset,
            NocKind.noc_broadcast,
            strides=None
        )

        # --- NOC gather: 采样结果汇聚 ---
        t_sampled_id_l2 = t_probs_flat.clone(
            name='sampled_id',
            shape=(16,),
            dtype=SHType.int32,
            loc=BufferType.L2,
            addr=sampled_id_offset
        )
        k_noc_sampled, _ = sch.noc_write(
            t_sampled_id_l2,
            sampled_id_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )

        t_sampled_prob_l2 = t_probs_flat.clone(
            name='sampled_prob',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=sampled_prob_offset
        )
        k_noc_sampled_prob, _ = sch.noc_write(
            t_sampled_prob_l2,
            sampled_prob_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )

        # 从tile 0广播采样结果
        k_bcast_sampled, _ = sch.noc_write(
            t_sampled_id_l2.clone(addr=sampled_id_offset),
            sampled_id_offset,
            NocKind.noc_broadcast,
            strides=None
        )
        k_bcast_sampled_prob, _ = sch.noc_write(
            t_sampled_prob_l2.clone(addr=sampled_prob_offset),
            sampled_prob_offset,
            NocKind.noc_broadcast,
            strides=None
        )

        # --- 初始max同步: gather本地max到tile 0, 广播全局max ---
        t_local_max_l2 = t_probs_flat.clone(
            name='local_max',
            shape=(16,),
            dtype=SHType.fp32,
            loc=BufferType.L2,
            addr=high_offset
        )
        k_noc_initial_max, _ = sch.noc_write(
            t_local_max_l2,
            global_sum_offset + lid * 128,
            NocKind.noc_gather,
            strides=None
        )
        k_bcast_initial_max, _ = sch.noc_write(
            t_local_max_l2.clone(addr=high_offset),
            high_offset,
            NocKind.noc_broadcast,
            strides=None
        )

        # --- 分块存储输出 (batch + tail) ---
        # batch store: 每次存储GROUP7_TOKENS个int32 (满块)
        output_tcm_base = self.tensor_out_list[0].addr
        t_batch_l2 = self.tensor_out_list[0].clone(
            name='batch_output_l2',
            shape=(GROUP7_TOKENS,),
            loc=BufferType.L2,
            addr=output_offset
        )
        t_batch_tcm = self.tensor_out_list[0].clone(
            name='batch_output_tcm',
            shape=(GROUP7_TOKENS,),
            loc=BufferType.TCM,
            addr=output_tcm_base + chunk_start * 4
        )
        k_batch_store = KlWDMA('batch_store_output')
        k_batch_store.construct([deepcopy(t_batch_l2)], [deepcopy(t_batch_tcm)], {})

        # tail store: 最后一块不足GROUP7_TOKENS的部分 (动态大小)
        tail_tokens = num_tokens - chunk_start
        t_tail_l2 = self.tensor_out_list[0].clone(
            name='tail_output_l2',
            shape=(tail_tokens,),
            loc=BufferType.L2,
            addr=output_offset
        )
        t_tail_tcm = self.tensor_out_list[0].clone(
            name='tail_output_tcm',
            shape=(tail_tokens,),
            loc=BufferType.TCM,
            addr=output_tcm_base + chunk_start * 4
        )
        k_tail_store = KlWDMA('tail_store_output')
        k_tail_store.construct([deepcopy(t_tail_l2)], [deepcopy(t_tail_tcm)], {})

        # ==============================================================
        # Barrier配置
        # ==============================================================
        # Per-token DMA加载: risc-v通过scalar_wait显式等待
        k_rdma_probs.set_sbarrier([12])
        k_dlt_extract.set_sbarrier([13])
        k_load_u.set_sbarrier([14])

        # 轮循环kernel barrier
        k_filtered_sum.set_sbarrier([1])
        k_noc_partial_sum.set_wbarrier([1])
        k_noc_partial_sum.set_sbarrier([2, 11])  # B2 for k_inv_sample wbarrier, B11 for risc-v scalar_wait

        k_inv_sample.set_wbarrier([2])
        k_inv_sample.set_sbarrier([3, 11])

        k_noc_sampled.set_wbarrier([3])          # 链中第一个WDMA: 等B3
        k_noc_sampled_prob.set_sbarrier([4, 11])     # B4给k_count wbarrier, B11给risc-v scalar_wait

        k_noc_count1.set_wbarrier([5])            # 链中第一个WDMA: 等B5
        k_noc_count2.set_sbarrier([6])               # 链中最后WDMA: 设置B6

        # ReduceMax: 计算初始high（probs加载后调度）
        k_reduce_max.set_sbarrier([1])
        k_reduce_max_fallback.set_sbarrier([1])

        # 分块存储barrier（batch和tail共用B8）
        k_batch_store.set_wbarrier([7])
        k_batch_store.set_sbarrier([8])
        k_tail_store.set_wbarrier([7])
        k_tail_store.set_sbarrier([8])

        # 广播barrier
        k_bcast_global.set_sbarrier([2, 8])          # B2: lid==0本地barrier给k_inv_sample
        k_bcast_global.set_inter_sbarrier([6])          #      B8: lid==0的risc-v scalar_wait
        k_bcast_count2.set_sbarrier([9])             # 链中最后WDMA: 设置B9
        k_bcast_count2.set_inter_sbarrier([7])       # 链中最后WDMA: 设置inter B7
        k_bcast_sampled_prob.set_sbarrier([4, 10])    # B4: lid==0本地barrier给k_count
        k_bcast_sampled_prob.set_inter_sbarrier([8])   #      B10: risc-v scalar_wait + inter B11 (Step 4 gather)

        # 初始max同步barrier（无wait_barrier，risc-v处理同步）
        k_noc_initial_max.set_sbarrier([1])       # 复用B1（ReduceMax后空闲）
        k_bcast_initial_max.set_sbarrier([1])     # 复用B1（gather wait后空闲）

        # ==============================================================
        # risc-v代码生成器：注入软件浮点辅助函数 + 构造codegen实例
        # ==============================================================
        abs_probs = abs_base + self.probs_area_a
        riscv_offsets = {
            'partial_sum': partial_sum_offset,
            'count1': count1_offset,
            'count2': count2_offset,
            'prefix_sum': prefix_sum_offset,
            'sampled_id': sampled_id_offset,
            'sampled_prob': sampled_prob_offset,
            'global_sum': global_sum_offset,
            'global_count1': global_count1_offset,
            'global_count2': global_count2_offset,
            'low': low_offset,
            'high': high_offset,
            'pivot1': pivot1_offset,
            'pivot2': pivot2_offset,
            's_total': s_total_offset,
            'accepted': accepted_offset,
            'k_val': k_val_offset,
            'u_rounds': u_rounds_offset,
            'output': output_offset,
        }
        riscv_api = FlashInferSampling(abs_base, riscv_offsets, vocab_total, abs_probs)

        if 'single_tile' in self.attrs:
            return self._lower_single_tile(locals())

        # 嵌套函数: sf_mul, sf_add, sf_div2（放在生成函数体开头）
        self.job._fn(FlashInferSampling.software_float_helpers())

        # 初始化跨tile barrier（仅多tile需要）
        if tile_num > 1:
            # B6, B7: signaled by lid!=0 (tile_num-1 signalers)
            self.job.set_inter_barrier_semaphore(6, tile_num - 1)
            self.job.set_inter_barrier_semaphore(7, tile_num - 1)
            # B8: Step 2 broadcast lid==0→lid!=0 (1 signaler)
            self.job.set_inter_barrier_semaphore(8, 1)
            # B9: Step 7 broadcast lid==0→lid!=0 (1 signaler)
            self.job.set_inter_barrier_semaphore(9, 1)
            # B10: Step 4 broadcast lid==0→lid!=0 (1 signaler)
            self.job.set_inter_barrier_semaphore(10, 1)
            # B11: Step 4 gather lid!=0→lid==0 (tile_num-1 signalers)
            self.job.set_inter_barrier_semaphore(11, tile_num - 1)
            with self.job._if(lid != 0):
                self.job.set_inter_barrier_semaphore(6, 1)
                self.job.set_inter_barrier_semaphore(7, 1)

        num_chunks = vocab_size_ // CHUNK  # 每token的RDMA+DLT迭代次数

        # ==============================================================
        # 最外层循环：token分块处理（确保每块输出 <= Group 7 容量）
        # ==============================================================
        with self.job._for(chunk_start, 0, chunk_start < num_tokens, GROUP7_TOKENS):

            # token内层循环：逐token处理（每块最多GROUP7_TOKENS个token）
            with self.job._for(token_idx, chunk_start,
                              (token_idx < num_tokens) & (token_idx < (chunk_start + GROUP7_TOKENS)), 1):

                # --- 加载per-token的k和u ---
                self.job._fn(k_load_k)
                self.job._fn(k_load_u)
                self.job.scalar_wait(False, [14])

                # --- 加载per-token概率: RDMA + DLT chunk流水线 ---
                with self.job._for(chunk_idx, 0, chunk_idx < num_chunks, 1):
                    self.job._fn(k_rdma_probs)
                    self.job.scalar_wait(False, [12])
                    self.job._fn(k_dlt_extract)
                    self.job.scalar_wait(False, [13])

                # --- 初始化per-token状态 ---
                self.job._fn(riscv_api.init_token_state())

                # --- 计算初始high = max(probs) ---
                self.job._fn(k_reduce_max)
                self.job.scalar_wait(False, [1])

                # --- 跨tile GlobalReduce.max 同步初始high ---
                if tile_num > 1:
                    with self.job._if(lid != 0):
                        self.job._fn(k_noc_initial_max)
                        self.job.scalar_wait(False, [1])
                        self.job.scalar_set_inter_barrier([6])
                        self.job.scalar_wait(True, [8])

                    with self.job._else():
                        self.job.scalar_wait(True, [6])
                        # 拷贝本地max到gather buffer slot 0
                        self.job._fn(riscv_api.copy_reg(high_offset, global_sum_offset))
                        # 跨tile求最大值（正数IEEE754可直接uint32_t比较）
                        self.job._fn(riscv_api.riscv_reduce_max(global_sum_offset, high_offset, tile_num))
                        # 广播全局max到所有tile
                        self.job._fn(k_bcast_initial_max)
                        self.job.scalar_wait(False, [1])
                        self.job.scalar_set_inter_barrier([8])

                    # 重新初始化被initial max同步消耗的inter barrier
                    self.job.set_inter_barrier_semaphore(6, tile_num - 1)
                    self.job.set_inter_barrier_semaphore(8, 1)
                    # 远程tile需要B6=1（非tile_num-1），用于消费过期广播信号
                    with self.job._if(lid != 0):
                        self.job.set_inter_barrier_semaphore(6, 1)

                # ==============================================================
                # 拒绝采样迭代
                # ==============================================================
                with self.job._for(round_idx, 0, round_idx < self.max_rounds, 1):

                    # 检查当前token是否已被接受
                    self.job._fn(riscv_api.check_accepted())

                    # --- Step 1: FilteredReduceSum ---
                    self.job._fn(k_filtered_sum)

                    # --- Step 2: 跨tile归约partial_sum ---
                    with self.job._if(lid != 0):
                        self.job._fn(k_noc_partial_sum)
                        self.job.scalar_wait(False, [11])  # 等B11（非B2，B2留给k_inv_sample wbarrier）
                        self.job.scalar_set_inter_barrier([6])
                        self.job.scalar_wait(True, [8])

                    with self.job._else():
                        if tile_num > 1:
                            self.job.scalar_wait(True, [6])  # 等远程tile gather完成
                        self.job.scalar_wait(False, [1])

                        # tile 0: 拷贝本地partial_sum到gather buffer slot 0
                        self.job._fn(riscv_api.copy_reg(partial_sum_offset, global_sum_offset))

                        # tile 0: 软件浮点累加所有tile的partial_sum
                        self.job._fn(riscv_api.riscv_reduce_float_sum(
                            global_sum_offset, s_total_offset, tile_num))

                        self.job._fn(k_bcast_global)
                        self.job.scalar_wait(False, [8])
                        if tile_num > 1:
                            self.job.scalar_set_inter_barrier([8])  # 通知远程tile

                    # --- Step 3: 逆变换采样 ---
                    self.job._fn(k_inv_sample)
                    self.job.scalar_wait(False, [11])  # 等ITS输出DMA完成

                    # 阈值 = u * prefix_sum（本tile条件求和），使每tile按本地分布比例采样
                    # 结合tile 0的跨tile prefix_sum累加，给出正确的全局ITS
                    self.job._fn(riscv_api.riscv_its_local_scan(round_idx))

                    # --- Step 4: 汇聚采样结果到tile 0 ---
                    with self.job._if(lid != 0):
                        self.job._fn(k_noc_sampled)
                        self.job._fn(k_noc_sampled_prob)
                        self.job.scalar_wait(False, [11])  # 等B11（非B4）
                        self.job.scalar_set_inter_barrier([11])  # 通知inter B11
                        self.job.scalar_wait(True, [10])

                    with self.job._else():
                        self.job.scalar_wait(False, [3])
                        if tile_num > 1:
                            self.job.scalar_wait(True, [11])  # 等inter B11

                        # tile 0: 累加各tile prefix_sum定位采样所在tile
                        self.job._fn(riscv_api.riscv_its_global_resolve(round_idx, tile_num))

                        self.job._fn(k_bcast_sampled)
                        self.job._fn(k_bcast_sampled_prob)
                        self.job.scalar_wait(False, [10])
                        if tile_num > 1:
                            self.job.scalar_set_inter_barrier([10])  # 通知远程tile

                    # 所有tile: 从广播的sampled_prob拷贝pivot_1到本地pivot1_offset
                    self.job._fn(riscv_api.copy_reg(sampled_prob_offset, pivot1_offset))

                    # --- Step 5: 计算 pivot_2 = (pivot_1 + high) / 2 ---
                    self.job._fn(riscv_api.riscv_compute_pivot2())

                    # --- Step 6: risc-v软件计数 count(p > pivot1) 和 count(p > pivot2) ---
                    # VE condition模块无法输出常数1.0，只能risc-v逐元素扫描
                    self.job.scalar_wait(False, [4])  # 消费Step 4的B4
                    self.job._fn(riscv_api.riscv_filtered_count())
                    self.job.scalar_set([5])  # 设置B5（计数数据就绪）

                    # --- Step 7: 跨tile归约count ---
                    with self.job._if(lid != 0):
                        self.job._fn(k_noc_count1)
                        self.job._fn(k_noc_count2)
                        self.job.scalar_wait(False, [6])
                        self.job.scalar_set_inter_barrier([7])
                        self.job.scalar_wait(True, [9])

                    with self.job._else():
                        if tile_num > 1:
                            self.job.scalar_wait(True, [7])  # 等远程tile gather
                        self.job.scalar_wait(False, [5])

                        # tile 0: 拷贝本地count到gather buffer slot 0
                        self.job._fn(riscv_api.copy_two_regs(
                            count1_offset, global_count1_offset,
                            count2_offset, global_count2_offset))

                        # tile 0: 跨tile整数求和归约count
                        self.job._fn(riscv_api.riscv_reduce_int_sum(
                            global_count1_offset, global_count2_offset,
                            global_count1_offset, global_count2_offset, tile_num))

                        self.job._fn(k_bcast_count1)
                        self.job._fn(k_bcast_count2)
                        self.job.scalar_wait(False, [9])
                        if tile_num > 1:
                            self.job.scalar_set_inter_barrier([9])  # 通知远程tile

                    # --- Step 8: 双枢轴更新（参数化采样模式：top_k）---
                    output_token_idx = token_idx % GROUP7_TOKENS
                    self.job._fn(riscv_api.dual_pivot_update(
                        token_idx, mode='top_k', output_token_idx=output_token_idx))

                    # 消费远程tile上过期的inter barrier（每轮sem=1）:
                    #   B6来自k_bcast_global(Step 2), B7来自k_bcast_count2(Step 7),
                    #   B8来自k_bcast_sampled_prob(Step 4)
                    with self.job._if(lid != 0):
                        self.job.scalar_wait(True, [6])  # 消费inter B6
                        self.job.scalar_wait(True, [7])  # 消费inter B7
                        self.job.scalar_wait(True, [8])  # 消费inter B8

                # end round_idx循环

                # --- Fallback: 所有轮次结束仍未接受时，回退到本地argmax ---
                # fall_back_flag = self.job._var_init('fall_back_flag', SHType.int32, 0)
                # self.job._fn(riscv_api.riscv_get_accepted_flag(fall_back_flag.label))
                # with self.job._if(fall_back_flag == 0):
                #     # VE硬件重新计算local max(probs)，RISC-V仅做uint16等值扫描
                #     self.job._fn(k_reduce_max_fallback)
                #     self.job.scalar_wait(False, [1])
                #     output_token_idx = token_idx % GROUP7_TOKENS
                #     self.job._fn(riscv_api.riscv_fallback_argmax(output_token_idx))

            # end token_idx循环

            # --- 分块存储输出: batch或tail ---
            self.job.scalar_set([7])
            with self.job._if((chunk_start + GROUP7_TOKENS) <= num_tokens):
                self.job._fn(k_batch_store)
            with self.job._else():
                self.job._fn(k_tail_store)
            self.job.scalar_wait(False, [8])

        # end chunk_start循环

        # 框架同步：显式设置sbarrier（原由k_store WDMA设置，现改为MCU设置）
        if self.sbarrier is not None:
            self.job.scalar_set(self.sbarrier)

        # 重置跨tile barrier（仅多tile需要）
        if tile_num > 1:
            self.job.set_inter_barrier_semaphore(6, 1)
            self.job.set_inter_barrier_semaphore(7, 1)
            self.job.set_inter_barrier_semaphore(8, 1)

        return self.job

    def _lower_single_tile(self, ctx):
        # 单tile模式
        tile_id = self.attrs.get('execute_tile_id', 0)

        # 从调用者的locals()提取变量
        token_idx = ctx['token_idx']
        round_idx = ctx['round_idx']
        chunk_idx = ctx['chunk_idx']
        chunk_start = ctx['chunk_start']
        num_tokens = ctx['num_tokens']
        vocab_size_ = ctx['vocab_size_']
        CHUNK = ctx['CHUNK']
        GROUP7_TOKENS = ctx['GROUP7_TOKENS']

        # 提取L2偏移量
        partial_sum_offset = ctx['partial_sum_offset']
        count1_offset = ctx['count1_offset']
        count2_offset = ctx['count2_offset']
        s_total_offset = ctx['s_total_offset']
        global_count1_offset = ctx['global_count1_offset']
        global_count2_offset = ctx['global_count2_offset']

        # 提取kernel
        k_load_k = ctx['k_load_k']
        k_load_u = ctx['k_load_u']
        k_rdma_probs = ctx['k_rdma_probs']
        k_dlt_extract = ctx['k_dlt_extract']
        k_reduce_max = ctx['k_reduce_max']
        k_reduce_max_fallback = ctx['k_reduce_max_fallback']
        k_filtered_sum = ctx['k_filtered_sum']
        k_inv_sample = ctx['k_inv_sample']
        k_batch_store = ctx['k_batch_store']
        k_tail_store = ctx['k_tail_store']

        # 提取risc-v代码生成器
        riscv_api = ctx['riscv_api']

        num_chunks = vocab_size_ // CHUNK

        lid = Var("lid", SHType.int32)
        with self.job._if(lid == tile_id):

            # 注入GCC嵌套函数: sf_mul, sf_add, sf_div2
            self.job._fn(FlashInferSampling.software_float_helpers())

            # ==============================================================
            # 单tile计算（无跨tile通信）+ token分块
            # ==============================================================

            with self.job._for(chunk_start, 0, chunk_start < num_tokens, GROUP7_TOKENS):

                # token内层循环：逐token处理（每块最多GROUP7_TOKENS个token）
                with self.job._for(token_idx, chunk_start,
                                  (token_idx < num_tokens) & (token_idx < (chunk_start + GROUP7_TOKENS)), 1):

                    # --- 加载per-token的k和u ---
                    self.job._fn(k_load_k)
                    self.job._fn(k_load_u)
                    self.job.scalar_wait(False, [14])

                    # --- 加载per-token概率: RDMA + DLT chunk流水线 ---
                    with self.job._for(chunk_idx, 0, chunk_idx < num_chunks, 1):
                        self.job._fn(k_rdma_probs)
                        self.job.scalar_wait(False, [12])
                        self.job._fn(k_dlt_extract)
                        self.job.scalar_wait(False, [13])

                    # --- 初始化per-token状态 ---
                    self.job._fn(riscv_api.init_token_state())

                    # --- 计算初始high = 本地max（无需GlobalReduce）---
                    self.job._fn(k_reduce_max)
                    self.job.scalar_wait(False, [1])

                    # ==============================================================
                    # 拒绝采样迭代
                    # ==============================================================
                    with self.job._for(round_idx, 0, round_idx < self.max_rounds, 1):

                        # 检查当前token是否已被接受
                        self.job._fn(riscv_api.check_accepted())

                        # --- Step 1: FilteredReduceSum ---
                        self.job._fn(k_filtered_sum)

                        # --- Step 2: S_total = partial_sum（单tile无需聚合）---
                        self.job.scalar_wait(False, [1])
                        self.job._fn(riscv_api.copy_reg(partial_sum_offset, s_total_offset))
                        self.job.scalar_set([2])  # 设置B2触发k_inv_sample wbarrier

                        # --- Step 3: VE逆变换采样（计算prefix_sum）---
                        self.job._fn(k_inv_sample)
                        self.job.scalar_wait(False, [3])
                        self.job.scalar_wait(False, [11])

                        # --- Step 3+4: risc-v逆变换采样（单tile）---
                        # 单tile: VE只输出tile级prefix_sum总和
                        # risc-v执行元素级采样: threshold = u * s_total，
                        # 扫描filtered概率累加bf16→fp32直到cum > threshold
                        self.job._fn(riscv_api.riscv_its_single_tile(round_idx))
                        self.job.scalar_set([4])  # 设置B4触发计数步骤

                        # --- Step 5: 计算 pivot_2 = (pivot_1 + high) / 2 ---
                        self.job._fn(riscv_api.riscv_compute_pivot2())

                        # --- Step 6: risc-v软件计数 ---
                        self.job.scalar_wait(False, [4])
                        self.job._fn(riscv_api.riscv_filtered_count())
                        self.job.scalar_set([5])

                        # --- Step 7: 直接使用本地count（无需聚合）---
                        self.job.scalar_wait(False, [5])
                        self.job._fn(riscv_api.copy_two_regs(
                            count1_offset, global_count1_offset,
                            count2_offset, global_count2_offset))

                        # --- Step 8: 双枢轴更新（参数化采样模式：top_k）---
                        output_token_idx = token_idx % GROUP7_TOKENS
                        self.job._fn(riscv_api.dual_pivot_update(
                            token_idx, mode='top_k', output_token_idx=output_token_idx))

                    # --- Fallback: 所有轮次结束仍未接受时，回退到本地argmax ---
                    # fall_back_flag = self.job._var_init('fall_back_flag', SHType.int32, 0)
                    # self.job._fn(riscv_api.riscv_get_accepted_flag(fall_back_flag.label))
                    # with self.job._if(fall_back_flag == 0):
                    #     # VE硬件重新计算local max(probs)，RISC-V仅做uint16等值扫描
                    #     self.job._fn(k_reduce_max_fallback)
                    #     self.job.scalar_wait(False, [1])
                    #     output_token_idx = token_idx % GROUP7_TOKENS
                    #     self.job._fn(riscv_api.riscv_fallback_argmax(output_token_idx))

                # --- 分块存储输出: batch或tail ---
                self.job.scalar_set([7])
                with self.job._if((chunk_start + GROUP7_TOKENS) <= num_tokens):
                    self.job._fn(k_batch_store)
                with self.job._else():
                    self.job._fn(k_tail_store)
                self.job.scalar_wait(False, [8])

            # end chunk_start循环

            # 框架同步
            if self.sbarrier is not None:
                self.job.scalar_set(self.sbarrier)

        # 空闲tile: 设置sbarrier用于框架同步
        if self.sbarrier is not None:
            with self.job._else():
                self.job.scalar_set(self.sbarrier)

        return self.job
