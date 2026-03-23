from AGOPS.operator_compiler.base import DLTTask
from AGOPS.utility import SHJob, NodeType, L2, SHType, Var, Expr, BufferType, SHTensor
from AGOPS.utility.hardware_info import TCMRegion, Region2ScalarOffset
from AGOPS.operator_compiler.task.dlt.schedule import BufManager
from AGOPS.operator_compiler.kernel import KlRDMA, KlDLT, KlWDMA


class LmSliceTask(DLTTask):
    """ LmSlice: Slice hidden_states by logits_indices for lm_head GEMM

    Input:
        hidden_states  : (tile, k', token_len, k16)  - full hidden states in TCM
        logits_indices : (tile, batch_size)           - uint16 token indices in TCM
    Output:
        output         : (tile, k', slice_token_len, k16) - sliced hidden states in TCM
        where slice_token_len = batch_size

    Strategy (tri-path based on M size):
        Runtime M check:
          - M * k_total <= L2 input limit (192KB): use DLT gather (single-shot, fastest)
          - M <= L2 per-layer limit (6144): use batched k' DLT gather (RISC-V loop over k')
          - M > 6144: use per-token RDMA copy (RISC-V loop over N, supports 128K+ tokens)

    Constraints:
        - k' ∈ {1, 2, 4, align(8)} - static value
        - k16 = 16 - static value
        - token_len (M): dynamic Var
        - batch_size (N): dynamic Var, must be <= 256 (DLT LUT limit)
        - logits_indices dtype: uint16
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.node_type      = NodeType.LmSlice
        self.init_context()
        self.ele_bytes      = self.tensor_in_list[0].ele_bytes
        self.ctx.limit      = 1 * L2.L2_GROUP_SIZE

    def lower(self):
        ele_bytes = self.ele_bytes

        # --- Input shapes ---
        tile_num, k_, token_len, k16 = self.tensor_in_list[0].shape
        _, batch_size = self.tensor_in_list[1].shape

        # --- Static dimensions validation ---
        assert isinstance(k_, int), f"k' must be static, got {type(k_)}"
        assert isinstance(k16, int) and k16 == 16, f"k16 must be 16, got {k16}"
        assert k_ in [1, 2, 4] or k_ % 8 == 0, f"k' must be 1/2/4/align(8), got {k_}"

        # --- Static dimensions ---
        k_total = k_ * k16 * ele_bytes       # bytes per token (static)

        # --- Tensor references ---
        in_tensor = self.tensor_in_list[0]      # hidden_states (tile, k', M, k16) TCM
        ids_tensor = self.tensor_in_list[1]     # logits_indices (tile, N) TCM, uint16
        out_tensor = self.tensor_out_list[0]    # output (tile, k', N, k16) TCM

        # --- Build job ---
        job = SHJob()
        self.ctx.tmp_space_l = BufManager(self.ctx.limit).alloc_space_seq(8)

        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)

        job.scalar_wait(False, self.wbarrier)

        # groups 0-5 = 192KB for input data
        # groups 6-7 = 64KB for output (must not overlap with input during DLT)
        l2_input_limit = 6 * L2.L2_GROUP_SIZE  # 192KB
        k_block_bytes = k16 * ele_bytes  # 32 bytes per k' layer per token

        # Thresholds:
        # - m_threshold_full: max M for full DLT gather (all k' layers at once)
        # - m_threshold_layer: max M for single k' layer (192KB / 32 = 6144)
        m_threshold_full = l2_input_limit // k_total  # e.g., 192KB / 512 = 384 for k_=16
        m_threshold_layer = l2_input_limit // k_block_bytes  # 192KB / 32 = 6144

        # Path selection at runtime:
        # - Path 1: M <= m_threshold_full → DLT gather (single-shot, fastest)
        # - Path 2: M <= m_threshold_layer → batched k' DLT gather
        # - Path 3: M > m_threshold_layer → per-token RDMA copy (supports 128K+)
        with job._if(token_len <= m_threshold_full):
            self._emit_dlt_gather(job, in_tensor, ids_tensor, out_tensor,
                                   tile_num, k_, token_len, batch_size, k16)
        with job._else():
            with job._if(token_len <= m_threshold_layer):
                self._emit_batched_k_gather(job, in_tensor, ids_tensor, out_tensor,
                                             tile_num, k_, token_len, batch_size, k16, k_total)
            with job._else():
                self._emit_per_token_copy(job, in_tensor, ids_tensor, out_tensor,
                                           tile_num, k_, token_len, batch_size, k16, k_total)

        return job
    
    def _emit_dlt_gather(self, job, in_tensor, ids_tensor, out_tensor,
                          tile_num, k_, token_len, batch_size, k16):
        """
        Path 1: DLT gather (M * k_total <= 192KB).
        pipeline: RDMA ids → DLT lut → RDMA data → DLT gather → WDMA
        """
        # --- Per-tile shapes ---
        tile_num_val = ids_tensor.tile_map.tile_num if ids_tensor.tile_map else tile_num
        per_tile_ids_shape = (tile_num // tile_num_val, batch_size)
        per_tile_in_shape = (tile_num // tile_num_val, k_, token_len, k16)
        per_tile_out_shape = (tile_num // tile_num_val, k_, batch_size, k16)

        # Step 1: RDMA load indices from TCM → L2
        ids_tcm = ids_tensor.clone(name='ids_1tile_tcm', shape=per_tile_ids_shape)
        ids_l2 = ids_tcm.clone(
            name='ids_l2', addr=self.ctx.tmp_space_l[0].addr,
            loc=BufferType.L2, strides=None,
        )
        rdma_ids = KlRDMA('lm_slice_rdma_ids')
        rdma_ids.construct([ids_tcm], [ids_l2], {})
        rdma_ids.set_sbarrier([0])
        job._fn(rdma_ids)

        # Step 2: DLT fill_lut from L2 → DLT internal LUT
        ids_lut = ids_l2.clone(name='ids_lut', addr=0, loc=0, strides=None)
        dlt_lut = KlDLT('lm_slice_fill_lut')
        dlt_lut.construct([ids_l2], [ids_lut], {'dlt_mode': 'lut'})
        dlt_lut.set_wbarrier([0])
        dlt_lut.set_sbarrier([1])
        job._fn(dlt_lut)

        # Step 3: RDMA load hidden_states from TCM → L2
        data_tcm = in_tensor.clone(name='data_1tile_tcm', shape=per_tile_in_shape)
        data_l2 = data_tcm.clone(
            name='data_l2', addr=self.ctx.tmp_space_l[0].addr,
            loc=BufferType.L2, strides=None,
        )
        rdma_data = KlRDMA('lm_slice_rdma_data')
        rdma_data.construct([data_tcm], [data_l2], {})
        rdma_data.set_wbarrier([1])
        rdma_data.set_sbarrier([2])
        job._fn(rdma_data)

        # Step 4: DLT gather from L2 → L2
        gather_src = data_l2.clone(name='gather_src', shape=per_tile_out_shape, strides=None)
        gather_dst = gather_src.clone(
            name='gather_dst', addr=self.ctx.tmp_space_l[6].addr,
            loc=BufferType.L2, strides=None,
        )
        dlt_gather = KlDLT('lm_slice_dlt_gather')
        dlt_gather.construct([gather_src], [gather_dst], {'dlt_mode': 'gather', 'axis': 2})
        dlt_gather.ishape = per_tile_in_shape
        dlt_gather.set_wbarrier([2])
        dlt_gather.set_sbarrier([3])
        job._fn(dlt_gather)

        # Step 5: WDMA store from L2 → TCM
        wdma_src = gather_dst.clone(name='wdma_src', shape=per_tile_out_shape)
        wdma_dst = out_tensor.clone(name='wdma_dst', shape=per_tile_out_shape)
        wdma_out = KlWDMA('lm_slice_wdma')
        wdma_out.construct([wdma_src], [wdma_dst], {})
        wdma_out.set_wbarrier([3])
        wdma_out.set_sbarrier(self.sbarrier)
        job._fn(wdma_out)

    def _emit_batched_k_gather(self, job, in_tensor, ids_tensor, out_tensor,
                                tile_num, k_, token_len, batch_size, k16, k_total):
        """
        Path 2: Batched k' DLT gather for medium M scenarios (M <= 6144).
        
        RISC-V loop over k' dimension, each iteration does a DLT gather on one k' layer:
        - Per k' layer input: M * k16 * ele_bytes (e.g., 1024 * 32 = 32KB)
        - Per k' layer output: N * k16 * ele_bytes (e.g., 4 * 32 = 128B)
        """
        tile_num_val = ids_tensor.tile_map.tile_num if ids_tensor.tile_map else tile_num
        per_tile_factor = tile_num // tile_num_val
        ele_bytes = self.ele_bytes

        # Block size per k' layer
        k_block_bytes = k16 * ele_bytes  # 32 bytes

        # Strides for k' dimension (in bytes)
        in_k_stride = token_len * k_block_bytes   # M * 32
        out_k_stride = batch_size * k_block_bytes  # N * 32

        # Per k' layer shapes
        per_k_in_shape = (per_tile_factor, token_len, k16)   # (1, M, 16)
        per_k_out_shape = (per_tile_factor, batch_size, k16)  # (1, N, 16)
        per_tile_ids_shape = (per_tile_factor, batch_size)    # (1, N)

        # L2 addresses
        l2_ids_addr = self.ctx.tmp_space_l[0].addr
        l2_data_addr = self.ctx.tmp_space_l[0].addr + 512  # After ids (256 * 2 bytes max)
        l2_out_addr = self.ctx.tmp_space_l[6].addr  # Output in group 6

        # Step 1: RDMA load indices from TCM → L2 (once)
        ids_tcm = ids_tensor.clone(name='ids_tcm', shape=per_tile_ids_shape)
        ids_l2 = ids_tcm.clone(
            name='ids_l2', addr=l2_ids_addr,
            loc=BufferType.L2, strides=None,
        )
        rdma_ids = KlRDMA('lm_slice_rdma_ids')
        rdma_ids.construct([ids_tcm], [ids_l2], {})
        rdma_ids.set_sbarrier([0])
        job._fn(rdma_ids)

        # Step 2: DLT fill_lut (once)
        ids_lut = ids_l2.clone(name='ids_lut', addr=0, loc=0, strides=None)
        dlt_lut = KlDLT('lm_slice_fill_lut')
        dlt_lut.construct([ids_l2], [ids_lut], {'dlt_mode': 'lut'})
        dlt_lut.set_wbarrier([0])
        dlt_lut.set_sbarrier([1])
        job._fn(dlt_lut)

        # RISC-V loop over k' dimension
        j = Var("j", dtype=SHType.int32)
        with job._for(j, 0, j < k_, 1):
            # Step 3: RDMA load k'=j layer data from TCM → L2
            # Source: in_tensor.addr + j * in_k_stride
            src_addr = in_tensor.addr + j * in_k_stride
            data_tcm = in_tensor.clone(
                name='data_tcm',
                addr=src_addr,
                shape=per_k_in_shape,
            )
            data_l2 = data_tcm.clone(
                name='data_l2',
                addr=l2_data_addr,
                loc=BufferType.L2,
                strides=None,
            )
            rdma_data = KlRDMA('lm_slice_rdma_k')
            rdma_data.construct([data_tcm], [data_l2], {})
            rdma_data.set_wbarrier([1])
            rdma_data.set_sbarrier([2])
            job._fn(rdma_data)

            # Step 4: DLT gather from L2 → L2
            # Input shape for gather: (per_tile_factor, M, k16)
            # Output shape: (per_tile_factor, N, k16)
            gather_src = data_l2.clone(
                name='gather_src',
                shape=per_k_out_shape,
                strides=None,
            )
            gather_dst = gather_src.clone(
                name='gather_dst',
                addr=l2_out_addr,
                loc=BufferType.L2,
                strides=None,
            )
            dlt_gather = KlDLT('lm_slice_dlt_gather_k')
            dlt_gather.construct([gather_src], [gather_dst], {'dlt_mode': 'gather', 'axis': 1})
            dlt_gather.ishape = per_k_in_shape
            dlt_gather.set_wbarrier([2])
            dlt_gather.set_sbarrier([3])
            job._fn(dlt_gather)

            # Step 5: WDMA store k'=j layer from L2 → TCM
            # Dest: out_tensor.addr + j * out_k_stride
            dst_addr = out_tensor.addr + j * out_k_stride
            wdma_src = gather_dst.clone(name='wdma_src', shape=per_k_out_shape)
            wdma_dst = out_tensor.clone(
                name='wdma_dst',
                addr=dst_addr,
                shape=per_k_out_shape,
            )
            wdma_out = KlWDMA('lm_slice_wdma_k')
            wdma_out.construct([wdma_src], [wdma_dst], {})
            wdma_out.set_wbarrier([3])
            wdma_out.set_sbarrier([1])
            job._fn(wdma_out)

        job.scalar_wait(False, [1])
        job.scalar_set(self.sbarrier)

    def _emit_per_token_copy(self, job, in_tensor, ids_tensor, out_tensor,
                              tile_num, k_, token_len, batch_size, k16, k_total):
        """
        Path 3: Per-token copy for very large M (M > 6144, supports 128K+).
        For each k' layer, iterate over N output tokens:
        """
        tile_num_val = ids_tensor.tile_map.tile_num if ids_tensor.tile_map else tile_num
        per_tile_factor = tile_num // tile_num_val
        ele_bytes = self.ele_bytes

        # Block size
        k_block_bytes = k16 * ele_bytes  # 32 bytes per k' layer per token

        # Strides for k' dimension (in bytes)
        in_k_stride = token_len * k_block_bytes   # M * 32
        out_k_stride = batch_size * k_block_bytes  # N * 32

        # Scalar offset for TCM index access
        scalar_offset = Region2ScalarOffset.get(ids_tensor.tcm_region, 'Scalar_RW_Online_Offset')

        # L2 addresses
        l2_tmp_addr = self.ctx.tmp_space_l[0].addr      # For 128B block reads
        l2_out_addr = self.ctx.tmp_space_l[6].addr      # For output accumulation

        # RISC-V loop over k' layers
        j = Var("j", dtype=SHType.int32)
        job.scalar_set([3])
        with job._for(j, 0, j < k_, 1):
            job.scalar_wait(False, [3])
            # Base address for this k' layer in input
            # in_base = in_tensor.addr + j * in_k_stride (128B aligned since in_k_stride = M*32)
            in_base = in_tensor.addr + j * in_k_stride

            # Output buffer position for this k' layer
            l2_k_out_addr = l2_out_addr  # Reuse same buffer for each k' layer

            # RISC-V loop over N output tokens
            i = Var("i", dtype=SHType.int32)
            job.scalar_set([2])
            with job._for(i, 0, i < batch_size, 1):
                # Read uint16 index from packed TCM data
                job._fn(f"int32_t idx_raw = reg32({hex(ids_tensor.addr)} + (i >> 1) * 4 + {scalar_offset});\n")
                job._fn(f"int32_t idx = (i & 1) ? ((idx_raw >> 16) & 0xFFFF) : (idx_raw & 0xFFFF);\n")
                idx = Var("idx", dtype=SHType.int32)

                # Calculate byte offset: idx * 32
                byte_offset = idx * k_block_bytes

                # Aligned offset (round down to 128B): (idx * 32) & ~0x7F
                # In C: aligned_offset = (idx * 32) & ~0x7F = (idx & ~3) * 32
                job._fn(f"int32_t aligned_idx = idx & ~3;\n")  # idx rounded down to multiple of 4
                aligned_idx = Var("aligned_idx", dtype=SHType.int32)

                # Intra-block offset: (idx & 3) * 32, will be 0, 32, 64, or 96
                job._fn(f"int32_t intra_offset = (idx & 3) * 32;\n")
                intra_offset = Var("intra_offset", dtype=SHType.int32)

                # RDMA: read 128B aligned block from TCM to L2
                # Source: in_base + aligned_idx * 32
                rdma_src_addr = in_base + aligned_idx * k_block_bytes
                rdma_shape = (per_tile_factor, L2.DMA_UNITS)  # 128B

                rdma_src = in_tensor.clone(
                    name='block_src',
                    addr=rdma_src_addr,
                    shape=rdma_shape,
                )
                rdma_dst = rdma_src.clone(
                    name='block_l2',
                    addr=l2_tmp_addr,
                    loc=BufferType.L2,
                    strides=None,
                )
                rdma_block = KlRDMA('lm_slice_rdma_block')
                rdma_block.construct([rdma_src], [rdma_dst], {})
                rdma_block.set_wbarrier([2])
                rdma_block.set_sbarrier([1])
                job._fn(rdma_block)

                # DLT: copy 32B from l2_tmp_addr + intra_offset to l2_k_out_addr + i*32
                # Use simple DLT copy (not gather, just remap for offset handling)
                dlt_src_addr = l2_tmp_addr + intra_offset
                dlt_dst_addr = l2_k_out_addr + i * k_block_bytes
                dlt_shape = (per_tile_factor, k16)  # (1, 16) = 32B for bf16

                dlt_src = SHTensor(
                    in_tensor.dtype, dlt_src_addr, BufferType.L2,
                    dlt_shape, None, 'dlt_src'
                )
                dlt_dst = SHTensor(
                    in_tensor.dtype, dlt_dst_addr, BufferType.L2,
                    dlt_shape, None, 'dlt_dst'
                )
                dlt_copy = KlDLT('lm_slice_dlt_copy')
                dlt_copy.construct([dlt_src], [dlt_dst], {})  # Default mode: simple L2-to-L2 transfer
                dlt_copy.set_wbarrier([1])
                dlt_copy.set_sbarrier([2])
                job._fn(dlt_copy)

            # After N tokens collected in L2, WDMA write to output TCM
            # Output: out_tensor.addr + j * out_k_stride
            job.scalar_wait(False, [2])
            dst_addr = out_tensor.addr + j * out_k_stride
            wdma_shape = (per_tile_factor, batch_size, k16)  # (1, N, 16)

            wdma_src = SHTensor(
                in_tensor.dtype, l2_k_out_addr, BufferType.L2,
                wdma_shape, None, 'wdma_src'
            )
            wdma_dst = out_tensor.clone(
                name='wdma_dst',
                addr=dst_addr,
                shape=wdma_shape,
            )
            wdma_out = KlWDMA('lm_slice_wdma_k')
            wdma_out.construct([wdma_src], [wdma_dst], {})
            wdma_out.set_sbarrier([3])
            job._fn(wdma_out)

        job.scalar_wait(False, [3])
        job.scalar_set(self.sbarrier)
