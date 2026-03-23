"""
Variable Length Prefill GQA Round Scheduler.

This module provides the VarLenPrefillGQARoundScheduler class for variable length
multi-head attention prefill stage with GQA Round NOC polling (only K/V need NOC polling).
"""

from AGOPS.utility import Var, SHJob, SHType, ParallelDataMap, L2, TernaryOp
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_scheduler import VarLenPrefillScheduler


class VarLenPrefillGQARoundScheduler(VarLenPrefillScheduler):
    """
    Scheduler for PD Fused GQA Round Prefill stage.
    
    Handles prefill attention when only K/V require NOC polling (round).
    Q heads per tile >= 1, but K/V heads per tile < 1.
    
    Key differences from VarLenPrefillGQAAllRoundScheduler:
    - No Q NOC polling (Q is directly loaded and used)
    - No mv_feature kernel (no Q data rearrangement needed)
    - No Output NOC polling (output stays on the same tile as Q)
    
    Uses Ping-Pong buffer strategy for K/V NOC transfer.
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize PD GQA Round Prefill Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: Number of K/V NOC round times (single int, not list)
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times)
        self.kv_round_times = round_times  # K and V have the same round_times

    # ==================== NOC Kernel Creation Methods ====================
    
    def create_noc_k_kn(self, loc_map, kv_len, idx):
        """
        Create NOC K kernel for K data polling.
        
        This kernel transfers K data to the next tile in the ring.
        Uses addr_id 8 (set by _group_init).
        
        Args:
            loc_map: Location map containing noc_k_i and noc_k_o address arrays
            kv_len: KV sequence length
            idx: Round index for address selection
        
        Returns:
            NOC K kernel
        """
        k_ref = self.i_list[1]
        
        # Get addresses from loc_map using idx
        src_addr = loc_map['noc_k_i'][idx]
        dst_addr = loc_map['noc_k_o'][idx]
        
        # Calculate per-tile head dimension for K (heads[1] * head_dim)
        k_head = self.qkv_pertile_heads[1]
        pertile_head_dim = int(k_head * self.head_dim)
        
        # K tensor shape: (kv_len // 16, pertile_head_dim // 16, 16, 16)
        var = kv_len
        src_shape = (var // 16, pertile_head_dim // self.c16, self.c16, self.c16)
        
        # Strides: [[CORE_NUM, len1, 1, 1], [core_strides, 1, 0, 0]]
        co_unit = kv_len // 16
        len1 = co_unit * pertile_head_dim // 16
        core_strides = L2.L2_SIZE // L2.DMA_UNITS
        strides = [[L2.CORE_NUM, len1, 1, 1], [core_strides, 1, 0, 0]]
    
        data_map = self._create_data_map(core_idx=2)
        src_tensor = self.lm.gen_l2_tensor(k_ref, 'noc_k_src', src_addr, src_shape, data_map, strides=strides)
        dst_tensor = self.lm.gen_noc_tensor(k_ref, 'noc_k_dst', dst_addr, src_shape, data_map, strides=strides)
        
        noc_k_kn = self.kp.gen_kernel('WDMA', [src_tensor, dst_tensor], name='noc_k')
        # addr_id 8 is set by _group_init for K/V round ring
        self.ka.set_addr_id(noc_k_kn, 8)
        return noc_k_kn

    def create_noc_v_kn(self, loc_map, kv_len, idx):
        """
        Create NOC V kernel for V data polling.
        
        This kernel transfers V data to the next tile in the ring.
        Uses addr_id 8 (same as K, set by _group_init).
        
        Args:
            loc_map: Location map containing noc_v_i and noc_v_o address arrays
            kv_len: KV sequence length
            idx: Round index for address selection
        
        Returns:
            NOC V kernel
        """
        v_ref = self.i_list[2]
        
        # Get addresses from loc_map using idx
        src_addr = loc_map['noc_v_i'][idx]
        dst_addr = loc_map['noc_v_o'][idx]
        
        # Calculate per-tile head dimension for V (heads[2] * head_dim)
        v_head = self.qkv_pertile_heads[2]
        pertile_head_dim = int(v_head * self.head_dim)
        
        # V tensor shape: (pertile_head_dim // 16, kv_len // 16, 16, 16)
        var = kv_len
        src_shape = (pertile_head_dim // self.c16, var // 16, self.c16, self.c16)
        
        # Strides: [[CORE_NUM, len1, 1, 1], [core_strides, 1, 0, 0]]
        co_unit = kv_len // 16
        len1 = co_unit * pertile_head_dim // 16
        core_strides = L2.L2_SIZE // L2.DMA_UNITS
        strides = [[L2.CORE_NUM, len1, 1, 1], [core_strides, 1, 0, 0]]
        
        data_map = self._create_data_map(core_idx=2)
        src_tensor = self.lm.gen_l2_tensor(v_ref, 'noc_v_src', src_addr, src_shape, data_map, strides=strides)
        dst_tensor = self.lm.gen_noc_tensor(v_ref, 'noc_v_dst', dst_addr, src_shape, data_map, strides=strides)
        
        noc_v_kn = self.kp.gen_kernel('WDMA', [src_tensor, dst_tensor], name='noc_v')
        self.ka.set_addr_id(noc_v_kn, 8)
        return noc_v_kn

    def create_add_score_kn(self, src_a_addr, src_b_addr, dst_addr, seq_length, kv_len, cores=L2.CORE_NUM, is_last_round=False):
        """
        Create Add kernel for score accumulation.
        
        score_new = score_old + partial_score
        
        Args:
            src_a_addr: First input address (accumulated score)
            src_b_addr: Second input address (partial score from new MM1)
            dst_addr: Output address (new accumulated score)
            seq_length: Q sequence length
            kv_len: KV sequence length
            cores: Number of cores to use
            is_last_round: If True, output FP16; otherwise FP32
        
        Returns:
            Add kernel for score accumulation
        """
        q_ref = self.i_list[0]
        
        # Shape: (kv_len // 16, seq_length, 16)
        shape = (kv_len // 16, seq_length, 16)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
        else:
            data_map = self._create_data_map(core_idx=1)
        
        # Input tensors are FP32
        src_a = self.lm.gen_l2_tensor(q_ref, 'add_src_a', src_a_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        src_b = self.lm.gen_l2_tensor(q_ref, 'add_src_b', src_b_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        # Output tensor: FP16 if last round, FP32 otherwise
        if is_last_round:
            dst = self.lm.gen_l2_tensor(q_ref, 'add_dst', dst_addr, shape, data_map, strides=None)
        else:
            dst = self.lm.gen_l2_tensor(q_ref, 'add_dst', dst_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        add_kn = self.kp.gen_kernel('Add', [src_a, src_b, dst], name='add_score', cores=cores)
        return add_kn

    def create_mm1_kn(self, m, k, n, f_addr, w_addr, o_addr, round_idx=0, cores=L2.CORE_NUM, output_fp32=True):
        """
        Create matmul1 kernel for Q @ K^T with optional FP32 output.
        
        Override parent method to support FP32 output dtype for GQARound mode.
        
        Args:
            m: M dimension (seq_len of Q)
            k: K dimension (head_dim)
            n: N dimension (seq_len of K)
            f_addr: Feature address (Q tensor L2 address)
            w_addr: Weight address (K tensor L2 address)
            o_addr: Output address (score tensor L2 address)
            round_idx: Current round index (for address offset calculation)
            cores: Number of cores to use
            output_fp32: If True, output dtype is fp32, otherwise use default (fp16)
        
        Returns:
            Gemm kernel for matmul1
        """
        # Get reference tensors
        q_ref = self.i_list[0]
        k_ref = self.i_list[1]
        
        # Create feature tensor (Q): shape (k // 16, m, 16), on L2, core_map axis = 1
        f_shape = (k // 16, m, 16)
        if isinstance(m, int) and m == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
        else:
            data_map = self._create_data_map(core_idx=1)
        f_offset = round_idx * m * k * q_ref.ele_bytes // cores
        l2_f = self.lm.gen_l2_tensor(q_ref, 'mm1_f', f_addr + f_offset, f_shape, data_map, strides=None)
        
        # Create weight tensor (K): shape (n // 16, k // 16, 16, 16), on L2
        w_shape = (n // 16, k // 16, 16, 16)
        l2_w = self.lm.gen_l2_tensor(k_ref, 'mm1_w', w_addr, w_shape, data_map, strides=None)
        
        # Create output tensor (score): shape (n // 16, m, 16), on L2
        # Output dtype: fp32 if output_fp32=True, otherwise use default
        o_shape = (n // 16, m, 16)
        if output_fp32:
            l2_o = self.lm.gen_l2_tensor(q_ref, 'mm1_o', o_addr, o_shape, data_map, strides=None, dtype=SHType.fp32)
        else:
            l2_o = self.lm.gen_l2_tensor(q_ref, 'mm1_o', o_addr, o_shape, data_map, strides=None)
        
        # Generate Gemm kernel
        mm1_kn = self.kp.gen_kernel('Gemm', [l2_f, l2_w, l2_o], name='mm1', cores=cores)
        
        # Set matmul attributes (transB=True for K^T)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        return mm1_kn

    # ==================== GQARound Tiny Forward ====================
    
    def tiny_forward_gqaround(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill kernels for GQA Round TINY mode.
        
        Flow (simplified compared to AllRound):
        1. Load Q from TCM to L2 (NO Q NOC polling)
        2. Load K index and K cache
        3. MM1: Q @ K^T
        4. K NOC polling + Add score (kv_round_times rounds)
        5. Load mask and Softmax
        6. Load V index and V cache
        7. MM2: softmax(score) @ V
        8. V NOC polling + MM2 accumulation (kv_round_times rounds)
        9. Store output (NO Output NOC polling)
        
        Args:
            loc_map: Memory location map from allocator
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing GQARound prefill kernels
        """
        job = SHJob()
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        
        # Calculate K and V head dimensions (K/V pertile_head < 1)
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        
        # Calculate base addresses
        head_no = Var("head_no", dtype=SHType.int32)
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # Initialize K/V group communication ring
        # Only _group_init needed (NO _re_group for Q)
        job._group_init(self.kv_round_times + 1)
        
        # Set initial barrier
        job.scalar_set([14])
        
        # Check if cur_q_len_sum is aligned to 4
        with job._if(cur_q_len_sum % 4 == 0):
            # Calculate aligned kv_len and kv_blocks
            kv_len = ((cur_kv_valid_len + 15) // 16 * 16)
            kv_blocks = ((cur_kv_valid_len + 15) // 16)
            local_seq_len = 64  # Fixed block size for TINY mode
            
            # Main loop over Q blocks
            i = Var('i', dtype=SHType.int32)
            job._var_init(i, SHType.int32, 0)
            with job._initial_for(i, i < cur_q_valid_len // local_seq_len, 1):
                
                # ========== Phase 1: Load Q (NO NOC polling) ==========
                load_q_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(load_q_kn, [0], [14])
                job._fn(load_q_kn)
                
                # ========== Phase 2: Load K and MM1 with K NOC Polling ==========
                # Load K index
                load_k_idx_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_kn, [1], [])
                job._fn(load_k_idx_kn)
                
                # Load K cache
                load_k_cache_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_kn, [2], [1])
                job._fn(load_k_cache_kn)
                
                # First MM1: Q @ K^T → partial_score
                mm1_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                )
                self.kp.set_barrier(mm1_kn, [3], [0, 2], [0], [], addr_id=9)
                job._fn(mm1_kn)
                
                # K NOC polling: kv_round_times rounds
                job.set_scalar_addr_id(9)
                k_current_barrier = 3
                
                for r in range(self.kv_round_times):
                    # Calculate dynamic barriers
                    noc_k_wait_barrier = k_current_barrier
                    noc_k_set_barrier = (k_current_barrier + 1) % 13
                    mm1_round_set_barrier = (k_current_barrier + 2) % 13
                    add_score_set_barrier = (k_current_barrier + 3) % 13
                    
                    # NOC K transfer
                    noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_k_kn)
                    
                    # MM1 with received K data
                    # Inter-tile wait [(2 * r + 1) % 13] waits for noc_k (addr_id=8) to complete
                    weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                    ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                    
                    mm1_round_kn = self.create_mm1_kn(
                        m=local_seq_len,
                        k=k_head_dim,
                        n=kv_len,
                        f_addr=loc_map['Q_addr'],
                        w_addr=weight_addr,
                        o_addr=ofeature_addr,
                        round_idx=r + 1
                    )
                    self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier],
                                       [], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm1_round_kn)
             
                    # Add score accumulation
                    add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                    add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                    add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                    
                    is_last_round = (r == self.kv_round_times - 1)
                    add_score_kn = self.create_add_score_kn(
                        src_a_addr=add_a,
                        src_b_addr=add_b,
                        dst_addr=add_c,
                        seq_length=local_seq_len,
                        kv_len=kv_len,
                        is_last_round=is_last_round
                    )
                    self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                                       [(2 * (r + 1)) % 13], [], addr_id=9)
                    job._fn(add_score_kn)
                    
                    k_current_barrier = add_score_set_barrier
                
                # Wait for last K NOC polling
                k_end_inter = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
                job.scalar_wait(True, [k_end_inter])
    
                # ========== Phase 3: Mask and Softmax ==========
                gen_mask_barrier = (k_current_barrier + 1) % 13
                softmax_barrier = (k_current_barrier + 2) % 13
                
                # For chunk prefill, prefix_len = kv_len - q_len
                prefix_len = cur_kv_valid_len - cur_q_valid_len
                gen_mask_kn = self.create_gen_mask_kn(
                    mask_addr=loc_map.get('mask_addr', 0),
                    kv_len=kv_len,
                    block_idx=i,
                    local_seq_len=local_seq_len,
                    core_ids=range(L2.CORE_NUM),
                    prefix_len=prefix_len
                )
                self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier], [k_current_barrier])
                job._fn(gen_mask_kn)
                
                # Softmax
                softmax_src = loc_map.get('softmax_src', loc_map.get('ofeature_mm_1', 0))
                softmax_dst = loc_map.get('softmax_dst', 0)
                softmax_kn = self.create_softmax_kn(
                    softmax_src if not isinstance(softmax_src, list) else softmax_src,
                    loc_map['mask_addr'],
                    softmax_dst,
                    local_seq_len,
                    kv_len
                )
                self.kp.set_barrier(softmax_kn, [softmax_barrier], [gen_mask_barrier])
                job._fn(softmax_kn)
             
                # ========== Phase 4: Load V and MM2 with V NOC Polling ==========
                load_v_idx_barrier = (softmax_barrier + 1) % 13
                load_v_cache_barrier = (softmax_barrier + 2) % 13
                mm2_first_barrier = (softmax_barrier + 3) % 13
                
                # Load V index
                load_v_idx_kn = self.create_load_v_idx_kn(
                    tcm_addr=v_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_idx_kn, [load_v_idx_barrier], [])
                job._fn(load_v_idx_kn)
                
                # Load V cache
                load_v_cache_kn = self.create_load_v_cache_kn(
                    l2_addr=loc_map['V_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_cache_kn, [load_v_cache_barrier], [load_v_idx_barrier, softmax_barrier])
                job._fn(load_v_cache_kn)
                
                # First MM2 (NO V NOC polling for debug)
                mm2_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=v_head_dim,
                    f_addr=softmax_dst,
                    w_addr=loc_map['V_addr'],
                    o_addr=loc_map.get('ofeature_mm_2', 0)
                )
                self.kp.set_barrier(mm2_kn, [mm2_first_barrier], [load_v_cache_barrier], [0], [], addr_id=9)
                job._fn(mm2_kn)
                
                # # V NOC polling - COMMENTED FOR DEBUG
                v_current_barrier = mm2_first_barrier
                for r in range(self.kv_round_times):
                    noc_v_wait_barrier = v_current_barrier
                    noc_v_set_barrier = (v_current_barrier + 1) % 13
                    mm2_round_set_barrier = (v_current_barrier + 2) % 13
                    
                    # NOC V transfer
                    noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_v_kn)
                  
                    # MM2 with received V data (accumulative)
                    weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                    
                    mm2_round_kn = self.create_mm2_kn(
                        m=local_seq_len,
                        k=kv_len,
                        n=v_head_dim,
                        f_addr=softmax_dst,
                        w_addr=weight_v_addr,
                        o_addr=loc_map.get('ofeature_mm_2', 0),
                        round_idx=r + 1
                    )
                    self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                                       [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm2_round_kn)
                    
                    v_current_barrier = mm2_round_set_barrier
                
                # Wait for last V NOC polling inter barrier
                v_end_inter = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
                job.scalar_wait(True, [v_end_inter])
                
                # ========== Phase 5: Store Output (NO Output NOC polling) ==========
                store_output_kn = self.create_store_output_kn(
                    tcm_addr=o_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(store_output_kn, [14], [v_current_barrier])
                job._fn(store_output_kn)
            
            # Handle remain block (if cur_q_valid_len % local_seq_len != 0)
            full_blocks = cur_q_valid_len // local_seq_len
            with job._if(cur_q_valid_len % local_seq_len != 0):
                remain_offset = full_blocks * local_seq_len
                
                # Load Q with mode=False for remain
                load_q_remain_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    mode=False
                )
                self.kp.set_barrier(load_q_remain_kn, [0], [14])
                job._fn(load_q_remain_kn)
                
                # Load K index
                load_k_idx_remain_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_remain_kn, [1], [])
                job._fn(load_k_idx_remain_kn)
                
                # Load K cache
                load_k_cache_remain_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_remain_kn, [2], [1])
                job._fn(load_k_cache_remain_kn)
                
                # First MM1
                mm1_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
                    round_idx=0
                )
                self.kp.set_barrier(mm1_kn, [3], [0, 2], [0], [], addr_id=9)
                job._fn(mm1_kn)
                
                # K NOC polling
                job.set_scalar_addr_id(9)
                k_current_barrier_r = 3
                
                for r in range(self.kv_round_times):
                    noc_k_wait_barrier = k_current_barrier_r
                    noc_k_set_barrier = (k_current_barrier_r + 1) % 13
                    mm1_round_set_barrier = (k_current_barrier_r + 2) % 13
                    add_score_set_barrier = (k_current_barrier_r + 3) % 13
                    
                    noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_k_kn)
                    
                    # MM1 with received K data (same as main loop)
                    weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                    ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                    
                    mm1_round_kn = self.create_mm1_kn(
                        m=local_seq_len,
                        k=k_head_dim,
                        n=kv_len,
                        f_addr=loc_map['Q_addr'],
                        w_addr=weight_addr,
                        o_addr=ofeature_addr,
                        round_idx=r + 1
                    )
                    # Inter-tile wait [(2 * r + 1) % 13] waits for noc_k (addr_id=8) to complete
                    self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier],
                                       [], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm1_round_kn)
                    
                    add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                    add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                    add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                    
                    is_last_round = (r == self.kv_round_times - 1)
                    add_score_kn = self.create_add_score_kn(
                        src_a_addr=add_a,
                        src_b_addr=add_b,
                        dst_addr=add_c,
                        seq_length=local_seq_len,
                        kv_len=kv_len,
                        is_last_round=is_last_round
                    )
                    self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                                       [(2 * (r + 1)) % 13], [], addr_id=9)
                    job._fn(add_score_kn)
                    
                    k_current_barrier_r = add_score_set_barrier
                
                k_end_inter_r = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
                job.scalar_wait(True, [k_end_inter_r])
                
                # Mask and Softmax
                gen_mask_barrier_r = (k_current_barrier_r + 1) % 13
                softmax_barrier_r = (k_current_barrier_r + 2) % 13
                
                # For chunk prefill, prefix_len = kv_len - q_len
                prefix_len = cur_kv_valid_len - cur_q_valid_len
                gen_mask_kn = self.create_gen_mask_kn(
                    mask_addr=loc_map.get('mask_addr', 0),
                    kv_len=kv_len,
                    block_idx=full_blocks,
                    local_seq_len=local_seq_len,
                    core_ids=range(L2.CORE_NUM),
                    mode=False,
                    prefix_len=prefix_len
                )
                self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier_r], [k_current_barrier_r])
                job._fn(gen_mask_kn)
                
                softmax_src = loc_map.get('softmax_src', loc_map.get('ofeature_mm_1', 0))
                softmax_dst = loc_map.get('softmax_dst', 0)
                softmax_kn = self.create_softmax_kn(
                    softmax_src if not isinstance(softmax_src, list) else softmax_src,
                    loc_map['mask_addr'],
                    softmax_dst,
                    local_seq_len,
                    kv_len
                )
                self.kp.set_barrier(softmax_kn, [softmax_barrier_r], [gen_mask_barrier_r])
                job._fn(softmax_kn)
                
                # Load V
                load_v_idx_barrier_r = (softmax_barrier_r + 1) % 13
                load_v_cache_barrier_r = (softmax_barrier_r + 2) % 13
                mm2_first_barrier_r = (softmax_barrier_r + 3) % 13
                
                load_v_idx_kn = self.create_load_v_idx_kn(
                    tcm_addr=v_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_idx_kn, [load_v_idx_barrier_r], [])
                job._fn(load_v_idx_kn)
                
                load_v_cache_kn = self.create_load_v_cache_kn(
                    l2_addr=loc_map['V_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_cache_kn, [load_v_cache_barrier_r], [load_v_idx_barrier_r, softmax_barrier_r])
                job._fn(load_v_cache_kn)
                
                # First MM2 (sets inter-tile barrier [0] for V NOC polling)
                mm2_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=v_head_dim,
                    f_addr=softmax_dst,
                    w_addr=loc_map['V_addr'],
                    o_addr=loc_map.get('ofeature_mm_2', 0),
                    round_idx=0
                )
                self.kp.set_barrier(mm2_kn, [mm2_first_barrier_r], [load_v_cache_barrier_r], [0], [], addr_id=9)
                job._fn(mm2_kn)
                
                # V NOC polling
                v_current_barrier_r = mm2_first_barrier_r
                for r in range(self.kv_round_times):
                    noc_v_wait_barrier = v_current_barrier_r
                    noc_v_set_barrier = (v_current_barrier_r + 1) % 13
                    mm2_round_set_barrier = (v_current_barrier_r + 2) % 13
                    
                    noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_v_kn)
                    
                    # MM2 with received V data (same as main loop)
                    weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                    
                    mm2_round_kn = self.create_mm2_kn(
                        m=local_seq_len,
                        k=kv_len,
                        n=v_head_dim,
                        f_addr=softmax_dst,
                        w_addr=weight_v_addr,
                        o_addr=loc_map.get('ofeature_mm_2', 0),
                        round_idx=r + 1
                    )
                    # Inter-tile wait [(2 * r + 1) % 13] waits for noc_v (addr_id=8) to complete
                    self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                                       [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm2_round_kn)
                    
                    v_current_barrier_r = mm2_round_set_barrier
                
                v_end_inter_r = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
                job.scalar_wait(True, [v_end_inter_r])
                
                # Read-before-write for remain
                preload_addr = loc_map['Q_addr']
                load_output_barrier = (v_current_barrier_r + 1) % 13
                dlt_merge_barrier = (v_current_barrier_r + 2) % 13
                
                load_output_remain_kn = self.create_load_output_for_remain_kn(
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(load_output_remain_kn, [load_output_barrier], [v_current_barrier_r])
                job._fn(load_output_remain_kn)
                
                actual_remain = cur_q_valid_len - remain_offset
                core_id = actual_remain // 16
                core_remain_len = actual_remain % 16
                dlt_move_barrier = (v_current_barrier_r + 3) % 13
                
                with job._if(core_id == 0):
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=0
                        )
                        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [load_output_barrier])
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [load_output_barrier])
                        job.scalar_set([dlt_merge_barrier])
                
                with job._elif(core_id == 1):
                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=1
                        )
                        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [dlt_move_barrier])
                        job.scalar_set([dlt_merge_barrier])
                
                with job._elif(core_id == 2):
                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0, 1]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=2
                        )
                        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [dlt_move_barrier])
                        job.scalar_set([dlt_merge_barrier])
                
                with job._elif(core_id == 3):
                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0, 1, 2]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=3
                        )
                        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [dlt_move_barrier])
                        job.scalar_set([dlt_merge_barrier])
                
                # Store Output
                store_output_kn = self.create_store_output_kn(
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len,
                    mode=False
                )
                self.kp.set_barrier(store_output_kn, [14], [dlt_merge_barrier])
                job._fn(store_output_kn)
            
            job.scalar_wait(False, [14])
        
        with job._else():
            # Handle unaligned case: cur_q_len_sum % 4 != 0
            job._job(self.tiny_forward_gqaround_unaligned(job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
        
        return job

    def tiny_forward_gqaround_unaligned(self, job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Handle unaligned case for GQARound (cur_q_len_sum % 4 != 0).
        Similar to parent's tiny_forward_unaligned but with K/V NOC polling.
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        kv_len = (cur_kv_valid_len + 15) // 16 * 16
        kv_blocks = (cur_kv_valid_len + 15) // 16
        
        job._group_init(self.kv_round_times + 1)
        
        # Process first unaligned 4-element block with K/V NOC polling
        offset = cur_q_len_sum % 4
        actual_remain = TernaryOp(cur_q_valid_len, 4 - offset, '<', cur_q_valid_len, 4 - offset)
        
        # ========== Phase 1: Load Q and K for first 4-element block ==========
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=4
        )
        self.kp.set_barrier(load_q_kn, [0], [14])
        job._fn(load_q_kn)
        
        # Load K
        load_k_idx_kn = self.create_load_k_idx_kn(
            tcm_addr=k_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_idx_kn, [1], [])
        job._fn(load_k_idx_kn)
        
        load_k_cache_kn = self.create_load_k_cache_kn(
            l2_addr=loc_map['K_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        job._fn(load_k_cache_kn)
        
        # ========== Phase 2: First MM1 with K NOC Polling (single core) ==========
        mm1_kn = self.create_mm1_kn(
            m=4,
            k=k_head_dim,
            n=kv_len,
            f_addr=loc_map['Q_addr'],
            w_addr=loc_map['K_addr'],
            o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
            round_idx=0,
            cores=1
        )
        self.kp.set_barrier(mm1_kn, [3], [0, 2], [0], [], addr_id=9)
        job._fn(mm1_kn)
        
        # K NOC polling loop for first block
        job.set_scalar_addr_id(9)
        k_current_barrier_0 = 3
        
        for r in range(self.kv_round_times):
            noc_k_wait_barrier = k_current_barrier_0
            noc_k_set_barrier = (k_current_barrier_0 + 1) % 13
            mm1_round_set_barrier = (k_current_barrier_0 + 2) % 13
            add_score_set_barrier = (k_current_barrier_0 + 3) % 13
            
            # NOC K transfer
            noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            job._fn(noc_k_kn)
            
            # MM1 with received K data (single core)
            weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
            
            mm1_round_kn = self.create_mm1_kn(
                m=4,
                k=k_head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=weight_addr,
                o_addr=ofeature_addr,
                round_idx=r + 1,
                cores=1
            )
            self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier],
                               [], [(2 * r + 1) % 13], addr_id=9)
            job._fn(mm1_round_kn)
            
            # Add score for accumulation
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
            
            is_last_round = (r == self.kv_round_times - 1)
            add_score_kn = self.create_add_score_kn(
                src_a_addr=add_a,
                src_b_addr=add_b,
                dst_addr=add_c,
                seq_length=4,
                kv_len=kv_len,
                is_last_round=is_last_round,
                cores=1
            )
            self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                               [(2 * (r + 1)) % 13], [], addr_id=9)
            job._fn(add_score_kn)
            
            k_current_barrier_0 = add_score_set_barrier
        
        # Wait for last K NOC polling inter barrier
        k_end_inter_0 = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
        job.scalar_wait(True, [k_end_inter_0])
        
        # ========== Phase 3: Mask and Softmax for first block ==========
        gen_mask_barrier_0 = (k_current_barrier_0 + 1) % 13
        softmax_barrier_0 = (k_current_barrier_0 + 2) % 13
        
        # Calculate mask address with offset for unaligned first block
        mask_addr_with_offset = loc_map['mask_addr'] + offset * ((cur_kv_valid_len + 63) // 64 * 64) * 2
        
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        gen_mask_kn = self.create_gen_mask_kn(
            mask_addr=mask_addr_with_offset,
            kv_len=kv_len,
            block_idx=0,
            local_seq_len=4,
            core_ids=range(1),
            prefix_len=prefix_len
        )
        self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier_0], [k_current_barrier_0])
        job._fn(gen_mask_kn)

        softmax_src = loc_map.get('softmax_src', 0) if isinstance(loc_map.get('softmax_src'), list) else loc_map.get('softmax_src', 0)
        softmax_kn = self.create_softmax_kn(
            softmax_src if not isinstance(softmax_src, list) else softmax_src,
            loc_map['mask_addr'],  # Fixed: use same mask address as gen_mask_kn
            loc_map['softmax_dst'],
            4,
            kv_len,
            cores=1
        )
        self.kp.set_barrier(softmax_kn, [softmax_barrier_0], [gen_mask_barrier_0])
        job._fn(softmax_kn)

        # ========== Phase 4: Load V and MM2 with V NOC Polling for first block ==========
        load_v_idx_barrier_0 = (softmax_barrier_0 + 1) % 13
        load_v_cache_barrier_0 = (softmax_barrier_0 + 2) % 13
        mm2_first_barrier_0 = (softmax_barrier_0 + 3) % 13
        
        # Load V index
        load_v_idx_kn = self.create_load_v_idx_kn(
            tcm_addr=v_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_idx_kn, [load_v_idx_barrier_0], [])
        job._fn(load_v_idx_kn)
        
        # Load V cache
        load_v_cache_kn = self.create_load_v_cache_kn(
            l2_addr=loc_map['V_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_cache_kn, [load_v_cache_barrier_0], [load_v_idx_barrier_0, softmax_barrier_0])
        job._fn(load_v_cache_kn)
        
        # First MM2 (single core)
        mm2_kn = self.create_mm2_kn(
            m=4,
            k=kv_len,
            n=v_head_dim,
            f_addr=loc_map['softmax_dst'],
            w_addr=loc_map['V_addr'],
            o_addr=loc_map.get('ofeature_mm_2', 0),
            cores=1
        )
        self.kp.set_barrier(mm2_kn, [mm2_first_barrier_0], [load_v_cache_barrier_0], [0], [], addr_id=9)
        job._fn(mm2_kn)
        
        # V NOC polling loop for first block
        v_current_barrier_0 = mm2_first_barrier_0
        for r in range(self.kv_round_times):
            noc_v_wait_barrier = v_current_barrier_0
            noc_v_set_barrier = (v_current_barrier_0 + 1) % 13
            mm2_round_set_barrier = (v_current_barrier_0 + 2) % 13
            
            # NOC V transfer
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            job._fn(noc_v_kn)
            
            # MM2 with received V data (single core, accumulative)
            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            
            mm2_round_kn = self.create_mm2_kn(
                m=4,
                k=kv_len,
                n=v_head_dim,
                f_addr=loc_map['softmax_dst'],
                w_addr=weight_v_addr,
                o_addr=loc_map.get('ofeature_mm_2', 0),
                round_idx=r + 1,
                cores=1
            )
            self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
            job._fn(mm2_round_kn)
            
            v_current_barrier_0 = mm2_round_set_barrier
        
        # Wait for last V NOC polling inter barrier
        v_end_inter_0 = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
        job.scalar_wait(True, [v_end_inter_0])
        
        # ========== Phase 5: Read-before-write and Store for first block ==========
        preload_addr = loc_map['Q_addr']
        load_output_barrier_0 = (v_current_barrier_0 + 1) % 13
        dlt_merge_barrier_0 = (v_current_barrier_0 + 2) % 13
        
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4
        )
        self.kp.set_barrier(load_output_remain_kn, [load_output_barrier_0], [v_current_barrier_0])
        job._fn(load_output_remain_kn)
        
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map.get('ofeature_mm_2', 0),
            dst_addr=preload_addr,
            core_remain_len=actual_remain,
            core_id=0,
            src_offset=offset,
            dst_offset=offset
        )
        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_0], [load_output_barrier_0])
        job._fn(dlt_merge_kn)
 
        store_output_kn = self.create_store_output_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4,
            mode=False
        )
        self.kp.set_barrier(store_output_kn, [14], [dlt_merge_barrier_0])
        job._fn(store_output_kn)
        
        # Process remaining 64-element blocks with full K/V NOC polling
        remaining_len = cur_q_valid_len - actual_remain
        new_q_base = q_base_addr + 4 * 16 * q_ele_bytes
        new_o_base = o_base_addr + 4 * 16 * q_ele_bytes
        local_seq_len = 64
        
        i = Var('i', dtype=SHType.int32)
        job._var_init(i, SHType.int32, 0)
        with job._initial_for(i, i < remaining_len // local_seq_len, 1):
            # Similar to main loop in tiny_forward_gqaround
            # Load Q (wait for previous iteration's store_output to complete)
            load_q_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_q_kn, [0], [14])
            job._fn(load_q_kn)
            
            # Load K
            load_k_idx_kn = self.create_load_k_idx_kn(
                tcm_addr=k_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_idx_kn, [1], [])
            job._fn(load_k_idx_kn)
            
            load_k_cache_kn = self.create_load_k_cache_kn(
                l2_addr=loc_map['K_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_cache_kn, [2], [1])
            job._fn(load_k_cache_kn)
            
            # ========== Phase 2: First MM1 with K NOC Polling ==========
            # First MM1 (sets inter-tile barrier [0] for K NOC polling)
            mm1_kn = self.create_mm1_kn(
                m=local_seq_len,
                k=k_head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
                round_idx=0
            )
            self.kp.set_barrier(mm1_kn, [3], [0, 2], [0], [], addr_id=9)
            job._fn(mm1_kn)
            
            # K NOC polling loop
            job.set_scalar_addr_id(9)
            k_current_barrier = 3
            
            for r in range(self.kv_round_times):
                noc_k_wait_barrier = k_current_barrier
                noc_k_set_barrier = (k_current_barrier + 1) % 13
                mm1_round_set_barrier = (k_current_barrier + 2) % 13
                add_score_set_barrier = (k_current_barrier + 3) % 13
                
                # NOC K transfer
                noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_k_kn)
                
                # MM1 with received K data
                weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                
                mm1_round_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=weight_addr,
                    o_addr=ofeature_addr,
                    round_idx=r + 1
                )
                self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier],
                                   [], [(2 * r + 1) % 13], addr_id=9)
                job._fn(mm1_round_kn)
                
                # Add score for accumulation
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                
                is_last_round = (r == self.kv_round_times - 1)
                add_score_kn = self.create_add_score_kn(
                    src_a_addr=add_a,
                    src_b_addr=add_b,
                    dst_addr=add_c,
                    seq_length=local_seq_len,
                    kv_len=kv_len,
                    is_last_round=is_last_round
                )
                self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                                   [(2 * (r + 1)) % 13], [], addr_id=9)
                job._fn(add_score_kn)
                
                k_current_barrier = add_score_set_barrier
            
            # Wait for last K NOC polling inter barrier
            k_end_inter = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
            job.scalar_wait(True, [k_end_inter])
            
            # ========== Phase 3: Mask and Softmax ==========
            gen_mask_barrier = (k_current_barrier + 1) % 13
            softmax_barrier = (k_current_barrier + 2) % 13
            
            # Generate mask after K NOC polling completes
            # For chunk prefill, prefix_len = kv_len - q_len
            prefix_len = cur_kv_valid_len - cur_q_valid_len
            gen_mask_kn = self.create_gen_mask_kn(
                mask_addr=loc_map.get('mask_addr', 0),
                kv_len=kv_len,
                block_idx=i,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                offset=actual_remain,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier], [k_current_barrier])
            job._fn(gen_mask_kn)
            
            softmax_src = loc_map.get('softmax_src', loc_map.get('ofeature_mm_1', 0))
            softmax_dst = loc_map.get('softmax_dst', 0)
            softmax_kn = self.create_softmax_kn(
                softmax_src if not isinstance(softmax_src, list) else softmax_src,
                loc_map['mask_addr'],
                softmax_dst,
                local_seq_len,
                kv_len
            )
            self.kp.set_barrier(softmax_kn, [softmax_barrier], [gen_mask_barrier])
            job._fn(softmax_kn)
            
            # ========== Phase 4: Load V and MM2 with V NOC Polling ==========
            load_v_idx_barrier = (softmax_barrier + 1) % 13
            load_v_cache_barrier = (softmax_barrier + 2) % 13
            mm2_first_barrier = (softmax_barrier + 3) % 13
            
            # Load V index
            load_v_idx_kn2 = self.create_load_v_idx_kn(
                tcm_addr=v_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_idx_kn2, [load_v_idx_barrier], [])
            job._fn(load_v_idx_kn2)
            
            # Load V cache
            load_v_cache_kn2 = self.create_load_v_cache_kn(
                l2_addr=loc_map['V_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_cache_kn2, [load_v_cache_barrier], [load_v_idx_barrier, softmax_barrier])
            job._fn(load_v_cache_kn2)
            
            # First MM2 (sets inter-tile barrier [0] for V NOC polling)
            mm2_kn = self.create_mm2_kn(
                m=local_seq_len,
                k=kv_len,
                n=v_head_dim,
                f_addr=softmax_dst,
                w_addr=loc_map['V_addr'],
                o_addr=loc_map.get('ofeature_mm_2', 0)
            )
            self.kp.set_barrier(mm2_kn, [mm2_first_barrier], [load_v_cache_barrier], [0], [], addr_id=9)
            job._fn(mm2_kn)
            
            # V NOC polling loop
            v_current_barrier = mm2_first_barrier
            for r in range(self.kv_round_times):
                noc_v_wait_barrier = v_current_barrier
                noc_v_set_barrier = (v_current_barrier + 1) % 13
                mm2_round_set_barrier = (v_current_barrier + 2) % 13
                
                # NOC V transfer
                noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_v_kn)
                
                # MM2 with received V data (accumulative)
                weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                
                mm2_round_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=v_head_dim,
                    f_addr=softmax_dst,
                    w_addr=weight_v_addr,
                    o_addr=loc_map.get('ofeature_mm_2', 0),
                    round_idx=r + 1
                )
                self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                                   [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
                job._fn(mm2_round_kn)
                
                v_current_barrier = mm2_round_set_barrier
            
            # Wait for last V NOC polling inter barrier
            v_end_inter = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
            job.scalar_wait(True, [v_end_inter])
            
            # ========== Phase 5: Store Output ==========
            store_output_kn = self.create_store_output_kn(
                tcm_addr=new_o_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                seq_length=local_seq_len
            )
            self.kp.set_barrier(store_output_kn, [14], [v_current_barrier])
            job._fn(store_output_kn)
            
        # ========== Process remain part (if any) ==========
        # After the main loop, there might be remaining Q elements that don't fill a full 64-element block
        full_blocks = remaining_len // local_seq_len
        remain_len = remaining_len % local_seq_len
        
        with job._if(remain_len != 0):
            remain_offset = full_blocks * local_seq_len
            
            # ========== Phase 1: Load Q and K for remain block ==========
            load_q_remain_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(load_q_remain_kn, [0], [14])
            job._fn(load_q_remain_kn)
            
            # Load K index
            load_k_idx_remain_kn = self.create_load_k_idx_kn(
                tcm_addr=k_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_idx_remain_kn, [1], [])
            job._fn(load_k_idx_remain_kn)
            
            # Load K cache
            load_k_cache_remain_kn = self.create_load_k_cache_kn(
                l2_addr=loc_map['K_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_cache_remain_kn, [2], [1])
            job._fn(load_k_cache_remain_kn)
            
            # ========== Phase 2: First MM1 with K NOC Polling ==========
            mm1_remain_kn = self.create_mm1_kn(
                m=local_seq_len,
                k=k_head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
                round_idx=0
            )
            self.kp.set_barrier(mm1_remain_kn, [3], [0, 2], [0], [], addr_id=9)
            job._fn(mm1_remain_kn)
            
            # K NOC polling loop for remain block
            job.set_scalar_addr_id(9)
            k_current_barrier_r = 3
            
            for r in range(self.kv_round_times):
                noc_k_wait_barrier = k_current_barrier_r
                noc_k_set_barrier = (k_current_barrier_r + 1) % 13
                mm1_round_set_barrier = (k_current_barrier_r + 2) % 13
                add_score_set_barrier = (k_current_barrier_r + 3) % 13
                
                # NOC K transfer
                noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_k_kn)
                
                # MM1 with received K data
                weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                
                mm1_round_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=weight_addr,
                    o_addr=ofeature_addr,
                    round_idx=r + 1
                )
                self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier],
                                   [], [(2 * r + 1) % 13], addr_id=9)
                job._fn(mm1_round_kn)
                
                # Add score for accumulation
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                
                is_last_round = (r == self.kv_round_times - 1)
                add_score_kn = self.create_add_score_kn(
                    src_a_addr=add_a,
                    src_b_addr=add_b,
                    dst_addr=add_c,
                    seq_length=local_seq_len,
                    kv_len=kv_len,
                    is_last_round=is_last_round
                )
                self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                                   [(2 * (r + 1)) % 13], [], addr_id=9)
                job._fn(add_score_kn)
                
                k_current_barrier_r = add_score_set_barrier
            
            # Wait for last K NOC polling inter barrier
            k_end_inter_r = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
            job.scalar_wait(True, [k_end_inter_r])
            
            # ========== Phase 3: Mask and Softmax ==========
            gen_mask_barrier_r = (k_current_barrier_r + 1) % 13
            softmax_barrier_r = (k_current_barrier_r + 2) % 13
            
            # Generate causal mask for remain block
            # For chunk prefill, prefix_len = kv_len - q_len
            prefix_len = cur_kv_valid_len - cur_q_valid_len
            gen_mask_remain_kn = self.create_gen_mask_kn(
                mask_addr=loc_map.get('mask_addr', 0),
                kv_len=kv_len,
                block_idx=full_blocks,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=False,
                offset=actual_remain,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(gen_mask_remain_kn, [gen_mask_barrier_r], [k_current_barrier_r])
            job._fn(gen_mask_remain_kn)
            
            softmax_src = loc_map.get('softmax_src', loc_map.get('ofeature_mm_1', 0))
            softmax_dst = loc_map.get('softmax_dst', 0)
            softmax_remain_kn = self.create_softmax_kn(
                softmax_src if not isinstance(softmax_src, list) else softmax_src,
                loc_map['mask_addr'],
                softmax_dst,
                local_seq_len,
                kv_len
            )
            self.kp.set_barrier(softmax_remain_kn, [softmax_barrier_r], [gen_mask_barrier_r])
            job._fn(softmax_remain_kn)
            
            # ========== Phase 4: Load V and MM2 with V NOC Polling ==========
            load_v_idx_barrier_r = (softmax_barrier_r + 1) % 13
            load_v_cache_barrier_r = (softmax_barrier_r + 2) % 13
            mm2_first_barrier_r = (softmax_barrier_r + 3) % 13
            
            # Load V index
            load_v_idx_remain_kn = self.create_load_v_idx_kn(
                tcm_addr=v_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_idx_remain_kn, [load_v_idx_barrier_r], [])
            job._fn(load_v_idx_remain_kn)
            
            # Load V cache
            load_v_cache_remain_kn = self.create_load_v_cache_kn(
                l2_addr=loc_map['V_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_cache_remain_kn, [load_v_cache_barrier_r], [load_v_idx_barrier_r, softmax_barrier_r])
            job._fn(load_v_cache_remain_kn)
            
            # First MM2 (sets inter-tile barrier [0] for V NOC polling)
            mm2_remain_kn = self.create_mm2_kn(
                m=local_seq_len,
                k=kv_len,
                n=v_head_dim,
                f_addr=softmax_dst,
                w_addr=loc_map['V_addr'],
                o_addr=loc_map.get('ofeature_mm_2', 0)
            )
            self.kp.set_barrier(mm2_remain_kn, [mm2_first_barrier_r], [load_v_cache_barrier_r], [0], [], addr_id=9)
            job._fn(mm2_remain_kn)
            
            # V NOC polling loop for remain block
            v_current_barrier_r = mm2_first_barrier_r
            for r in range(self.kv_round_times):
                noc_v_wait_barrier = v_current_barrier_r
                noc_v_set_barrier = (v_current_barrier_r + 1) % 13
                mm2_round_set_barrier = (v_current_barrier_r + 2) % 13
                
                # NOC V transfer
                noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_v_kn)
                
                # MM2 with received V data (accumulative)
                weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                
                mm2_round_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=v_head_dim,
                    f_addr=softmax_dst,
                    w_addr=weight_v_addr,
                    o_addr=loc_map.get('ofeature_mm_2', 0),
                    round_idx=r + 1
                )
                self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                                   [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
                job._fn(mm2_round_kn)
                
                v_current_barrier_r = mm2_round_set_barrier
            
            # Wait for last V NOC polling inter barrier
            v_end_inter_r = (2 * self.kv_round_times) % 13 if self.kv_round_times > 0 else 0
            job.scalar_wait(True, [v_end_inter_r])
            
            # ========== Phase 5: Read-before-write and DLT merge for remain ==========
            remain_preload_addr = loc_map['Q_addr']
            load_output_barrier_r = (v_current_barrier_r + 1) % 13
            dlt_merge_barrier_r = (v_current_barrier_r + 2) % 13
            
            # Read-before-write: load original output for remain
            load_output_remain_kn2 = self.create_load_output_for_remain_kn(
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=remain_preload_addr,
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_output_remain_kn2, [load_output_barrier_r], [v_current_barrier_r])
            job._fn(load_output_remain_kn2)
            
            # Calculate core_id and core_remain_len for DLT
            core_id = remain_len // 16
            core_remain_len = remain_len % 16
            dlt_move_barrier = (v_current_barrier_r + 3) % 13
            
            # DLT merge logic (similar to tiny_forward)
            with job._if(core_id == 0):
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=0
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [load_output_barrier_r])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [load_output_barrier_r])
                    job.scalar_set([dlt_merge_barrier_r])

            with job._elif(core_id == 1):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier_r])
                job._fn(move_kn)
                
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=1
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier])
                    job.scalar_set([dlt_merge_barrier_r])

            with job._elif(core_id == 2):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0, 1]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier_r])
                job._fn(move_kn)
                
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=2
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier])
                    job.scalar_set([dlt_merge_barrier_r])

            with job._elif(core_id == 3):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0, 1, 2]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier_r])
                job._fn(move_kn)
                
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=3
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier])
                    job.scalar_set([dlt_merge_barrier_r])

            # Store merged output
            store_output_remain_kn = self.create_store_output_kn(
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=remain_preload_addr,
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(store_output_remain_kn, [14], [dlt_merge_barrier_r])
            job._fn(store_output_remain_kn)
            
        job.scalar_wait(False, [14])
        
        return job

    def tiny_forward(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Override tiny_forward to use GQARound implementation.
        """
        return self.tiny_forward_gqaround(loc_map, cur_q_valid_len, cur_kv_valid_len,
                                          cur_q_len_sum, cur_kv_len_sum)


