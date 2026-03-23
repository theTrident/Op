"""
Variable Length Decode GQA AllRound Scheduler.

This module provides the VarLenDecodeGQAAllRoundScheduler class for variable length
multi-head attention decode stage with GQA AllRound NOC polling (Q, K, V all need NOC polling).
"""

from AGOPS.utility import Var, SHJob, SHType, L2
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_gqa_allround_scheduler import VarLenPrefillGQAAllRoundScheduler


class VarLenDecodeGQAAllRoundScheduler(VarLenPrefillGQAAllRoundScheduler):
    """
    Scheduler for PD Fused MHA Decode stage with GQA AllRound NOC polling.
    Handles kernel creation and scheduling for decode attention when all of Q, K, V
    need NOC round polling.
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize PD Decode GQA AllRound Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: [q_round_times, k_round_times, v_round_times] list
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times)

    def forward(self, memory_info, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate decode attention kernels with GQA AllRound NOC polling.
        
        Decode stage has q_len = 1. No causal mask needed.
        
        Args:
            memory_info: MemoryInfo instance
            cur_kv_valid_len: Current batch's kv_len
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing the decode kernels
        """
        job = SHJob()
        
        # Get memory location map from memory_info
        loc_map = memory_info.__dict__['l2_attr']['l2_alloc']
        
        # Generate decode kernels with AllRound NOC polling
        cur_job = self.decode_forward_allround(loc_map, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job

    def decode_forward_allround(self, loc_map, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate decode kernels with GQA AllRound NOC polling (q_len = 1).
        
        Similar to tiny_forward_allround_unaligned but for decode mode:
        - q_len = 1 (single token)
        - Uses 4-element alignment for computation
        - Full Q/K/V NOC polling for GQA AllRound
        - No causal mask (uses decode mask)
        
        Args:
            loc_map: Memory location map
            cur_kv_valid_len: Current batch's kv_len
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing decode kernels
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        
        # Calculate K and V head dimensions based on qkv_pertile_heads
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        
        # For decode, q_len = 1, use 4-element alignment
        first_seq_len = 4
        
        # Calculate offset for unaligned access
        offset = cur_q_len_sum % 4
        
        # Calculate 4-aligned base addresses
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # Calculate aligned kv_len and kv_blocks
        kv_len = (cur_kv_valid_len + 15) // 16 * 16
        kv_blocks = (cur_kv_valid_len + 15) // 16
        
        # Initialize group communication rings
        job._group_init(self.k_round_times + 1)
        job._re_group(self.q_round_times + 1)
        
        # ========== Phase 1: Load Q and Q NOC Polling ==========
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=first_seq_len
        )
        self.kp.set_barrier(load_q_kn, [0], [], [0], [], addr_id=14)
        job._fn(load_q_kn)
        
        # Q NOC polling rounds
        job.set_scalar_addr_id(14)
        for r in range(self.q_round_times):
            noc_q_kn = self.create_noc_q_kn(
                q_addr=loc_map['Q_addr'],
                seq_length=first_seq_len,
                round_id=r
            )
            self.kp.set_barrier(noc_q_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
            job._fn(noc_q_kn)
            
            job.scalar_wait(False, [(2 * r + 1) % 13])
            job.scalar_wait(True, [(2 * r + 1) % 13])
            job.scalar_set([(2 * (r + 1)) % 13])
            job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
        
        # mv_feature kernel after Q NOC polling
        q_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        mv_set_barrier = (q_end_barrier + 1) % 13
        mv_feature_kn = self.create_mv_feature_kn(
            src_addr=loc_map['dlt_q_i'],
            dst_addr=loc_map['Q_addr'],
            seq_length=first_seq_len,
            cores=1  # Single core for 4-element decode block
        )
        self.kp.set_barrier(mv_feature_kn, [mv_set_barrier], [q_end_barrier],
                           [], [q_end_barrier], addr_id=0)
        job._fn(mv_feature_kn) 
    
        # ========== Phase 2: Load K and MM1 with K NOC Polling ==========
        load_k_idx_barrier = (mv_set_barrier + 1) % 13
        load_k_cache_barrier = (mv_set_barrier + 2) % 13
        
        load_k_idx_kn = self.create_load_k_idx_kn(
            tcm_addr=k_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_idx_kn, [load_k_idx_barrier], [])
        job._fn(load_k_idx_kn)
        
        load_k_cache_kn = self.create_load_k_cache_kn(
            l2_addr=loc_map['K_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_cache_kn, [load_k_cache_barrier], [load_k_idx_barrier, mv_set_barrier])
        job._fn(load_k_cache_kn)
        
        # First MM1
        mm1_first_barrier = (load_k_cache_barrier + 1) % 13
        mm1_kn = self.create_mm1_kn(
            m=first_seq_len,
            k=k_head_dim,
            n=kv_len,
            f_addr=loc_map['Q_addr'],
            w_addr=loc_map['K_addr'],
            o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
            cores=1
        )
        self.kp.set_barrier(mm1_kn, [mm1_first_barrier], [load_k_cache_barrier], [0], [], addr_id=9)
        job._fn(mm1_kn)
        
        # K NOC polling
        k_current_barrier = mm1_first_barrier
        job.set_scalar_addr_id(9)
        
        for r in range(self.k_round_times):
            noc_k_wait_barrier = k_current_barrier
            noc_k_set_barrier = (k_current_barrier + 1) % 13
            mm1_round_set_barrier = (k_current_barrier + 2) % 13
            add_score_set_barrier = (k_current_barrier + 3) % 13
            
            noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            job._fn(noc_k_kn)
            
            weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
            
            mm1_round_kn = self.create_mm1_kn(
                m=first_seq_len,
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
            
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
            
            is_last_round = (r == self.k_round_times - 1)
            add_score_kn = self.create_add_score_kn(
                src_a_addr=add_a,
                src_b_addr=add_b,
                dst_addr=add_c,
                seq_length=first_seq_len,
                kv_len=kv_len,
                cores=1,
                is_last_round=is_last_round
            )
            self.kp.set_barrier(add_score_kn, [add_score_set_barrier], [mm1_round_set_barrier],
                               [(2 * (r + 1)) % 13], [], addr_id=9)
            job._fn(add_score_kn)
            
            k_current_barrier = add_score_set_barrier
        
        k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        k_end_internal = k_current_barrier
        job.scalar_wait(True, [k_end_inter])
        
        # ========== Phase 3: Decode Mask and Softmax ==========
        gen_mask_barrier = (k_end_internal + 1) % 13
        softmax_barrier = (k_end_internal + 2) % 13
        
        # Generate decode mask (no causal mask for decode)
        gen_mask_kn = self.create_decode_mask_kn(
            mask_addr=loc_map.get('mask_addr', 0),
            kv_len=kv_len,
            cur_kv_valid_len=cur_kv_valid_len
        )
        self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier], [k_end_internal])
        job._fn(gen_mask_kn)
        
        softmax_src = loc_map.get('softmax_src', loc_map.get('ofeature_mm_1', 0))
        softmax_dst = loc_map.get('softmax_dst', 0)
        softmax_kn = self.create_softmax_kn(
            softmax_src if not isinstance(softmax_src, list) else softmax_src,
            loc_map['mask_addr'],
            softmax_dst,
            first_seq_len,
            kv_len,
            cores=1
        )
        self.kp.set_barrier(softmax_kn, [softmax_barrier], [gen_mask_barrier])
        job._fn(softmax_kn)
          
        # ========== Phase 4: Load V and MM2 with V NOC Polling ==========
        load_v_idx_barrier = (softmax_barrier + 1) % 13
        load_v_cache_barrier = (softmax_barrier + 2) % 13
        mm2_first_barrier = (softmax_barrier + 3) % 13
        
        load_v_idx_kn = self.create_load_v_idx_kn(
            tcm_addr=v_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_idx_kn, [load_v_idx_barrier], [])
        job._fn(load_v_idx_kn)
        
        load_v_cache_kn = self.create_load_v_cache_kn(
            l2_addr=loc_map['V_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_cache_kn, [load_v_cache_barrier], [load_v_idx_barrier, softmax_barrier])
        job._fn(load_v_cache_kn)
        
        # First MM2
        mm2_kn = self.create_mm2_kn(
            m=first_seq_len,
            k=kv_len,
            n=v_head_dim,
            f_addr=softmax_dst,
            w_addr=loc_map['V_addr'],
            o_addr=loc_map.get('ofeature_mm_2', 0),
            cores=1
        )
        self.kp.set_barrier(mm2_kn, [mm2_first_barrier], [load_v_cache_barrier], [0], [], addr_id=9)
        job._fn(mm2_kn)
        
        # V NOC polling
        v_current_barrier = mm2_first_barrier
        for r in range(self.v_round_times):
            noc_v_wait_barrier = v_current_barrier
            noc_v_set_barrier = (v_current_barrier + 1) % 13
            mm2_round_set_barrier = (v_current_barrier + 2) % 13
            
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            job._fn(noc_v_kn)
            
            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            
            mm2_round_kn = self.create_mm2_kn(
                m=first_seq_len,
                k=kv_len,
                n=v_head_dim,
                f_addr=softmax_dst,
                w_addr=weight_v_addr,
                o_addr=loc_map.get('ofeature_mm_2', 0),
                round_idx=r + 1,
                cores=1
            )
            self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
            job._fn(mm2_round_kn)
            
            v_current_barrier = mm2_round_set_barrier
        
        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        v_end_internal = v_current_barrier
        job.scalar_wait(True, [v_end_inter])
        job.scalar_wait(False, [v_end_internal])
        
        # ========== Phase 5: Output NOC Polling ==========
        job.set_scalar_addr_id(14)
        job.scalar_set_inter_barrier([0])
        job.scalar_set([0])
        
        for r in range(self.q_round_times):
            o_addr = loc_map.get('store_i_addr', 0)
            
            noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, first_seq_len, r)
            self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
            job._fn(noc_attn_o_kn)
            
            job.scalar_wait(False, [(2 * r + 1) % 13])
            job.scalar_wait(True, [(2 * r + 1) % 13])
            job.scalar_set([(2 * (r + 1)) % 13])
            job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
        
        o_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        job.scalar_wait(True, [o_end_barrier])
        
        # ========== Phase 6: Read-before-write pattern for unaligned decode ==========
        preload_addr = (L2.L2_GROUP_NUM - 1) * L2.L2_GROUP_SIZE
        load_output_barrier = (o_end_barrier + 1) % 13
        dlt_merge_barrier = (o_end_barrier + 2) % 13
        
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=first_seq_len
        )
        self.kp.set_barrier(load_output_remain_kn, [load_output_barrier], [o_end_barrier])
        job._fn(load_output_remain_kn)
        
        # DLT merge: copy 1 valid element from mm2 output (at offset) to preload buffer (at offset)
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
            dst_addr=preload_addr,
            core_remain_len=1,  # Only 1 valid element for decode
            core_id=0,
            src_offset=offset,  # Valid data is at offset position
            dst_offset=offset,
            mode = False   # Write to offset position in preload buffer
        )
        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [load_output_barrier])
        job._fn(dlt_merge_kn)
      
        # ========== Phase 7: Store Output ==========
        store_output_kn = VarLenScheduler.create_store_output_kn(
            self,
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=first_seq_len,
            mode=False
        )
        self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier])
        job._fn(store_output_kn)
        
        job.scalar_wait(False, [13])
        
        return job

