"""
Variable Length Decode Scheduler.

This module provides the VarLenDecodeScheduler class for variable length
multi-head attention decode stage.
"""

from AGOPS.utility import Var, SHJob, SHType, L2
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler


class VarLenDecodeScheduler(VarLenScheduler):
    """
    Scheduler for PD Fused MHA Decode stage.
    Handles kernel creation and scheduling for decode attention.
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize PD Decode Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: Number of NOC round times
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads)
        self.round_times = round_times

    def forward(self, memory_info, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate decode attention kernels.
        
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
        
        # Generate decode kernels
        cur_job = self.decode_forward(loc_map, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job

    def decode_forward(self, loc_map, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate decode kernels (q_len = 1).
        
        Similar to tiny_forward_unaligned, the decode batch's starting address
        may not be 4-aligned, so we need to handle the offset.
        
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
        k_idx_ele_bytes = self.i_list[3].ele_bytes  # uint32 = 4 bytes
        
        # For decode, q_len = 1
        q_len = 1
        
        # Calculate offset for unaligned access (similar to tiny_forward_unaligned)
        offset = cur_q_len_sum % 4
        
        # Calculate 4-aligned base addresses
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        
        # K/V index TCM addresses
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # Calculate aligned kv_len and kv_blocks
        kv_len = (cur_kv_valid_len + 15) // 16 * 16
        kv_blocks = (cur_kv_valid_len + 15) // 16
        
        # Load Q kernel (load 4 elements for alignment, actual data is at offset)
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=4  # Load 4 elements for alignment
        )
        self.kp.set_barrier(load_q_kn, [0], [])
        job._fn(load_q_kn)
        
        # Load K index kernel
        load_k_idx_kn = self.create_load_k_idx_kn(
            tcm_addr=k_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_idx_kn, [1], [])
        job._fn(load_k_idx_kn)
        
        # Load K cache kernel with gather
        load_k_cache_kn = self.create_load_k_cache_kn(
            l2_addr=loc_map['K_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        job._fn(load_k_cache_kn)
        
        # Load V index kerneaa
        load_v_idx_kn = self.create_load_v_idx_kn(
            tcm_addr=v_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_idx_kn, [6], [])
        job._fn(load_v_idx_kn)
        
        # Load V cache kernel with gather
        load_v_cache_kn = self.create_load_v_cache_kn(
            l2_addr=loc_map['V_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_cache_kn, [7], [6])
        job._fn(load_v_cache_kn)
        
        # Matmul1: Q @ K^T -> score (m=4 for alignment)
        mm1_kn = self.create_mm1_kn(
            m=4,
            k=self.head_dim,
            n=kv_len,
            f_addr=loc_map['Q_addr'],
            w_addr=loc_map['K_addr'],
            o_addr=loc_map.get('ofeature_mm_1', 0),
            cores=1
        )
        self.kp.set_barrier(mm1_kn, [3], [0, 2])
        job._fn(mm1_kn)
        
        # Generate decode mask: token can attend to all [0, cur_kv_valid_len]
        # Positions beyond cur_kv_valid_len are masked with -inf
        gen_mask_kn = self.create_decode_mask_kn(
            mask_addr=loc_map.get('mask_addr', 0),
            kv_len=kv_len,
            cur_kv_valid_len=cur_kv_valid_len
        )
        self.kp.set_barrier(gen_mask_kn, [4], [])
        job._fn(gen_mask_kn)
        
        softmax_kn = self.create_softmax_kn(
            loc_map['ofeature_mm_1'],
            loc_map['mask_addr'],
            loc_map['softmax_dst'],
            4,
            kv_len,
            cores=1
        )
        self.kp.set_barrier(softmax_kn, [5], [3, 4])
        job._fn(softmax_kn)
        
        # Matmul2: softmax(QK^T) @ V -> output
        mm2_kn = self.create_mm2_kn(
            m=4,
            k=kv_len,
            n=self.head_dim,
            f_addr=loc_map['softmax_dst'],
            w_addr=loc_map['V_addr'],
            o_addr=loc_map.get('ofeature_mm_2', 0),
            cores=1
        )
        self.kp.set_barrier(mm2_kn, [8], [5, 7])
        job._fn(mm2_kn)
        
        # ========== Read-before-write pattern for unaligned decode ==========
        # Load original output data to preload_addr
        preload_addr = loc_map['Q_addr']
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4,
        )
        self.kp.set_barrier(load_output_remain_kn, [10], [8])
        job._fn(load_output_remain_kn)
        
        # DLT merge: copy 1 valid element from mm2 output (at offset) to preload buffer (at offset)
        # The valid decode result is at position 'offset' in the 4-element block
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map.get('ofeature_mm_2', 0),
            dst_addr=preload_addr,
            core_remain_len=1,  # Only 1 valid element for decode
            core_id=0,
            src_offset=offset,  # Valid data is at offset position
            dst_offset=offset,  # Write to offset position in preload buffer
        )
        self.kp.set_barrier(dlt_merge_kn, [11], [10])
        job._fn(dlt_merge_kn)
      
        # Store merged output back to TCM
        store_output_kn = self.create_store_output_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4,
            mode=False
        )
        self.kp.set_barrier(store_output_kn, [9], [11])
        job._fn(store_output_kn)
        
        job.scalar_wait(False, [9])
        
        return job


