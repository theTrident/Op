"""
Variable Length Move Scheduler.

This module provides the VarLenMoveScheduler class for simple data movement
operations (RDMA read + WDMA write) when stage_flag = -1.

Similar to decode stage (q_len = 1), just performs data passthrough without
attention computation.
"""

from AGOPS.utility import Var, SHJob, SHType, L2
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler


class VarLenMoveScheduler(VarLenScheduler):
    """
    Scheduler for data movement operations (stage_flag = -1).
    
    Similar to decode stage, handles q_len = 1 case.
    Performs simple RDMA read from Q and WDMA write to Output without
    any attention computation (no matmul, no softmax).
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize Move Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: Number of NOC round times (unused for move)
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads)
        self.round_times = round_times

    def forward(self, memory_info, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate data movement kernels for decode-like scenario (q_len = 1).
        
        Simply reads Q data and writes to Output without any computation.
        This is used for stage_flag = -1 scenario.
        
        Args:
            memory_info: MemoryInfo instance
            cur_kv_valid_len: Current batch's kv_len (unused for move)
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks (unused for move)
        
        Returns:
            SHJob containing the move kernels
        """
        job = SHJob()
        
        # Get memory location map from memory_info
        loc_map = memory_info.__dict__['l2_attr']['l2_alloc']
        
        # Generate move kernels (q_len = 1, like decode)
        cur_job = self.move_forward(loc_map, cur_q_len_sum)
        job._job(cur_job)
        
        return job

    def move_forward(self, loc_map, cur_q_len_sum):
        """
        Generate move kernels for decode-like scenario (q_len = 1).
        
        Similar to decode_forward, but without attention computation.
        Only performs RDMA read Q + WDMA write Output.
        
        Args:
            loc_map: Memory location map
            cur_q_len_sum: Cumulative sum of q_lengths
        
        Returns:
            SHJob containing move kernels
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        
        # For move (like decode), q_len = 1
        
        # Calculate offset for unaligned access (similar to decode)
        offset = cur_q_len_sum % 4
        
        # Calculate 4-aligned base addresses
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        
        # Load Q kernel (load 4 elements for alignment, actual data is at offset)
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=4  # Load 4 elements for alignment
        )
        self.kp.set_barrier(load_q_kn, [0], [])
        job._fn(load_q_kn)
        
        # ========== Read-before-write pattern for unaligned move ==========
        # Use K_addr as preload buffer to avoid DLT conflict with Q_addr
        # K_addr and Q_addr should be in different L2 buffer groups
        preload_addr = loc_map.get('K_addr', loc_map.get('ofeature_mm_2', 0))
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4,
        )
        self.kp.set_barrier(load_output_remain_kn, [10], [0])
        job._fn(load_output_remain_kn)
        
        # DLT merge: copy 1 valid element from Q (at offset) to preload buffer (at offset)
        # The valid data is at position 'offset' in the 4-element block
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map['Q_addr'],
            dst_addr=preload_addr,
            core_remain_len=1,  # Only 1 valid element (q_len = 1)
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
