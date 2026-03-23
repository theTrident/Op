"""
Variable Length Prefill GQA AllRound Scheduler.

This module provides the VarLenPrefillGQAAllRoundScheduler class for variable length
multi-head attention prefill stage with GQA AllRound NOC polling (Q, K, V all need NOC polling).
"""

import numpy as np

from AGOPS.utility import Var, SHJob, SHType, ParallelDataMap, L2, TernaryOp
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_scheduler import VarLenPrefillScheduler
from AGOPS.operator_compiler.task.tensor.attention.helper.barrier_alloc import BarrierPool
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import KernelProxy
from AGOPS.operator_compiler.kernel import KlDLT


class VarLenPrefillGQAAllRoundScheduler(VarLenPrefillScheduler):
    """
    Scheduler for PD Fused GQA AllRound Prefill stage.
    
    Handles prefill attention when Q, K, V all require NOC polling (round).
    This scheduler extends VarLenPrefillScheduler with:
    - Q NOC polling (using _re_group for Q round)
    - K NOC polling (using _group_init for K/V round)
    - V NOC polling
    - Output NOC polling (reverse Q round)
    - mv_feature kernel after Q NOC for data rearrangement
    
    Uses Ping-Pong buffer strategy for overlapping NOC transfer and computation.
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize PD GQA AllRound Prefill Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: List of [q_round_times, k_round_times, v_round_times]
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, 
                         max(round_times) if isinstance(round_times, list) else round_times)
        # Store detailed round_times as list: [q_round, k_round, v_round]
        if isinstance(round_times, list):
            self.q_round_times = round_times[0]
            self.k_round_times = round_times[1]
            self.v_round_times = round_times[2]
            self.round_times_list = round_times
        else:
            self.q_round_times = round_times
            self.k_round_times = round_times
            self.v_round_times = round_times
            self.round_times_list = [round_times, round_times, round_times]

    # ==================== Override Methods ====================
    
    def create_mm1_kn(self, m, k, n, f_addr, w_addr, o_addr, round_idx = 0, cores=L2.CORE_NUM, output_fp32=True):
        """
        Create matmul1 kernel for Q @ K^T with optional FP32 output.
        
        Override parent method to support FP32 output dtype for AllRound mode.
        
        Args:
            m: M dimension (seq_len of Q)
            k: K dimension (head_dim)
            n: N dimension (seq_len of K)
            f_addr: Feature address (Q tensor L2 address)
            w_addr: Weight address (K tensor L2 address)
            o_addr: Output address (score tensor L2 address)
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
            cores = 1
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

    def create_store_output_kn(self, tcm_addr, l2_addr, seq_length, mode=True):
        """
        Create store output kernel to write mm2 output from L2 to TCM.
        
        Override parent method to use L2 Group-based address calculation,
        similar to GQAAllRoundTensorGenerator.gen_store_tens.
        
        Args:
            tcm_addr: TCM destination address
            l2_addr: L2 source address (mm2 output)
            seq_length: Sequence length (local_seq_len)
            mode: Address calculation mode
        
        Returns:
            WDMA kernel for storing output
        """
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # Calculate per-tile head dimension
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
        
        # Shape: (head_dim/16, seq_len, 16)
        shape = (pertile_head_dim // 16, seq_length, self.c16)
        ori_len = o_ref.shape[-2]
        
        # Generate TCM strides (destination)
        tcm_len0 = seq_length * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = pertile_head_dim // self.c16
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, ori_len * self.c16 * ele_bytes // L2.DMA_UNITS, 0, 0]]
        
        # Calculate L2 address using L2 Group-based logic (similar to gen_store_tens)
        data_map = self._create_data_map(core_idx=1)
        k_pie = o_ref.shape[1]  # k_pie from output tensor shape
        lid = Var('lid', dtype=SHType.int32)
        round_times = self.q_round_times + 1
    
        # L2 Group-based address calculation
        base_addr = ((l2_addr // L2.L2_GROUP_SIZE) + (lid % round_times)) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        src_l2_addr = base_addr + (lid % round_times) * (seq_length // L2.CORE_NUM * k_pie * self.c16 * ele_bytes)
        
        # Generate L2 strides (source)
        if mode:
            l2_len1 = pertile_head_dim // self.c16 * seq_length // 16
            l2_strides = [[L2.CORE_NUM, l2_len1, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        else:
            l2_len2 = pertile_head_dim // self.c16
            l2_len1 = L2.CORE_NUM
            l2_len0 = seq_length // L2.CORE_NUM * self.c16 * ele_bytes // L2.DMA_UNITS
            l2_str2 = l2_len0
            l2_str1 = L2.L2_SIZE // L2.DMA_UNITS
            l2_str0 = 1
            l2_strides = [[l2_len0, l2_len1, l2_len2, 1], [l2_str0, l2_str1, l2_str2, 0]]
        
        if isinstance(seq_length, int) and seq_length == 4:
            l2_strides = None
            src_l2_addr = base_addr + (lid % round_times) * (seq_length * k_pie * self.c16 * ele_bytes)

        # Create TCM tensor (destination)
        tcm_o = self._create_tcm_tensor(o_ref, 'tcm_output', shape, tcm_addr, strides=tcm_strides)
        
        # Create L2 tensor (source) with calculated L2 Group address
        l2_o = self.lm.gen_l2_tensor(o_ref, 'l2_output', src_l2_addr, shape, data_map, strides=l2_strides)
        
        # Generate WDMA kernel for store
        store_output_kn = self.kp.gen_kernel('WDMA', [l2_o, tcm_o], name='store_output')
        
        return store_output_kn

    def create_dlt_merge_remain_kn(self, src_addr, dst_addr, core_remain_len, core_id, src_offset=0, dst_offset=0, mode = True):
        """
        Create DLT kernel to merge valid data with preloaded data for remain processing.
        
        Override parent method to use L2 Group-based address calculation for src_addr,
        since preloaded data location depends on lid.
        
        Args:
            src_addr: L2 source address (preloaded original data) - will be adjusted by lid
            dst_addr: L2 destination address (MM2 output, contains valid data)
            core_remain_len: Valid elements in the partial core (0-15, 0 means no partial core)
            core_id: The core ID to operate on
            src_offset: Offset in elements for source address (default 0)
            dst_offset: Offset in elements for destination address (default 0)
        
        Returns:
            DLT kernel for merging remain data
        """
        # Get reference output tensor
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # Calculate per-tile head dimension
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
        
        shape = (pertile_head_dim // 16, core_remain_len, self.c16)

        # Create data map - only include cores that need DLT
        data_map = ParallelDataMap(1, 1, [core_id])
        
        # Calculate strides
        l2_len1 = pertile_head_dim // self.c16
        l2_str1 = 16 * self.c16 * ele_bytes // L2.DLT_UNITS
        l2_len0 = core_remain_len * self.c16 * ele_bytes // L2.DLT_UNITS
        l2_str0 = 1
        src_strides = [[l2_len0, l2_len1, 1, 1], [l2_str0, l2_str1, 0, 0]]
        if not isinstance(src_offset, int):
            l2_len1 = pertile_head_dim // self.c16
            l2_str1 = 4 * self.c16 * ele_bytes // L2.DLT_UNITS
            l2_len0 = core_remain_len * self.c16 * ele_bytes // L2.DLT_UNITS
            src_strides = [[l2_len0, l2_len1, 1, 1], [l2_str0, l2_str1, 0, 0]]

        dst_strides = src_strides
        
        # Calculate L2 src address using L2 Group-based logic (for preloaded data)
        k_pie = o_ref.shape[1]  # k_pie from output tensor shape
        lid = Var('lid', dtype=SHType.int32)
        round_times = int((self.head_dim // self.c16) // k_pie)
        local_seq_len = 64  # fixed local_seq_len
        
        # L2 Group-based src address calculation
        base_addr = ((src_addr // L2.L2_GROUP_SIZE) + (lid % round_times)) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        if mode == True:
            src_l2_addr = base_addr + (lid % round_times) * (local_seq_len // L2.CORE_NUM * k_pie * self.c16 * ele_bytes)
        else:
            src_l2_addr = base_addr + (lid % round_times) * 4 * k_pie * self.c16 * ele_bytes
        
        # Apply offsets (in elements, each element is c16 * ele_bytes bytes)
        src_addr_with_offset = src_l2_addr + src_offset * self.c16 * ele_bytes
        dst_addr_with_offset = dst_addr + dst_offset * self.c16 * ele_bytes
        
        # Create source tensor with L2 Group-based address
        src_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_src_remain', src_addr_with_offset, shape, data_map, strides=src_strides
        )
        
        # Create destination tensor (dst_addr is already correct from mm2 output)
        dst_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_dst_remain', dst_addr_with_offset, shape, data_map, strides=dst_strides
        )
       
        # Generate DLT kernel
        dlt_merge_kn = self.kp.gen_kernel('DLT', [src_tensor, dst_tensor], name='dlt_merge_remain')
        return dlt_merge_kn

    def create_dlt_copy_full_cores_kn(self, src_addr, dst_addr, core_ids, mode=True):
        """
        Create DLT kernel to copy full 16-element blocks from specified cores.
        
        Override parent method to use L2 Group-based address calculation for src_addr,
        since preloaded data location depends on lid.
        
        This is used for cores that are completely dirty (no valid data) and need
        to have their original data preserved by copying from preloaded buffer.
        
        Args:
            src_addr: L2 source address (preloaded buffer) - will be adjusted by lid
            dst_addr: L2 destination address (MM2 output)
            core_ids: List of core IDs to copy (e.g., [1, 2, 3] or [3])
            mode: Address calculation mode (True for 64 seq_len, False for 4 seq_len)
        
        Returns:
            DLT kernel for copying full core data
        """
        # Get reference output tensor
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # Calculate per-tile head dimension
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
        
        # Each core has 16 elements, copy all 16 for each core
        copy_len_per_core = 16
        
        # Shape: (head_dim/16, total_copy_len, 16)
        shape = (pertile_head_dim // 16, copy_len_per_core, self.c16)
        
        # Create data map for the cores to copy
        data_map = ParallelDataMap(1, len(core_ids), core_ids)
        
        # Calculate L2 src address using L2 Group-based logic (for preloaded data)
        k_pie = o_ref.shape[1]  # k_pie from output tensor shape
        lid = Var('lid', dtype=SHType.int32)
        round_times = int((self.head_dim // self.c16) // k_pie)
        local_seq_len = 64  # fixed local_seq_len
        
        # L2 Group-based src address calculation
        base_addr = ((src_addr // L2.L2_GROUP_SIZE) + (lid % round_times)) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        if mode:
            src_l2_addr = base_addr + (lid % round_times) * (local_seq_len // L2.CORE_NUM * k_pie * self.c16 * ele_bytes)
        else:
            src_l2_addr = base_addr + (lid % round_times) * 4 * k_pie * self.c16 * ele_bytes
        
        # Create source tensor with L2 Group-based address (linear copy, no custom strides)
        src_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_src_full_cores', src_l2_addr, shape, data_map, strides=None
        )
        
        # Create destination tensor (dst_addr is already correct from mm2 output)
        dst_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_dst_full_cores', dst_addr, shape, data_map, strides=None
        )
        
        # Generate DLT kernel
        dlt_copy_kn = self.kp.gen_kernel('DLT', [src_tensor, dst_tensor], name='dlt_copy_full_cores')
        return dlt_copy_kn

    # ==================== NOC Kernel Creation Methods ====================
    
    def create_noc_q_kn(self, q_addr, seq_length, round_id, mode = True):
        """
        Create NOC Q kernel for Q data polling.
        
        This kernel transfers Q data to the next tile in the ring.
        Uses addr_id 13/14 (set by _re_group).
        
        Uses L2 Group-based address calculation to avoid read-write conflicts:
        - cur_idx = (q_addr // L2_GROUP_SIZE + round_id) % L2_GROUP_NUM
        - other_idx = (q_addr // L2_GROUP_SIZE + round_id + 1) % L2_GROUP_NUM
        - Source address: L2_GROUP_SIZE * cur_idx
        - Destination address: L2_GROUP_SIZE * other_idx
        
        This ensures each round uses different L2 groups, preventing conflicts.
        
        Args:
            q_addr: Base Q buffer L2 address (used to calculate initial group index)
            seq_length: Sequence length
            round_id: Current round index (for group selection)
            mode: Layout mode (True for standard layout, False for alternative)
        
        Returns:
            NOC Q kernel
        """
        q_ref = self.i_list[0]
        ele_bytes = q_ref.ele_bytes

        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
        
        # L2 Group-based address calculation to avoid read-write conflicts
        # Each round uses different L2 groups in a circular manner
        cur_idx = (q_addr // L2.L2_GROUP_SIZE + round_id) % L2.L2_GROUP_NUM
        other_idx = (q_addr // L2.L2_GROUP_SIZE + round_id + 1) % L2.L2_GROUP_NUM
        src_l2_addr = L2.L2_GROUP_SIZE * cur_idx
        dst_l2_addr = L2.L2_GROUP_SIZE * other_idx
    
        # Source tensor: Q data to send
        src_shape = (pertile_head_dim // self.c16, seq_length, self.c16)
        if mode == True:
            l2_len1 = pertile_head_dim // self.c16 * seq_length // 16
            l2_strides = [[L2.CORE_NUM, l2_len1, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        else:
            l2_len2 = pertile_head_dim // self.c16
            l2_len1 = L2.CORE_NUM
            l2_len0 = seq_length // L2.CORE_NUM * self.c16 * ele_bytes // L2.DMA_UNITS  
            l2_str2 = l2_len0
            l2_str1 = L2.L2_SIZE // L2.DMA_UNITS
            l2_str0 = 1
            l2_strides = [[l2_len0, l2_len1, l2_len2, 1], [l2_str0, l2_str1, l2_str2, 0]]
        
        if isinstance(seq_length, int) and seq_length == 4:
            l2_strides = None
   
        src_tensor = self._create_l2_tensor(q_ref, 'noc_q_src', src_shape, src_l2_addr, strides = l2_strides)
      
        # Destination tensor: Q buffer on next tile, located in NOC_L2
        dst_tensor = self._create_noc_tensor(q_ref, 'noc_q_dst', src_shape, dst_l2_addr, strides = l2_strides)
    
        noc_q_kn = self.kp.gen_kernel('WDMA', [src_tensor, dst_tensor], name='noc_q')
        # addr_id 13 is set by _re_group for Q round ring
        self.ka.set_addr_id(noc_q_kn, 13)
        return noc_q_kn

    def create_mv_feature_kn(self, src_addr, dst_addr, seq_length, cores):
        """
        Create mv_feature (DLT) kernel for Q data rearrangement after NOC polling.
        
        After Q NOC polling, the data layout needs to be transformed for MM1.
        This kernel moves Q data received from other tiles (via NOC) to the 
        contiguous Q buffer for matmul computation.
        
        Key points:
        - Only moves (round_times - 1) portions of data (received from other tiles)
        - Source data is scattered across L2 groups (uses L2_GROUP_SIZE stride)
        - Destination is contiguous, offset by local Q data size
        
        Args:
            src_addr: Source L2 address (dlt_q_i, NOC received Q data start)
            dst_addr: Base Q buffer L2 address (Q_addr)
            seq_length: Sequence length
        
        Returns:
            DLT kernel for Q data rearrangement
        """
        q_ref = self.i_list[0]
        ele_bytes = q_ref.ele_bytes
        
        # Calculate per-tile head dimension and round_times
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
            round_times = int(1 / q_head)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
            round_times = 1
        if isinstance(seq_length, int) and seq_length == 4:
            cores = 1
        # Shape: (pertile_head_dim * (round_times - 1) // 16, var, c16)
        # This represents data received from (round_times - 1) other tiles
        var = seq_length // cores
        mv_head_dim = pertile_head_dim * (round_times - 1)
        src_shape = (mv_head_dim // self.c16, var, self.c16)
        
        # Source strides: data is scattered across L2 groups
        # Only set strides when round_times > 1

        if round_times > 1:
            src_len0 = pertile_head_dim * var * ele_bytes // L2.DLT_UNITS
            src_len1 = round_times - 1
            src_str0 = 1
            src_str1 = L2.L2_GROUP_SIZE // L2.DLT_UNITS
            src_strides = [[src_len0, src_len1, 1, 1], [src_str0, src_str1, 0, 0]]
        else:
            src_strides = None
        
        # Destination strides: contiguous, no special strides needed
        dst_strides = None
        
        # Destination address: offset by local Q data size
        # Local Q data occupies: var * pertile_head_dim * ele_bytes
        dst_offset = var * pertile_head_dim * ele_bytes
        actual_dst_addr = dst_addr + dst_offset
        
        # Create tensors
        data_map = self._create_data_map(core_idx=1, cores = cores)
        src_tensor = self.lm.gen_l2_tensor(q_ref, 'mv_q_src', src_addr, src_shape, data_map, strides=src_strides)
        dst_tensor = self.lm.gen_l2_tensor(q_ref, 'mv_q_dst', actual_dst_addr, src_shape, data_map, strides=dst_strides)
       
        mv_feature_kn = self.kp.gen_kernel('DLT', [src_tensor, dst_tensor], name='mv_feature', cores = cores)
        return mv_feature_kn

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

    def create_add_score_kn(self, src_a_addr, src_b_addr, dst_addr, seq_length, kv_len, cores = L2.CORE_NUM, is_last_round=False):
        """
        Create Add kernel for accumulating MM1 scores.
        
        After each K NOC round, we need to add the new MM1 output to the accumulated score.
        
        Args:
            src_a_addr: First source L2 address (previous accumulated score)
            src_b_addr: Second source L2 address (new MM1 output)
            dst_addr: Destination L2 address (accumulated result)
            seq_length: Sequence length
            kv_len: KV sequence length
            is_last_round: If True, output dtype is fp16 (half precision), otherwise fp32
        
        Returns:
            Add kernel
        """
        o_ref = self.o_list[0]
        
        # Score tensor shape: (kv_blocks, seq_length, 16)
        kv_blocks = (kv_len + 15) // 16
        score_shape = (kv_blocks, seq_length, self.c16)
        
        # Create data_map for tensor distribution across cores
        data_map = self._create_data_map(core_idx=1, cores = cores)
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            cores = 1
        
        src_a_tensor = self.lm.gen_l2_tensor(o_ref, 'add_score_a', src_a_addr, score_shape, data_map, strides=None, dtype=SHType.fp32)
        src_b_tensor = self.lm.gen_l2_tensor(o_ref, 'add_score_b', src_b_addr, score_shape, data_map, strides=None, dtype=SHType.fp32)
        # Output dtype: use original dtype for last round, fp32 otherwise
        dst_dtype = o_ref.dtype if is_last_round else SHType.fp32
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'add_score_o', dst_addr, score_shape, data_map, strides=None, dtype=dst_dtype)
    
        add_score_kn = self.kp.gen_kernel('Add', [src_a_tensor, src_b_tensor, dst_tensor], name='add_score', cores = cores)
        return add_score_kn

    # ==================== Flash Attention Kernel Creation Methods ====================
    
    def create_rdm_kn(self, src_addr, dst_addr, seq_length, kv_len, cores=L2.CORE_NUM):
        """
        Create ReduceMax kernel for Flash Attention.
        Computes row-wise maximum of score tensor: m_i = max(score, axis=-1)
        Input/output shapes must be 2D.
        """
        o_ref = self.o_list[0]
        kv_blocks = (kv_len + 15) // 16
        src_shape = (seq_length, kv_blocks * 16)
        dst_shape = (seq_length, 1)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'rdm_src', src_addr, src_shape, data_map, strides=None)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'rdm_dst', dst_addr, dst_shape, data_map, strides=None)
        
        rdm_kn = self.kp.gen_kernel('ReduceMax', [src_tensor, dst_tensor], name='rdm', cores=cores)
        return rdm_kn

    def create_max_kn(self, in0_addr, in1_addr, out_addr, seq_length, cores=L2.CORE_NUM):
        """
        Create element-wise Max kernel: out = max(in0, in1).
        All tensors have shape (seq_length, 1) with dtype fp32.
        Used as the second step when splitting UpdateGlobalMax into ReduceMax + Max.
        """
        o_ref = self.o_list[0]
        shape = (seq_length, 1)

        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)

        in0_tensor = self.lm.gen_l2_tensor(o_ref, 'max_in0', in0_addr, shape, data_map, strides=None)
        in1_tensor = self.lm.gen_l2_tensor(o_ref, 'max_in1', in1_addr, shape, data_map, strides=None)
        out_tensor = self.lm.gen_l2_tensor(o_ref, 'max_out', out_addr, shape, data_map, strides=None)

        max_kn = self.kp.gen_kernel('Max', [in0_tensor, in1_tensor, out_tensor], name='max', cores=cores)
        return max_kn

    def create_subexp_kn(self, src_addr, sub_addr, dst_addr, seq_length, kv_len, is_vector=False, cores=L2.CORE_NUM):
        """
        Create SubExp kernel for Flash Attention.
        Computes: dst = exp(src - sub)
        For matrix: P = exp(score - m_i)
        For vector: scale_o = exp(m_old - m_new)
        """
        o_ref = self.o_list[0]
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=1, cores=cores)
        
        if is_vector:
            src_shape = (1, seq_length, 1)
            dst_shape = (1, seq_length, 1)
        else:
            kv_blocks = (kv_len + 15) // 16
            src_shape = (1, seq_length, kv_blocks * self.c16)
            dst_shape = (1, seq_length, kv_blocks * self.c16)
        
        sub_shape = (1, seq_length, 1)
        
        # All tensors use default dtype (bf16)
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'subexp_src', src_addr, src_shape, data_map, strides=None)
        sub_tensor = self.lm.gen_l2_tensor(o_ref, 'subexp_sub', sub_addr, sub_shape, data_map, strides=None)
        if is_vector:
            dst_tensor = self.lm.gen_l2_tensor(o_ref, 'subexp_dst', dst_addr, dst_shape, data_map, strides=None, dtype=SHType.fp32)
        else:
            dst_tensor = self.lm.gen_l2_tensor(o_ref, 'subexp_dst', dst_addr, dst_shape, data_map, strides=None)
        subexp_kn = self.kp.gen_kernel('SubExp', [src_tensor, sub_tensor, dst_tensor], name='subexp', cores=cores)
        if not is_vector:
            self.kp.set_kn_attrs(subexp_kn, {'align_enable': True})
        return subexp_kn

    def create_rds_kn(self, src_addr, dst_addr, seq_length, kv_len, cores=L2.CORE_NUM):
        """
        Create ReduceSum kernel for Flash Attention.
        Computes row-wise sum of P tensor: l_i = sum(P, axis=-1)
        """
        o_ref = self.o_list[0]
        kv_blocks = (kv_len + 15) // 16
        src_shape = (seq_length, kv_blocks * 16)
        dst_shape = (seq_length, 1)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'rds_src', src_addr, src_shape, data_map, strides=None)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'rds_dst', dst_addr, dst_shape, data_map, strides=None, dtype=SHType.fp32)
        
        rds_kn = self.kp.gen_kernel('ReduceSum', [src_tensor, dst_tensor], name='rds', cores=cores)
        return rds_kn

    def create_v2t_kn(self, src_addr, dst_addr, seq_length, kv_len, cores=L2.CORE_NUM):
        """
        Create V2T (Vector to Tensor) kernel for Flash Attention.
        Transforms P tensor layout for MM2 computation using DLT.
        
        V2T transforms from 2D (m, k) to 3D (k//16, m, 16) with proper strides.
        Note: KlDLT requires input and output dtype to be the same.
        """
        o_ref = self.o_list[0]
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            m = seq_length
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
            m = seq_length // cores
        
        k = kv_len
        mem_unit = L2.DLT_UNITS
        ele_bytes = 2  # fp16/bf16
        
        # Source shape: 2D (m, k)
        src_shape = (m, k)
        # Destination shape: 3D (k // 16, m, 16)
        dst_shape = (k // self.c16, m, self.c16)
        
        # Generate strides for dst tensor in DLT format: [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        len2 = m
        len1 = k // self.c16
        len0 = self.c16 * ele_bytes // mem_unit
        str2 = len0
        str1 = m * len0
        strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        
        # KlDLT requires same dtype for input and output - use original dtype (bf16)
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'v2t_src', src_addr, src_shape, data_map, strides=None)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'v2t_dst', dst_addr, dst_shape, data_map, strides=strides)
        
        # Use KlDLT to create V2T kernel
        v2t_kn = KlDLT('v2t')
        v2t_kn.construct([src_tensor], [dst_tensor], {})
        return v2t_kn

    def create_dlt_copy_kn(self, src_addr, dst_addr, seq_length, cores=L2.CORE_NUM):
        """
        Create DLT kernel to copy m_new to m_i for next KV tile iteration.
        Simple element-wise copy using DLT.
        
        Args:
            src_addr: Source address (m_new)
            dst_addr: Destination address (m_i)
            seq_length: Sequence length (64 or 4)
            cores: Number of cores
        
        Returns:
            DLT kernel for copying
        """
        o_ref = self.o_list[0]
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            m = seq_length
        else:
            data_map = self._create_data_map(core_idx=1, cores=cores)
            m = seq_length // cores
        
        # Shape: (1, m, 16) for m values per core
        shape = (1, m, self.c16)
        
        # Create source and destination tensors (fp32 for m values)
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'copy_src', src_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'copy_dst', dst_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        # Use KlDLT for copy operation
        copy_kn = KlDLT('copy_m')
        copy_kn.construct([src_tensor], [dst_tensor], {})
        return copy_kn


    def create_mul_add_kn(self, scale_addr, l_old_addr, l_tmp_addr, dst_addr, seq_length, cores=L2.CORE_NUM):
        """
        Create MulAdd kernel for Flash Attention.
        Computes: l_new = scale_o * l_old + l_tmp
        """
        o_ref = self.o_list[0]
        shape = (seq_length, 1)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        scale_tensor = self.lm.gen_l2_tensor(o_ref, 'muladd_scale', scale_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        l_old_tensor = self.lm.gen_l2_tensor(o_ref, 'muladd_l_old', l_old_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        l_tmp_tensor = self.lm.gen_l2_tensor(o_ref, 'muladd_l_tmp', l_tmp_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'muladd_dst', dst_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        muladd_kn = self.kp.gen_kernel('MulAdd', [scale_tensor, l_old_tensor, l_tmp_tensor, dst_tensor], name='muladd', cores=cores)
        return muladd_kn

    def create_add_mul_kn(self, o_tmp_addr, o_old_addr, scale_addr, dst_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create AddMul kernel for Flash Attention.
        Computes: O_new = O_tmp + scale_o * O_old
        
        Note: AddMulKernel expects 2D shape (m, n), not 3D.
        """
        o_ref = self.o_list[0]
        # AddMulKernel expects 2D shape: (seq_length, head_dim) for O tensors, (seq_length, 1) for scale
        shape = (seq_length, head_dim)
        scale_shape = (seq_length, 1)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        o_tmp_tensor = self.lm.gen_l2_tensor(o_ref, 'addmul_o_tmp', o_tmp_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        o_old_tensor = self.lm.gen_l2_tensor(o_ref, 'addmul_o_old', o_old_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        scale_tensor = self.lm.gen_l2_tensor(o_ref, 'addmul_scale', scale_addr, scale_shape, data_map, strides=None, dtype=SHType.fp32)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'addmul_dst', dst_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        addmul_kn = self.kp.gen_kernel('AddMul', [o_tmp_tensor, o_old_tensor, scale_tensor, dst_tensor], name='addmul', cores=cores)
        return addmul_kn

    def create_div_kn(self, o_addr, l_addr, dst_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create Div kernel for Flash Attention final normalization.
        Computes: O_final = O / l_i
        """
        o_ref = self.o_list[0]
        o_shape = (seq_length, self.head_dim)
        l_shape = (seq_length, 1)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        o_tensor = self.lm.gen_l2_tensor(o_ref, 'div_o', o_addr, o_shape, data_map, strides=None, dtype=SHType.fp32)
        l_tensor = self.lm.gen_l2_tensor(o_ref, 'div_l', l_addr, l_shape, data_map, strides=None, dtype=SHType.fp32)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'div_dst', dst_addr, o_shape, data_map, strides=None)
        
        div_kn = self.kp.gen_kernel('Div', [o_tensor, l_tensor, dst_tensor], name='div', cores=cores,  attrs = {'broadcast': "m_packed"})
        return div_kn

    def create_fa_mm2_kn(self, m, k, n, f_addr, w_addr, o_addr, cores=L2.CORE_NUM):
        """
        Create matmul2 kernel for Flash Attention (P @ V).
        Output is fp32 for incremental accumulation.
        """
        q_ref = self.i_list[0]
        v_ref = self.i_list[2]
        
        f_shape = (k // 16, m, 16)
        if isinstance(m, int) and m == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=1)
        l2_f = self.lm.gen_l2_tensor(q_ref, 'fa_mm2_f', f_addr, f_shape, data_map, strides=None)
        
        w_shape = (n // 16, k // 16, 16, 16)
        l2_w = self.lm.gen_l2_tensor(v_ref, 'fa_mm2_w', w_addr, w_shape, data_map, strides=None)
        
        o_shape = (n // 16, m, 16)
        l2_o = self.lm.gen_l2_tensor(q_ref, 'fa_mm2_o', o_addr, o_shape, data_map, strides=None, dtype=SHType.fp32)
        
        mm2_kn = self.kp.gen_kernel('Gemm', [l2_f, l2_w, l2_o], name='fa_mm2', cores=cores)
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        return mm2_kn

    def create_noc_attn_o_kn(self, o_addr, seq_length, round_id, mode=True):
        """
        Create NOC Attention Output kernel for output polling.
        
        After MM2, the output needs to be transferred back through Q round ring
        (reverse direction) to collect results from all tiles.
        Uses addr_id 13/14 (same as Q round, set by _re_group).
        
        Uses L2 Group-based address calculation to avoid read-write conflicts:
        - cur_idx = (o_addr // L2_GROUP_SIZE + round_id) % L2_GROUP_NUM
        - other_idx = (o_addr // L2_GROUP_SIZE + round_id + 1) % L2_GROUP_NUM
        
        Args:
            o_addr: Base output buffer L2 address (used to calculate initial group index)
            seq_length: Sequence length
            round_id: Current round index (for group selection)
            mode: Layout mode (True for standard layout, False for alternative)
        
        Returns:
            NOC Attention Output kernel
        """
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # L2 Group-based address calculation to avoid read-write conflicts
        cur_idx = (o_addr // L2.L2_GROUP_SIZE + round_id) % L2.L2_GROUP_NUM
        other_idx = (o_addr // L2.L2_GROUP_SIZE + round_id + 1) % L2.L2_GROUP_NUM
        src_l2_addr = L2.L2_GROUP_SIZE * cur_idx
        dst_l2_addr = L2.L2_GROUP_SIZE * other_idx

        # Output tensor shape: (head_dim // 16, seq_len, 16)
        src_shape = (self.head_dim // self.c16, seq_length, self.c16)
        
        # Strides based on mode (similar to create_noc_q_kn)
        if mode == True:
            l2_len1 = self.head_dim // self.c16 * seq_length // 16
            l2_strides = [[L2.CORE_NUM, l2_len1, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        else:
            l2_len2 = self.head_dim // self.c16
            l2_len1 = L2.CORE_NUM
            l2_len0 = seq_length // L2.CORE_NUM * self.c16 * ele_bytes // L2.DMA_UNITS
            l2_str2 = l2_len0
            l2_str1 = L2.L2_SIZE // L2.DMA_UNITS
            l2_str0 = 1
            l2_strides = [[l2_len0, l2_len1, l2_len2, 1], [l2_str0, l2_str1, l2_str2, 0]]
        
        if isinstance(seq_length, int) and seq_length == 4:
            l2_strides = None
        
        data_map = self._create_data_map(core_idx=1)
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'noc_attn_o_src', src_l2_addr, src_shape, data_map, strides=l2_strides)
        dst_tensor = self.lm.gen_noc_tensor(o_ref, 'noc_attn_o_dst', dst_l2_addr, src_shape, data_map, strides=l2_strides)
        
        noc_attn_o_kn = self.kp.gen_kernel('WDMA', [src_tensor, dst_tensor], name='noc_attn_o')
        # addr_id 13 is set by _re_group for Q round ring (same ring used for output)
        self.ka.set_addr_id(noc_attn_o_kn, 13)
        return noc_attn_o_kn

    # NOTE: create_load_mask_kn was removed - use create_gen_mask_kn instead
    # Flash Attention should generate causal mask dynamically, not load from memory

    # ==================== Flash Attention AllRound ====================
    
    def fa_prologue(self, job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, q_offset, cur_q_valid_len, cur_kv_valid_len, local_seq_len=64, q_mode=True,
                    q_base_offset=0, mask_overwrite_addr=None):
        """
        Flash Attention prologue: handle KV tiling 0 and tiling 1 with phase synchronization.
        
        Each phase uses barrier 0-12, with scalar_wait synchronization between phases.
        
        Args:
            job: SHJob instance
            loc_map: Memory location map
            q_base_addr: Q base address in TCM
            k_idx_tcm_addr: K index TCM address
            v_idx_tcm_addr: V index TCM address
            kv_tiling_blocks: Number of KV tiling blocks
            q_offset: Q offset for current iteration
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
        """
        # Get parameters from self
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        q_ele_bytes = self.i_list[0].ele_bytes
        kv_tiling_len = kv_tiling_blocks * 16  # = 128
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        # Defaults follow GQA AllRound Prefill allocator layout (memory.py L549-L589)
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)

        # Get buffer addresses
        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        scale_o_addr = get_addr('scale_o', group_addr(4.75))
        first_m_i_addr = get_addr('first_m_i', get_addr('first_rdm_o', group_addr(0.5)))
        first_l_i_addr = get_addr('first_l_i', group_addr(0.625))
        first_l_tmp_addr = get_addr('first_l_tmp', group_addr(2.75))
        first_P_cur_addr = get_addr('first_P_cur', get_addr('softmax_dst', group_addr(3)))
        mask_add_o_addr = get_addr('mask_add_o', group_addr(4))
        even_m_new_addr = get_addr('even_m_new', group_addr(2.5))
        even_m_i_addr = get_addr('even_m_i', group_addr(1.5))
        even_max_a_addr = get_addr('even_max_a', first_m_i_addr)
        even_max_b_addr = get_addr('even_max_b', even_m_new_addr)
        even_max_o_addr = get_addr('even_max_o', even_m_i_addr)
        even_l_old_addr = get_addr('even_l_old', group_addr(0.625))
        even_l_tmp_addr = get_addr('even_l_tmp', group_addr(2.75))
        even_l_i_addr = get_addr('even_l_i', group_addr(1.75))
        even_O_tmp_addr = get_addr('even_O_tmp', get_addr('O_tmp', group_addr(3.5)))
        even_O_i_addr = get_addr('even_O_i', group_addr(7))
        P_next_addr = get_addr('P_next', first_P_cur_addr)
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        
        # ==================== Phase 1: Load Q and Q NOC polling ====================
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr + q_offset * 16 * q_ele_bytes,
            l2_addr=loc_map['Q_addr'],
            seq_length=local_seq_len,
            mode=q_mode
        )
        self.kp.set_barrier(load_q_kn, [0], [13], [0], [], addr_id=14)
        job._fn(load_q_kn)
        
        job.set_scalar_addr_id(14)
        for r in range(self.q_round_times):
            noc_q_kn = self.create_noc_q_kn(loc_map['Q_addr'], local_seq_len, r, mode=q_mode)
            set_b = (2*r+1) % 13
            wait_b = (2*r) % 13
            self.kp.set_barrier(noc_q_kn, [set_b], [wait_b], [set_b], [wait_b], addr_id=13)
            job._fn(noc_q_kn)
            job.scalar_wait(False, [set_b])
            job.scalar_wait(True, [set_b])
            job.scalar_set([(2*(r+1)) % 13])
            job.scalar_set_inter_barrier([(2*(r+1)) % 13])
        
        q_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        
        # mv_feature for Q - use barrier 1, wait q_end_barrier
        mv_feature_kn = self.create_mv_feature_kn(loc_map['dlt_q_i'], loc_map['Q_addr'], local_seq_len, L2.CORE_NUM)
        self.kp.set_barrier(mv_feature_kn, [1], [q_end_barrier], [], [q_end_barrier], addr_id=0)
        job._fn(mv_feature_kn)

        # ==================== Phase 2: KV Tiling 0 ====================
        # Reset barrier counter: use 2-12 for this phase
        
        # Load K idx - barrier 2
        load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr, kv_tiling_blocks)
        self.kp.set_barrier(load_k_idx_kn, [2], [])
        job._fn(load_k_idx_kn)
        
        # Load K cache - barrier 3, wait for ld_k_idx(2) and mv_feature(1)
        load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_k_cache_kn, [3], [2, 1])
        job._fn(load_k_cache_kn)
        
        # Generate mask - two-step TDMA approach
        # Step 1: Fill entire mask with -inf (barrier 14)
        # Step 2: Overwrite positions that should be 0 (barrier 4)
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        mask_write_addr = loc_map['mask_addr'] if mask_overwrite_addr is None else mask_overwrite_addr
        
        # Step 1: Fill with -inf
        fill_inf_0_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_0_kn, [], [])
        job._fn(fill_inf_0_kn)
        
        # Step 2: Overwrite 0 positions, wait for fill_inf to complete
        overwrite_0_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=mask_write_addr,
            kv_len=kv_tiling_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_base_offset,
            kv_offset=0,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_0_kn, [4], [])
        job._fn(overwrite_0_kn)

        # MM1 - barrier 5, wait for ld_k(3)
        mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                    loc_map['K_addr'], ofeature_mm_1_base)
        self.kp.set_barrier(mm1_kn, [5], [3], [0], [], addr_id=8)
        job._fn(mm1_kn)
        
        # K NOC polling
        add_score_barrier = 5
        job.set_scalar_addr_id(8)
        for r in range(self.k_round_times):
            noc_k_barrier = 6 + r * 3
            noc_k_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_barrier % 13], [add_score_barrier % 13],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            job._fn(noc_k_kn)
            
            mm1_r_barrier = 7 + r * 3
            weight_addr = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                          weight_addr, ofeature_addr, r+1)
            self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier % 13], [noc_k_barrier % 13], [], [(2*r+1) % 13], addr_id=8)
            job._fn(mm1_r_kn)
            
            add_score_r_barrier = 8 + r * 3
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            is_last_round = (r == self.k_round_times - 1)
            add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
            self.kp.set_barrier(add_score_kn, [add_score_r_barrier % 13], [mm1_r_barrier % 13],
                               [(2*(r+1)) % 13], [], addr_id=8)
            job._fn(add_score_kn)
            add_score_barrier = add_score_r_barrier
        
        # Wait for K NOC polling inter barrier
        k0_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        job.scalar_wait(True, [k0_end_inter])
        
        # MulsAdd - apply softmax scale and mask: output = score * (1/sqrt(head_dim)) + mask
        mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
        mulsadd_0_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                               local_seq_len, kv_tiling_len)                                       
        self.kp.set_barrier(mulsadd_0_kn, [9], [4, add_score_barrier % 13])
        job._fn(mulsadd_0_kn)
        
        # ReduceMax
        rdm_0_kn = self.create_rdm_kn(mask_add_o_addr, first_m_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rdm_0_kn, [10], [9])
        job._fn(rdm_0_kn)
      
        # SubExp
        subexp_0_kn = self.create_subexp_kn(mask_add_o_addr, first_m_i_addr, first_P_cur_addr,
                                            local_seq_len, kv_tiling_len)
        self.kp.set_barrier(subexp_0_kn, [11], [10])
        job._fn(subexp_0_kn)

        # V2T
        v2t_0_kn = self.create_v2t_kn(first_P_cur_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_0_kn, [12], [11])
        job._fn(v2t_0_kn)
        
        # ReduceSum - barrier 0, wait for V2T
        # rds_0 is the sync point for KV tiling 0 completion
        rds_0_kn = self.create_rds_kn(first_P_cur_addr, first_l_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rds_0_kn, [0], [12])
      
        job._fn(rds_0_kn)

        # ==================== Phase 3: KV Tiling 1 ====================
        # Key: MM1 for tiling 1 must wait for rds_0 to complete!
        # This ensures tiling 0's read operations complete before tiling 1's writes
        
        # Load K idx for tiling 1 - barrier 1
        k_idx_offset_1 = kv_tiling_blocks * self.i_list[3].ele_bytes
        load_k_idx_1_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset_1, kv_tiling_blocks)
        self.kp.set_barrier(load_k_idx_1_kn, [1], [])
        job._fn(load_k_idx_1_kn)
        
        # Load K cache - barrier 2 and 13, wait for ld_k_idx(1) AND rds_0(0)
        # Critical: must wait for rds_0 to ensure tiling 0 reads are done
        # Set two barriers: barrier 2 for mm1_1, barrier 13 for gen_mask_1
        load_k_cache_1_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_k_cache_1_kn, [2, 13], [1, 0])  # Wait both ld_k_idx AND rds_0
        job._fn(load_k_cache_1_kn)
        
        # Generate mask for tiling 1 - two-step TDMA approach
        # Wait for barrier 13 (set by load_k_cache_1) to ensure KV Tiling 0 is done
        # This ensures mulsadd_0 finishes reading mask before we write new mask
        # 
        # For KV Tiling 1, the KV range is [kv_tiling_len, 2*kv_tiling_len)
        # Pass q_offset and kv_tiling_offset to the kernel, let runtime handle the mask calculation
     
        # Step 1: Fill with -inf, wait for KV Tiling 0 to complete
        fill_inf_1_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_1_kn, [], [13])
        job._fn(fill_inf_1_kn)
        
        # Step 2: Overwrite 0 positions, wait for fill_inf to complete
        overwrite_1_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=mask_write_addr,
            kv_len=kv_tiling_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_base_offset + (q_offset % local_seq_len),
            kv_offset=kv_tiling_len,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_1_kn, [3], [])
        job._fn(overwrite_1_kn)
        
        # MM1 for tiling 1 - barrier 4
        mm1_1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                      loc_map['K_addr'], ofeature_mm_1_base)
        self.kp.set_barrier(mm1_1_kn, [4], [2], [0], [], addr_id=8)
        job._fn(mm1_1_kn)
        
        # K NOC polling for tiling 1
        # Use barrier range 5-12 (8 barriers) to avoid conflict with 0-4
        # Formula: 5 + (offset) % 8, ensures barrier values stay in [5, 12]
        add_score_1_barrier = 4  # Initial: mm1_1 sets barrier 4
        for r in range(self.k_round_times):
            # Calculate barriers in range [5, 12] using modulo 8
            noc_k_1_barrier = 5 + (r * 3) % 8
            mm1_1_r_barrier = 5 + (r * 3 + 1) % 8
            add_score_1_r_barrier = 5 + (r * 3 + 2) % 8
            
            noc_k_1_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_k_1_kn, [noc_k_1_barrier], [add_score_1_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            job._fn(noc_k_1_kn)
            
            weight_addr = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                            weight_addr, ofeature_addr, r+1)
            self.kp.set_barrier(mm1_1_r_kn, [mm1_1_r_barrier], [noc_k_1_barrier], [], [(2*r+1) % 13], addr_id=8)
            job._fn(mm1_1_r_kn)
            
            is_last_round = (r == self.k_round_times - 1)
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            add_score_1_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
            self.kp.set_barrier(add_score_1_kn, [add_score_1_r_barrier], [mm1_1_r_barrier],
                               [(2*(r+1)) % 13], [], addr_id=8)
            job._fn(add_score_1_kn)
            add_score_1_barrier = add_score_1_r_barrier
        
        k1_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        job.scalar_wait(True, [k1_end_inter])
        
        # MulsAdd for tiling 1 - apply softmax scale and mask: output = score * (1/sqrt(head_dim)) + mask
        # Wait for: gen_mask_1 [3], last add_score barrier, and ensure no conflict
        mulsadd_1_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                               local_seq_len, kv_tiling_len)
        self.kp.set_barrier(mulsadd_1_kn, [0], [3, add_score_1_barrier])
        job._fn(mulsadd_1_kn)
        
        # Step 1: ReduceMax(score) -> rdm_tmp (m_tmp, group 2.5, avoids group conflict)
        # barrier 9, wait mulsadd [0]
        rdm_1_kn = self.create_rdm_kn(mask_add_o_addr, even_m_new_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rdm_1_kn, [9], [0])
        job._fn(rdm_1_kn)

        # Step 2: Max(m_tmp, m_old) -> m_new; all three in different groups (2.5, 0.5, 1.5)
        # barrier 10, wait rdm [9]
        max_1_kn = self.create_max_kn(even_m_new_addr, even_max_a_addr, even_max_o_addr, local_seq_len)
        self.kp.set_barrier(max_1_kn, [10], [9])
        job._fn(max_1_kn)

        # SubExp - barrier 11, wait for Max [10]
        subexp_1_kn = self.create_subexp_kn(mask_add_o_addr, even_m_i_addr, P_next_addr,
                                            local_seq_len, kv_tiling_len)
        self.kp.set_barrier(subexp_1_kn, [11], [10])
        job._fn(subexp_1_kn)
        
        # ReduceSum - barrier 12
        # rds_1 is the sync point for KV tiling 1 completion
        rds_1_kn = self.create_rds_kn(P_next_addr, first_l_tmp_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rds_1_kn, [12], [11])
        job._fn(rds_1_kn)

        # Note: V2T for tiling 1 (P_next -> tensor_i) is NOT done here!
        # Because tensor_i_addr still contains v2t_0's output (P_cur), which MM2_0 needs.
        # V2T for tiling 1 should be done after MM2_0 completes.
        
        # ==================== Phase 4: V Processing for Tiling 0 ====================
        # v2t_0 already converted P_cur to tensor_i_addr in Phase 2 (after subexp_0)
        # MM2_0 will use tensor_i_addr @ V0
        
        # Load V idx - barrier 0, wait for rds_1 [12]
        load_v_idx_0_kn = self.create_load_v_idx_kn(v_idx_tcm_addr, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_0_kn, [0], [12])
        job._fn(load_v_idx_0_kn)
        
        # Load V cache - barrier 1, wait for ld_v_idx(0)
        load_v_cache_0_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_0_kn, [1], [0])
        job._fn(load_v_cache_0_kn)
        
        # MM2 for tiling 0 - barrier 2, wait for load_v_cache [1]
        # Uses tensor_i_addr from v2t_0 (Phase 2) @ V0
        mm2_0_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                         loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_0_kn, [2], [1], [0], [], addr_id=8)
        job._fn(mm2_0_kn)
      
        # V NOC polling for tiling 0
        v_noc_barrier = 2
        job.set_scalar_addr_id(8)
        # Calculate mm2 output size for address offset: (v_head_dim // 16) * local_seq_len * 16 * 4 (fp32)
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        for r in range(self.v_round_times):
            noc_v_barrier = 3 + r * 2
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier % 13], [v_noc_barrier % 13],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            job._fn(noc_v_kn)
            
            mm2_r_barrier = 4 + r * 2
            weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            # Calculate mm2 output address with round offset (r+1 because mm2_0 used mm2_o_addr)
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            # mm2_r must set inter barrier (2*(r+1)) so that v_end_inter = 2*v_round_times can be received
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier % 13], [noc_v_barrier % 13], [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier
        
        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        # job.scalar_wait(True, [v_end_inter])
        
        # T2V for tiling 0 output - dynamic barrier based on v_noc_barrier
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_0_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_0_kn, [t2v_barrier], [v_noc_barrier % 13], [], [v_end_inter], addr_id=0)
        job._fn(t2v_0_kn)
        
        # SubExp for scale_o: scale_o = exp(m_old - m_new)
        scale_o_barrier = (t2v_barrier + 1) % 13
        scale_o_kn = self.create_subexp_kn(even_max_a_addr, even_max_o_addr, scale_o_addr,
                                           local_seq_len, 16, is_vector=True)
        self.kp.set_barrier(scale_o_kn, [scale_o_barrier], [t2v_barrier])
     
        job._fn(scale_o_kn)

        # MulAdd: l_new = scale_o * l_old + l_tmp
        mul_add_barrier = (scale_o_barrier + 1) % 13
        mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_old_addr, even_l_tmp_addr,
                                            even_l_i_addr, local_seq_len)
        self.kp.set_barrier(mul_add_kn, [mul_add_barrier], [scale_o_barrier])
        job._fn(mul_add_kn)
     
        # Mul: O_i = O_tmp * scale_o (first iteration, no accumulation yet)
        mul_barrier = (mul_add_barrier + 1) % 13
        mul_kn = self.create_mul_kn(even_O_tmp_addr, scale_o_addr, even_O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(mul_kn, [mul_barrier], [mul_add_barrier])
        job._fn(mul_kn)

        return job, mul_barrier

    def fa_prologue_unaligned(self, job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
                              kv_tiling_blocks, q_offset, cur_q_valid_len, cur_kv_valid_len,
                              local_seq_len=4, q_mode=True, q_base_offset=0):
        """
        Flash Attention unaligned prologue for the first 4-token block only.

        Keep aligned flow unchanged by using a dedicated mask overwrite address:
        - fill_inf still writes base mask_addr (preserve row-0 = -inf)
        - overwrite writes from physical row offset (q_base_offset)
        """
        kv_tiling_len = kv_tiling_blocks * 16
        mask_len = (kv_tiling_len + 63) // 64 * 64
        mask_overwrite_addr = loc_map['mask_addr'] + q_base_offset * mask_len * 2
        return self.fa_prologue(
            job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
            kv_tiling_blocks, q_offset, cur_q_valid_len, cur_kv_valid_len,
            local_seq_len=local_seq_len, q_mode=q_mode, q_base_offset=0,
            mask_overwrite_addr=mask_overwrite_addr
        )
    
    def fa_pipeline(self, job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, q_offset, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len,
                    local_seq_len=64, q_mode=True, q_base_offset=0, mask_overwrite_addr=None):
        """
        Flash Attention pipeline: handle remaining KV tilings (from tiling 2 onwards) using _for loop.
        
        Each iteration processes 2 KV tilings (similar to prologue's tiling 0 and tiling 1).
        Uses odd/even buffer alternation to avoid read-write conflicts.
        
        Args:
            job: SHJob instance (continued from prologue)
            loc_map: Memory location map
            q_base_addr: Q base address in TCM
            k_idx_tcm_addr: K index TCM address
            v_idx_tcm_addr: V index TCM address
            kv_tiling_blocks: Number of KV tiling blocks per tiling
            q_offset: Q offset for current iteration
            last_barrier: Last barrier from prologue
            kv_tiling_num: Total number of KV tilings
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            
        Returns:
            job: Updated SHJob
            last_barrier: Last barrier after pipeline
        """
        # Get parameters from self
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        q_ele_bytes = self.i_list[0].ele_bytes
        kv_tiling_len = kv_tiling_blocks * 16  # = 128
        
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        mask_write_addr = loc_map['mask_addr'] if mask_overwrite_addr is None else mask_overwrite_addr
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        # Get buffer addresses (need both odd and even sets for double buffering)
        # Defaults follow GQA AllRound Prefill allocator layout (memory.py L549-L589)
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        scale_o_addr = get_addr('scale_o', group_addr(4.75))
        mask_add_o_addr = get_addr('mask_add_o', group_addr(4))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        # Even iteration buffers (same as prologue's odd tiling)
        even_m_new_addr = get_addr('even_m_new', group_addr(2.5))
        even_m_i_addr = get_addr('even_m_i', group_addr(1.5))
        even_max_a_addr = get_addr('even_max_a', group_addr(0.5))
        even_max_b_addr = get_addr('even_max_b', even_m_new_addr)
        even_max_o_addr = get_addr('even_max_o', even_m_i_addr)
        even_l_old_addr = get_addr('even_l_old', group_addr(0.625))
        even_l_tmp_addr = get_addr('even_l_tmp', group_addr(2.75))
        even_l_i_addr = get_addr('even_l_i', group_addr(1.75))
        even_O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))
        even_O_i_addr = get_addr('even_O_i', group_addr(7))
        even_P_addr = get_addr('even_P', get_addr('P_next', group_addr(3)))
     
        # Odd iteration buffers
        odd_m_new_addr = get_addr('odd_m_new', group_addr(2.5))
        odd_m_i_addr = get_addr('odd_m_i', group_addr(0.5))
        odd_max_a_addr = get_addr('odd_max_a', group_addr(1.5))
        odd_max_b_addr = get_addr('odd_max_b', odd_m_new_addr)
        odd_max_o_addr = get_addr('odd_max_o', odd_m_i_addr)
        odd_l_old_addr = get_addr('odd_l_old', group_addr(1.75))
        odd_l_tmp_addr = get_addr('odd_l_tmp', group_addr(2.75))
        odd_l_i_addr = get_addr('odd_l_i', group_addr(0.625))
        odd_O_tmp_addr = get_addr('odd_O_tmp', group_addr(3.5))
        odd_O_i_addr = get_addr('odd_O_i', group_addr(6.5))
        # Use P_next as default for odd_P
        odd_P_addr = get_addr('odd_P', get_addr('P_next', group_addr(3)))
        
        # Calculate mm2 output size for address offset
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        
        # Pipeline loop: process KV tilings from tiling 2 onwards, 2 tilings per iteration
        # Loop variable t represents the tiling pair index (t=1 means tilings 2,3; t=2 means tilings 4,5; etc.)
        t = Var('t', dtype=SHType.int32)
        pipeline_iterations = (kv_tiling_num - 2) // 2  # Number of tiling pairs after prologue
        
        with job._for(t, 1, t <= pipeline_iterations, 1):
            # Current tiling indices: even_tiling = 2*t, odd_tiling = 2*t + 1
            even_tiling_idx = 2 * t
            odd_tiling_idx = 2 * t + 1
            
            # Reset barrier state at the beginning of each pipeline iteration
            # This ensures barrier 0-12 are in clean state
            job.scalar_wait(False, [last_barrier])
            # Set two barriers: barrier 0 for v2t_kn, barrier 1 for gen_mask_kn
            # Each kernel waits its own barrier to avoid conflict
            job.scalar_set([0, 1])
            
            # ==================== V2T for previous odd tiling's P ====================
            # Convert P from previous iteration for MM2
            v2t_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(v2t_kn, [2], [0])  # wait barrier 0, set barrier 2
            job._fn(v2t_kn)
            
            # ==================== Process Even Tiling (2*t) ====================
            # Load K idx for even tiling
            k_idx_offset = even_tiling_idx * kv_tiling_blocks * self.i_list[3].ele_bytes
            load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset, kv_tiling_blocks)
            self.kp.set_barrier(load_k_idx_kn, [3], [])
            job._fn(load_k_idx_kn)
            
            # Load K cache - only wait for load_k_idx, not v2t
            load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_k_cache_kn, [4], [3])
            job._fn(load_k_cache_kn)
            
            # Generate mask for even tiling - two-step TDMA approach
            # (can run in parallel with load_k_cache and MM1)
            kv_offset = even_tiling_idx * kv_tiling_len
            
            # Step 1: Fill with -inf (TDMA kernels are blocking, no need to set output barrier)
            fill_inf_even_kn = self.create_fill_inf_mask_kn(
                mask_addr=loc_map['mask_addr'],
                kv_len=kv_tiling_len,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=q_mode
            )
            self.kp.set_barrier(fill_inf_even_kn, [], [1])  # wait barrier 1
            job._fn(fill_inf_even_kn)
            
            # Step 2: Overwrite 0 positions (TDMA kernels are blocking, no need to wait for fill_inf)
            overwrite_even_kn = self.create_gen_mask_kn_kv_tiling(
                mask_addr=mask_write_addr,
                kv_len=kv_tiling_len,
                block_idx=q_offset // local_seq_len,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=q_mode,
                offset=q_base_offset + (q_offset % local_seq_len),
                kv_offset=kv_offset,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(overwrite_even_kn, [5], [])  # set barrier 5 for mulsadd
            job._fn(overwrite_even_kn)
            
            # MM1 for even tiling - wait for load_k_cache (barrier 4), set inter barrier 0 for K NOC polling
            mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                        loc_map['K_addr'], ofeature_mm_1_base)
            self.kp.set_barrier(mm1_kn, [6], [4], [0], [], addr_id=8)  # wait barrier 4, set barrier 6, set inter 0
            job._fn(mm1_kn)
            
            # K NOC polling for even tiling
            # Current barrier state: mm1_kn set barrier 6 and inter 0, v2t set barrier 2, gen_mask set barrier 5
            add_score_barrier = 6  # Start from mm1's barrier
            job.set_scalar_addr_id(8)
            for r in range(self.k_round_times):
                # Use barriers 7-12 for K NOC polling (avoid 0-6 which are already used)
                noc_k_barrier = 7 + (r * 3) % 6
                mm1_r_barrier = 8 + (r * 3) % 6
                add_score_r_barrier = 9 + (r * 3) % 6
                
                noc_k_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [add_score_barrier],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_k_kn)
                
                weight_addr = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                ofeature_addr = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
                mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                              weight_addr, ofeature_addr, r+1)
                self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier], [], [(2*r+1) % 13], addr_id=8)
                job._fn(mm1_r_kn)
                
                is_last_round = (r == self.k_round_times - 1)
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
                add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
                self.kp.set_barrier(add_score_kn, [add_score_r_barrier], [mm1_r_barrier],
                                   [(2*(r+1)) % 13], [], addr_id=8)
                job._fn(add_score_kn)
                add_score_barrier = add_score_r_barrier
            
            k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
            job.scalar_wait(True, [k_end_inter])
            
            # MulsAdd for even tiling - apply softmax scale and mask
            # wait: add_score_barrier (K NOC polling done), 5 (gen_mask done)
            # Use add_c[-1] (K NOC polling final output) as input, same as fa_prologue
            mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
            mulsadd_kn = self.create_mulsadd_kn(mask_add_a, 
                                                loc_map['mask_addr'], mask_add_o_addr,
                                                local_seq_len, kv_tiling_len)
            self.kp.set_barrier(mulsadd_kn, [7], [add_score_barrier, 5])
            job._fn(mulsadd_kn)

            # Step 1: ReduceMax(score) -> even_m_new (m_tmp, group 2.5); set [8] wait [7]
            rdm_even_kn = self.create_rdm_kn(mask_add_o_addr, even_m_new_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rdm_even_kn, [], [7])
            job._fn(rdm_even_kn)

            # Step 2: Max(m_tmp[2.5], m_old[1.5]) -> m_new[0.5]; all different groups; set [9] wait [8]
            max_even_kn = self.create_max_kn(even_m_new_addr, even_m_i_addr, odd_max_o_addr, local_seq_len)
            self.kp.set_barrier(max_even_kn, [8], [])
            job._fn(max_even_kn)

            # SubExp for even tiling; set [10] wait [9]
            subexp_kn = self.create_subexp_kn(mask_add_o_addr, odd_max_o_addr, odd_P_addr,
                                              local_seq_len, kv_tiling_len)
            self.kp.set_barrier(subexp_kn, [9], [8])  # wait ugm (8), set 9
            job._fn(subexp_kn)
        
            # ReduceSum for even tiling
            rds_kn = self.create_rds_kn(odd_P_addr, odd_l_tmp_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rds_kn, [10], [9])  # wait subexp (9), set 10
            job._fn(rds_kn)
            # ==================== Load V and MM2 for previous tiling ====================
            # Load V idx - can start immediately
            v_idx_offset = (even_tiling_idx - 1) * kv_tiling_blocks * self.i_list[4].ele_bytes
            load_v_idx_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset, kv_tiling_blocks)
            self.kp.set_barrier(load_v_idx_kn, [11], [])
            job._fn(load_v_idx_kn)
            
            # Load V cache - wait for load_v_idx (11) and rds (10)
            load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_v_cache_kn, [12], [11, 10])
            job._fn(load_v_cache_kn)
            
            # MM2 - wait for load_v_cache (12) and v2t (2), set inter 0 for V NOC polling
            mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                           loc_map['V_addr'], mm2_o_addr)
            self.kp.set_barrier(mm2_kn, [0], [12, 2], [0], [], addr_id=8)
            job._fn(mm2_kn)
            
            # V NOC polling
            v_noc_barrier = 0
            job.set_scalar_addr_id(8)
            for r in range(self.v_round_times):
                # Use barriers 1-12 for V NOC polling
                noc_v_barrier = 1 + (r * 2) % 12
                mm2_r_barrier = 2 + (r * 2) % 12
                
                noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_v_kn)
                
                weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
                mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                                 weight_v_addr, mm2_o_addr_r)
                self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier], 
                                   [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
                job._fn(mm2_r_kn)
                v_noc_barrier = mm2_r_barrier
            
            v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
            
            # T2V for MM2 output
            t2v_barrier = (v_noc_barrier + 1) % 13
            t2v_kn = self.create_t2v_kn(mm2_o_addr, odd_O_tmp_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
            job._fn(t2v_kn)
        
            # Flash Attention online update
            # SubExp for scale_o: scale_o = exp(m_old - m_new)
            # m_old is from even buffer (fa_prologue's output or previous odd tiling's output)
            # m_new is from odd buffer (current even tiling's output)
            scale_o_barrier = (t2v_barrier + 1) % 13
            scale_o_kn = self.create_subexp_kn(even_m_i_addr, odd_max_o_addr, scale_o_addr,
                                               local_seq_len, 16, is_vector=True)
            self.kp.set_barrier(scale_o_kn, [scale_o_barrier], [t2v_barrier])
            job._fn(scale_o_kn)
            
            # MulAdd: l_new = scale_o * l_old + l_tmp
            mul_add_barrier = (scale_o_barrier + 1) % 13
            mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_i_addr, odd_l_tmp_addr,
                                                odd_l_i_addr, local_seq_len)
            self.kp.set_barrier(mul_add_kn, [mul_add_barrier], [scale_o_barrier])
            job._fn(mul_add_kn)
            
            # AddMul: O_new = O_tmp + scale_o * O_old
            add_mul_barrier = (mul_add_barrier + 1) % 13
            add_mul_kn = self.create_add_mul_kn(odd_O_tmp_addr, even_O_i_addr, scale_o_addr,
                                                odd_O_i_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(add_mul_kn, [add_mul_barrier], [mul_add_barrier])
            job._fn(add_mul_kn)
        
            # ==================== Process Odd Tiling (2*t + 1) ====================
            # Similar structure to even tiling but with swapped buffers
            
            # Reset barriers for odd tiling phase
            job.scalar_wait(False, [add_mul_barrier])
            # Set two barriers: barrier 0 for v2t_odd, barrier 1 for gen_mask_odd
            job.scalar_set([0, 1])
            
            # V2T for odd tiling's P
            v2t_odd_kn = self.create_v2t_kn(odd_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(v2t_odd_kn, [2], [0])  # wait barrier 0, set barrier 2
            job._fn(v2t_odd_kn)
   
            # Load K idx for odd tiling
            k_idx_offset_odd = odd_tiling_idx * kv_tiling_blocks * self.i_list[3].ele_bytes
            load_k_idx_odd_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset_odd, kv_tiling_blocks)
            self.kp.set_barrier(load_k_idx_odd_kn, [3], [])
            job._fn(load_k_idx_odd_kn)
            
            # Load K cache for odd tiling - wait for load_k_idx
            load_k_cache_odd_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_k_cache_odd_kn, [4], [3])
            job._fn(load_k_cache_odd_kn)
            
            # Generate mask for odd tiling - two-step TDMA approach
            # (can run in parallel with load_k_cache and MM1)
            kv_offset_odd = odd_tiling_idx * kv_tiling_len
            
            # Step 1: Fill with -inf (TDMA kernels are blocking, no need to set output barrier)
            fill_inf_odd_kn = self.create_fill_inf_mask_kn(
                mask_addr=loc_map['mask_addr'],
                kv_len=kv_tiling_len,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=q_mode
            )
            self.kp.set_barrier(fill_inf_odd_kn, [], [1])  # wait barrier 1
            job._fn(fill_inf_odd_kn)
            
            # Step 2: Overwrite 0 positions (TDMA kernels are blocking, no need to wait for fill_inf)
            overwrite_odd_kn = self.create_gen_mask_kn_kv_tiling(
                mask_addr=mask_write_addr,
                kv_len=kv_tiling_len,
                block_idx=q_offset // local_seq_len,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=q_mode,
                offset=q_base_offset + (q_offset % local_seq_len),
                kv_offset=kv_offset_odd,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(overwrite_odd_kn, [5], [])  # set barrier 5 for mulsadd
            job._fn(overwrite_odd_kn)
            
            # MM1 for odd tiling - wait for load_k_cache (barrier 4), set inter 0 for K NOC polling
            mm1_odd_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                            loc_map['K_addr'], ofeature_mm_1_base)
            self.kp.set_barrier(mm1_odd_kn, [6], [4], [0], [], addr_id=8)
            job._fn(mm1_odd_kn)
            
            # K NOC polling for odd tiling
            add_score_barrier_odd = 6  # Start from mm1_odd's barrier
            job.set_scalar_addr_id(8)
            for r in range(self.k_round_times):
                # Use barriers 7-12 for K NOC polling
                noc_k_barrier_odd = 7 + (r * 3) % 6
                mm1_r_barrier_odd = 8 + (r * 3) % 6
                add_score_r_barrier_odd = 9 + (r * 3) % 6
                
                noc_k_odd_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_k_odd_kn, [noc_k_barrier_odd], [add_score_barrier_odd],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_k_odd_kn)
                
                weight_addr_odd = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                ofeature_addr_odd = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
                mm1_r_odd_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                                  weight_addr_odd, ofeature_addr_odd, r+1)
                self.kp.set_barrier(mm1_r_odd_kn, [mm1_r_barrier_odd], [noc_k_barrier_odd], [], [(2*r+1) % 13], addr_id=8)
                job._fn(mm1_r_odd_kn)
                
                is_last_round_odd = (r == self.k_round_times - 1)
                add_a_odd = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
                add_b_odd = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr_odd
                add_c_odd = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
                add_score_odd_kn = self.create_add_score_kn(add_a_odd, add_b_odd, add_c_odd, local_seq_len, kv_tiling_len, is_last_round=is_last_round_odd)
                self.kp.set_barrier(add_score_odd_kn, [add_score_r_barrier_odd], [mm1_r_barrier_odd],
                                   [(2*(r+1)) % 13], [], addr_id=8)
                job._fn(add_score_odd_kn)
                add_score_barrier_odd = add_score_r_barrier_odd
            
            k_end_inter_odd = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
            job.scalar_wait(True, [k_end_inter_odd])
            
            # MulsAdd for odd tiling - wait for K NOC done and gen_mask
            # Use add_c[-1] (K NOC polling final output) as input, same as fa_prologue
            mask_add_a_odd = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
            mulsadd_odd_kn = self.create_mulsadd_kn(mask_add_a_odd,
                                                    loc_map['mask_addr'], mask_add_o_addr,
                                                    local_seq_len, kv_tiling_len)
            self.kp.set_barrier(mulsadd_odd_kn, [7], [add_score_barrier_odd, 5])
            job._fn(mulsadd_odd_kn)
 
            # Step 1: ReduceMax(score) -> odd_m_new (m_tmp, group 2.5); set [8] wait [7]
            rdm_odd_kn = self.create_rdm_kn(mask_add_o_addr, odd_m_new_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rdm_odd_kn, [], [7])
            job._fn(rdm_odd_kn)

            # Step 2: Max(m_tmp[2.5], m_old[0.5]) -> m_new[1.5]; all different groups; set [9] wait [8]
            max_odd_kn = self.create_max_kn(odd_m_new_addr, odd_max_o_addr, even_max_o_addr, local_seq_len)
            self.kp.set_barrier(max_odd_kn, [8], [])
            job._fn(max_odd_kn)
            
            # SubExp for odd tiling; set [10] wait [9]
            subexp_odd_kn = self.create_subexp_kn(mask_add_o_addr, even_max_o_addr, even_P_addr,
                                                  local_seq_len, kv_tiling_len)
            self.kp.set_barrier(subexp_odd_kn, [9], [8])  # wait ugm_odd (8), set 9
            job._fn(subexp_odd_kn)
            
            # ReduceSum for odd tiling
            rds_odd_kn = self.create_rds_kn(even_P_addr, even_l_tmp_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rds_odd_kn, [10], [9])  # wait subexp_odd (9), set 10
            job._fn(rds_odd_kn)
            
            # ==================== Load V and MM2 for even tiling ====================
            v_idx_offset_even = even_tiling_idx * kv_tiling_blocks * self.i_list[4].ele_bytes
            load_v_idx_even_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset_even, kv_tiling_blocks)
            self.kp.set_barrier(load_v_idx_even_kn, [11], [])
            job._fn(load_v_idx_even_kn)
            
            load_v_cache_even_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_v_cache_even_kn, [12], [11, 10])  # wait load_v_idx (11) and rds_odd (10)
            job._fn(load_v_cache_even_kn)
            
            # MM2 for even tiling - wait for load_v_cache (12) and v2t_odd (2)
            mm2_even_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                                loc_map['V_addr'], mm2_o_addr)
            self.kp.set_barrier(mm2_even_kn, [0], [12, 2], [0], [], addr_id=8)
            job._fn(mm2_even_kn)
            
            # V NOC polling for even tiling
            v_noc_barrier_even = 0
            job.set_scalar_addr_id(8)
            for r in range(self.v_round_times):
                noc_v_barrier_even = 1 + (r * 2) % 12
                mm2_r_barrier_even = 2 + (r * 2) % 12
                
                noc_v_even_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_v_even_kn, [noc_v_barrier_even], [v_noc_barrier_even],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_v_even_kn)
                
                weight_v_addr_even = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                mm2_o_addr_r_even = mm2_o_addr + (r + 1) * mm2_o_size
                mm2_r_even_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                                      weight_v_addr_even, mm2_o_addr_r_even)
                self.kp.set_barrier(mm2_r_even_kn, [mm2_r_barrier_even], [noc_v_barrier_even],
                                   [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
                job._fn(mm2_r_even_kn)
                v_noc_barrier_even = mm2_r_barrier_even
            
            v_end_inter_even = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
            
            # T2V for even tiling MM2 output
            t2v_barrier_even = (v_noc_barrier_even + 1) % 13
            t2v_even_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(t2v_even_kn, [t2v_barrier_even], [v_noc_barrier_even], [], [v_end_inter_even], addr_id=0)
            job._fn(t2v_even_kn)
            
            # Flash Attention online update for odd -> even
            # m_old is from odd buffer (current even tiling's output)
            # m_new is from even buffer (current odd tiling's output)
            scale_o_barrier_even = (t2v_barrier_even + 1) % 13
            scale_o_even_kn = self.create_subexp_kn(odd_max_o_addr, even_max_o_addr, scale_o_addr,
                                                    local_seq_len, 16, is_vector=True)
            self.kp.set_barrier(scale_o_even_kn, [scale_o_barrier_even], [t2v_barrier_even])
            job._fn(scale_o_even_kn)
            
            mul_add_barrier_even = (scale_o_barrier_even + 1) % 13
            mul_add_even_kn = self.create_mul_add_kn(scale_o_addr, odd_l_i_addr, even_l_tmp_addr,
                                                     even_l_i_addr, local_seq_len)
            self.kp.set_barrier(mul_add_even_kn, [mul_add_barrier_even], [scale_o_barrier_even])
            job._fn(mul_add_even_kn)
            
            add_mul_barrier_even = (mul_add_barrier_even + 1) % 13
            add_mul_even_kn = self.create_add_mul_kn(even_O_tmp_addr, odd_O_i_addr, scale_o_addr,
                                                     even_O_i_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(add_mul_even_kn, [last_barrier], [mul_add_barrier_even])
            job._fn(add_mul_even_kn)
        
        
        return job, last_barrier

    def fa_pipeline_unaligned(self, job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
                              kv_tiling_blocks, q_offset, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len,
                              local_seq_len=4, q_mode=True, q_base_offset=0):
        """
        Flash Attention unaligned pipeline for the first 4-token block only.

        Keep aligned flow unchanged by using a dedicated mask overwrite address:
        - fill_inf still writes base mask_addr
        - overwrite writes from physical row offset (q_base_offset)
        """
        kv_tiling_len = kv_tiling_blocks * 16
        mask_len = (kv_tiling_len + 63) // 64 * 64
        mask_overwrite_addr = loc_map['mask_addr'] + q_base_offset * mask_len * 2
        return self.fa_pipeline(
            job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
            kv_tiling_blocks, q_offset, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len,
            local_seq_len=local_seq_len, q_mode=q_mode, q_base_offset=0,
            mask_overwrite_addr=mask_overwrite_addr
        )
    
    def create_t2v_kn(self, src_addr, dst_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create Tensor2Vector kernel for converting mm2 output using DLT.
        
        T2V transforms from 3D tensor (k//16, m, 16) to 2D (m, k) with proper strides.
        Opposite of V2T: source has strides, destination does not.
        
        Args:
            src_addr: Source address (mm2 output, 3D tensor)
            dst_addr: Destination address (O_tmp, 2D tensor)
            seq_length: Sequence length (m)
            head_dim: Head dimension (k)
            cores: Number of cores
        """
        o_ref = self.o_list[0]
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            m = seq_length
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=1, cores=cores)
            m = seq_length // cores
        
        k = head_dim
        mem_unit = L2.DLT_UNITS
        ele_bytes = 4  # fp32 for mm2 output
        
        # Source shape: 3D (k // 16, m, 16) - tensor format
        src_shape = (k // self.c16, m, self.c16)
        # Destination shape: 2D (m, k) - vector format
        dst_shape = (m, k)
        
        # Generate strides for src tensor in DLT format (T2V: source has strides)
        len2 = m
        len1 = k // self.c16
        len0 = self.c16 * ele_bytes // mem_unit
        str2 = len0
        str1 = m * len0
        strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        
        # T2V: source has strides, destination does not
        src_tensor = self.lm.gen_l2_tensor(o_ref, 't2v_src', src_addr, src_shape, data_map, strides=strides, dtype=SHType.fp32)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 't2v_dst', dst_addr, dst_shape, data_map, strides=None, dtype=SHType.fp32)
        
        # Use KlDLT to create T2V kernel
        t2v_kn = KlDLT('t2v')
        t2v_kn.construct([src_tensor], [dst_tensor], {})
        return t2v_kn
    
    def create_mul_kn(self, src_addr, scale_addr, dst_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create Mul kernel: dst = src * scale (element-wise with broadcast).
        Used for first iteration O scaling.
        """
        q_ref = self.i_list[0]
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        # src shape: (seq_length, head_dim)
        src_tensor = self.lm.gen_l2_tensor(
            q_ref, 'mul_src', src_addr,
            (seq_length, head_dim), data_map, dtype=SHType.fp32
        )
        
        # scale shape: (seq_length,) - broadcast to head_dim
        scale_tensor = self.lm.gen_l2_tensor(
            q_ref, 'mul_scale', scale_addr,
            (seq_length, 1), data_map, dtype=SHType.fp32
        )
        
        # dst shape: (seq_length, head_dim)
        dst_tensor = self.lm.gen_l2_tensor(
            q_ref, 'mul_dst', dst_addr,
            (seq_length, head_dim), data_map, dtype=SHType.fp32
        )
        
        mul_kn = self.kp.gen_kernel('Mul', [src_tensor, scale_tensor, dst_tensor], name='mul_scale_o', cores=cores, attrs = {'broadcast': "m_packed"})
        return mul_kn

    # ==================== AllRound Tiny Forward ====================
    
    def tiny_forward_allround(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill kernels for GQA AllRound TINY mode.
        
        Flow:
        1. Load Q from TCM to L2
        2. Q NOC polling (q_round_times - 1 rounds)
        3. mv_feature kernel for Q data rearrangement
        4. Load K index and K cache
        5. MM1: Q @ K^T
        6. K NOC polling + Add score (k_round_times - 1 rounds)
        7. Load mask and Softmax
        8. Load V index and V cache
        9. MM2: softmax(score) @ V
        10. V NOC polling + MM2 accumulation (v_round_times - 1 rounds)
        11. Output NOC polling (q_round_times - 1 rounds, reverse)
        12. Store output
        
        Args:
            loc_map: Memory location map from allocator
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing AllRound prefill kernels
        """
        job = SHJob()
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        
        # Calculate K and V head dimensions based on qkv_pertile_heads
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
   
        # Calculate base addresses
        head_no = Var("head_no", dtype=SHType.int32)
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # Initialize group communication rings
        # _group_init: for K/V round ring (addr_id 8, 9)
        # _re_group: for Q round ring (addr_id 13, 14)
        job._group_init(self.k_round_times + 1)
        job._re_group(self.q_round_times + 1)
        
        job.scalar_set([13])
        
        # Check if cur_q_len_sum is aligned to 4
        with job._if(cur_q_len_sum % 4 == 0):
            # Calculate aligned kv_len and kv_blocks
            kv_len = (cur_kv_valid_len + 15) // 16 * 16
            kv_blocks = (cur_kv_valid_len + 15) // 16
            local_seq_len = 64  # Fixed block size for TINY mode
            
            # Main loop over Q blocks
            i = Var('i', dtype=SHType.int32)
            job._var_init(i, SHType.int32, 0)
            with job._initial_for(i, i < cur_q_valid_len // local_seq_len, 1):
                # ========== Phase 1: Load Q and Q NOC Polling ==========
                
                # Load Q from TCM to L2
                load_q_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(load_q_kn, [0], [13], [0], [], addr_id=14)
                job._fn(load_q_kn)
                
                # Q NOC polling rounds - use (2*r) pattern
                # load_q set [0] -> noc_q wait [0], set [1] -> scalar wait [1], set [2] -> noc_q wait [2], set [3] -> ...
                job.set_scalar_addr_id(14)
                
                for r in range(self.q_round_times):
                    noc_q_kn = self.create_noc_q_kn(
                        q_addr=loc_map['Q_addr'],
                        seq_length=local_seq_len,
                        round_id=r
                    )
                    # noc_q r: wait [2*r], set [2*r+1]
                    self.kp.set_barrier(noc_q_kn, [(2 * r + 1) % 13], [(2 * r) % 13], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                    job._fn(noc_q_kn)
                    
                    # scalar r: wait [2*r+1], set [2*(r+1)]
                    job.scalar_wait(False, [(2 * r + 1) % 13])
                    job.scalar_wait(True, [(2 * r + 1) % 13])
                    job.scalar_set([(2 * (r + 1)) % 13])
                    job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
                
                # mv_feature kernel after Q NOC polling
                # Last scalar set [2*(q_round_times-1)], so mv_feature wait [2*(q_round_times-0) % 13]
                q_end_barrier = (2 * (self.q_round_times)) % 13 if self.q_round_times > 0 else 0
                # Ensure mv_feature set is different from wait
                mv_set_barrier = (q_end_barrier + 1) % 13
                mv_feature_kn = self.create_mv_feature_kn(
                    src_addr=loc_map['dlt_q_i'],
                    dst_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    cores = L2.CORE_NUM
                )
                self.kp.set_barrier(mv_feature_kn, [mv_set_barrier], [q_end_barrier], 
                                   [], [q_end_barrier], addr_id=0)
                job._fn(mv_feature_kn)
          
                # ========== Phase 2: Load K and MM1 with K NOC Polling ==========
                # Use dynamic barriers based on mv_set_barrier to avoid conflict
                load_k_idx_barrier = (mv_set_barrier + 1) % 13
                load_k_cache_barrier = (mv_set_barrier + 2) % 13
                
                # Load K index
                load_k_idx_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_kn, [load_k_idx_barrier], [])
                job._fn(load_k_idx_kn)
                
                # Load K cache - wait for mv_feature and ld_k_idx
                load_k_cache_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_kn, [load_k_cache_barrier], [load_k_idx_barrier, mv_set_barrier])
                job._fn(load_k_cache_kn)
                
                # First MM1: dynamic barrier based on load_k_cache_barrier
                mm1_first_barrier = (load_k_cache_barrier + 1) % 13
                mm1_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
                )
                self.kp.set_barrier(mm1_kn, [mm1_first_barrier], [load_k_cache_barrier], [0], [], addr_id=9)
                job._fn(mm1_kn)
                
                # K NOC polling: use dynamic barriers based on mm1_first_barrier
                # Each round has 3 ops: noc_k, mm1_round, add_score
                k_current_barrier = mm1_first_barrier
                job.set_scalar_addr_id(9)
             
                for r in range(self.k_round_times):
                    # Calculate dynamic internal barriers for this round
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
                        round_idx = r + 1,
                    )
                    self.kp.set_barrier(mm1_round_kn, [mm1_round_set_barrier], [noc_k_set_barrier], 
                                       [], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm1_round_kn)
                    
                    # Add score accumulation
                    add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                    add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                    add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
              
                    # is_last_round: when r == k_round_times - 1, output fp16
                    is_last_round = (r == self.k_round_times - 1)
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
                    
                    # Update current barrier for next round
                    k_current_barrier = add_score_set_barrier
                
                # Wait for last K NOC polling inter barrier
                k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
                k_end_internal = k_current_barrier  # Last add_score's set barrier, or mm1_first if no K rounds
                job.scalar_wait(True, [k_end_inter])
                
                # ========== Phase 3: Mask and Softmax ==========
                gen_mask_barrier = (k_end_internal + 1) % 13
                softmax_barrier = (k_end_internal + 2) % 13
                
                # Generate causal mask - wait for last K phase barrier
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
                self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier], [k_end_internal])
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
                
                # First MM2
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
                
                # V NOC polling: use dynamic barriers based on mm2_first_barrier
                v_current_barrier = mm2_first_barrier
                for r in range(self.v_round_times):
                    # Calculate dynamic internal barriers for this round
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
                        round_idx = r + 1,
                    )
                    self.kp.set_barrier(mm2_round_kn, [mm2_round_set_barrier], [noc_v_set_barrier], 
                                       [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=9)
                    job._fn(mm2_round_kn)
                    
                    # Update current barrier for next round
                    v_current_barrier = mm2_round_set_barrier
                
                # Wait for last V NOC polling
                v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
                v_end_internal = v_current_barrier  # Last mm2_round's set barrier, or mm2_first if no V rounds
                job.scalar_wait(True, [v_end_inter])
                job.scalar_wait(False, [v_end_internal])
                
                # ========== Phase 5: Output NOC Polling (Reverse Q Round) ==========
                # Use (2*r) pattern for O NOC polling
                job.set_scalar_addr_id(14)
                job.scalar_set_inter_barrier([0])
                job.scalar_set([0])
                
                for r in range(self.q_round_times):
                    o_addr = loc_map.get('store_i_addr', 0)
                    
                    noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, local_seq_len, r)
                    # noc_o r: wait [2*r], set [2*r+1]
                    self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                    job._fn(noc_attn_o_kn)
                   
                    # scalar r: wait [2*r+1], set [2*(r+1)]
                    job.scalar_wait(False, [(2 * r + 1) % 13])
                    job.scalar_wait(True, [(2 * r + 1) % 13])
                    job.scalar_set([(2 * (r + 1)) % 13])
                    job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
                
                # Wait for last O NOC polling
                o_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
                job.scalar_wait(True, [o_end_barrier])
                
                # ========== Phase 6: Store Output ==========
                # store_output set [13] so next iteration's load_q can wait [13]
                store_output_kn = self.create_store_output_kn(
                    tcm_addr=o_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(store_output_kn, [13], [o_end_barrier])
                job._fn(store_output_kn)
                
              
            
            # Handle remain block (if cur_q_valid_len % local_seq_len != 0)
            full_blocks = cur_q_valid_len // local_seq_len
            with job._if(cur_q_valid_len % local_seq_len != 0):
                remain_offset = full_blocks * local_seq_len
                
                # ========== Phase 1: Load Q with mode=False and Q NOC Polling ==========
                load_q_remain_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    mode=False
                )
                self.kp.set_barrier(load_q_remain_kn, [0], [13], [0], [], addr_id=14)
                job._fn(load_q_remain_kn)
                
                # Q NOC polling rounds - use (2*r) pattern
                job.set_scalar_addr_id(14)
                for r in range(self.q_round_times):
                    noc_q_kn = self.create_noc_q_kn(
                        q_addr=loc_map['Q_addr'],
                        seq_length=local_seq_len,
                        round_id=r,
                        mode=False
                    )
                    # noc_q r: wait [2*r], set [2*r+1]
                    self.kp.set_barrier(noc_q_kn, [(2 * r + 1) % 13], [(2 * r) % 13], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                    job._fn(noc_q_kn)
                    
                    # scalar r: wait [2*r+1], set [2*(r+1)]
                    job.scalar_wait(False, [(2 * r + 1) % 13])
                    job.scalar_wait(True, [(2 * r + 1) % 13])
                    job.scalar_set([(2 * (r + 1)) % 13])
                    job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
                
                # mv_feature kernel after Q NOC polling
                q_end_barrier_r = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
                mv_set_barrier_r = (q_end_barrier_r + 1) % 13
                mv_feature_kn = self.create_mv_feature_kn(
                    src_addr=loc_map['dlt_q_i'],
                    dst_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    cores=L2.CORE_NUM
                )
                self.kp.set_barrier(mv_feature_kn, [mv_set_barrier_r], [q_end_barrier_r], 
                                   [], [q_end_barrier_r], addr_id=0)
                job._fn(mv_feature_kn)
                
                # ========== Phase 2: Load K and MM1 with K NOC Polling ==========
                load_k_idx_barrier_r = (mv_set_barrier_r + 1) % 13
                load_k_cache_barrier_r = (mv_set_barrier_r + 2) % 13
                
                load_k_idx_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_kn, [load_k_idx_barrier_r], [])
                job._fn(load_k_idx_kn)
                
                load_k_cache_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_kn, [load_k_cache_barrier_r], [load_k_idx_barrier_r, mv_set_barrier_r])
                job._fn(load_k_cache_kn)
       
                # First MM1
                mm1_first_barrier_r = (load_k_cache_barrier_r + 1) % 13
                mm1_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=k_head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
                    round_idx=0
                )
                self.kp.set_barrier(mm1_kn, [mm1_first_barrier_r], [load_k_cache_barrier_r], [0], [], addr_id=9)
                job._fn(mm1_kn)
                
                # K NOC polling - use dynamic barriers
                k_current_barrier_r = mm1_first_barrier_r
                job.set_scalar_addr_id(9)
                
                for r in range(self.k_round_times):
                    noc_k_wait_barrier = k_current_barrier_r
                    noc_k_set_barrier = (k_current_barrier_r + 1) % 13
                    mm1_round_set_barrier = (k_current_barrier_r + 2) % 13
                    add_score_set_barrier = (k_current_barrier_r + 3) % 13
                    
                    noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_k_kn)
                    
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
                    
                    add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                    add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                    add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                    
                    # is_last_round: when r == k_round_times - 1, output fp16
                    is_last_round = (r == self.k_round_times - 1)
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
                
                k_end_inter_r = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
                k_end_internal_r = k_current_barrier_r
                job.scalar_wait(True, [k_end_inter_r])
                
                # ========== Phase 3: Mask and Softmax ==========
                gen_mask_barrier_r = (k_end_internal_r + 1) % 13
                softmax_barrier_r = (k_end_internal_r + 2) % 13
                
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
                self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier_r], [k_end_internal_r])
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
        
                # ========== Phase 4: Load V and MM2 with V NOC Polling ==========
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
                 
                # First MM2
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
                
                # V NOC polling - use dynamic barriers
                v_current_barrier_r = mm2_first_barrier_r
                for r in range(self.v_round_times):
                    noc_v_wait_barrier = v_current_barrier_r
                    noc_v_set_barrier = (v_current_barrier_r + 1) % 13
                    mm2_round_set_barrier = (v_current_barrier_r + 2) % 13
                    
                    noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                    self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                    job._fn(noc_v_kn)
                    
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
                
                v_end_inter_r = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
                v_end_internal_r = v_current_barrier_r
                job.scalar_wait(True, [v_end_inter_r])
                job.scalar_wait(False, [v_end_internal_r])
                
                # ========== Phase 5: Output NOC Polling (Reverse Q Round) ==========
                job.set_scalar_addr_id(14)
                job.scalar_set_inter_barrier([0])
                job.scalar_set([0])
                
                for r in range(self.q_round_times):
                    o_addr = loc_map.get('store_i_addr', 0)
                    
                    noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, local_seq_len, r, mode=False)
                    # noc_o r: wait [2*r], set [2*r+1]
                    self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13], 
                                       [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                    job._fn(noc_attn_o_kn)
                    
                    # scalar r: wait [2*r+1], set [2*(r+1)]
                    job.scalar_wait(False, [(2 * r + 1) % 13])
                    job.scalar_wait(True, [(2 * r + 1) % 13])
                    job.scalar_set([(2 * (r + 1)) % 13])
                    job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
                
                o_end_barrier_r = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
                job.scalar_wait(True, [o_end_barrier_r])
                
                # # ========== Phase 6: Read-before-write pattern for remain ==========
                preload_addr = (L2.L2_GROUP_NUM - 1) * L2.L2_GROUP_SIZE
                # Dynamic barriers for remain phase
                load_output_barrier = (o_end_barrier_r + 1) % 13
                dlt_move_barrier = (o_end_barrier_r + 2) % 13
                dlt_merge_barrier = (o_end_barrier_r + 3) % 13
                
                load_output_remain_kn = self.create_load_output_for_remain_kn(
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(load_output_remain_kn, [load_output_barrier], [o_end_barrier_r])
                job._fn(load_output_remain_kn)
             
                # Calculate actual remain and core tion
                actual_remain = cur_q_valid_len - remain_offset
                core_id = actual_remain // 16
                core_remain_len = actual_remain % 16
           
                # DLT merge logic
                with job._if(core_id == 0):
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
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
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr,
                        core_ids=[0]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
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
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr,
                        core_ids=[0, 1]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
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
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr,
                        core_ids=[0, 1, 2]
                    )
                    self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                    job._fn(move_kn)
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=3
                        )
                        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [dlt_move_barrier])
                        job.scalar_set([dlt_merge_barrier])
                
                # ========== Phase 7: Store Output ==========
                # Use parent class method (VarLenScheduler) for remain part
                store_output_kn = VarLenScheduler.create_store_output_kn(
                    self,
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len,
                    mode=False
                )
                self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier])
                job._fn(store_output_kn)
                
            
            job.scalar_wait(False, [13])
        with job._else():
            # Handle unaligned case: cur_q_len_sum % 4 != 0
            job._job(self.tiny_forward_allround_unaligned(job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
        
        return job

    def tiny_forward_allround_unaligned(self, job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill kernels for GQA AllRound TINY mode when cur_q_len_sum % 4 != 0.
        
        This handles the case where Q data is not aligned to 4-core boundary.
        Flow:
        1. Process first unaligned 4-element block (single core, no NOC polling)
        2. Process remaining 64-element blocks with full AllRound NOC polling
        3. Process remain part (if any) with AllRound NOC polling
        
        Args:
            job: SHJob instance to add kernels to
            loc_map: Memory location map
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            cur_q_len_sum: Cumulative sum of q_lengths (not aligned to 4)
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing AllRound unaligned prefill kernels
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        
        # Calculate K and V head dimensions based on qkv_pertile_heads
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        
        # Calculate base addresses (4-aligned)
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
        
        # ==================== Phase 1: First unaligned 4-element block with AllRound ====================
        # 4-element block also needs full NOC polling for GQA AllRound
        
        offset = cur_q_len_sum % 4
        actual_remain = TernaryOp(cur_q_valid_len, 4 - offset, '<', cur_q_valid_len, 4 - offset)
        first_seq_len = 4  # First block is 4 elements
        
        # ========== Phase 1.1: Load Q and Q NOC Polling ==========
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=first_seq_len
        )
        self.kp.set_barrier(load_q_kn, [0], [13], [0], [], addr_id=14)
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
        q_end_barrier_1 = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        mv_set_barrier_1 = (q_end_barrier_1 + 1) % 13
        mv_feature_kn = self.create_mv_feature_kn(
            src_addr=loc_map['dlt_q_i'],
            dst_addr=loc_map['Q_addr'],
            seq_length=first_seq_len,
            cores=1  # Single core for 4-element block
        )
        self.kp.set_barrier(mv_feature_kn, [mv_set_barrier_1], [q_end_barrier_1],
                           [], [q_end_barrier_1], addr_id=0)
        job._fn(mv_feature_kn)
        
        # ========== Phase 1.2: Load K and MM1 with K NOC Polling ==========
        load_k_idx_barrier_1 = (mv_set_barrier_1 + 1) % 13
        load_k_cache_barrier_1 = (mv_set_barrier_1 + 2) % 13
        
        load_k_idx_kn = self.create_load_k_idx_kn(
            tcm_addr=k_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_idx_kn, [load_k_idx_barrier_1], [])
        job._fn(load_k_idx_kn)
        
        load_k_cache_kn = self.create_load_k_cache_kn(
            l2_addr=loc_map['K_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_k_cache_kn, [load_k_cache_barrier_1], [load_k_idx_barrier_1, mv_set_barrier_1])
        job._fn(load_k_cache_kn)
        
        # First MM1
        mm1_first_barrier_1 = (load_k_cache_barrier_1 + 1) % 13
        mm1_kn = self.create_mm1_kn(
            m=first_seq_len,
            k=k_head_dim,
            n=kv_len,
            f_addr=loc_map['Q_addr'],
            w_addr=loc_map['K_addr'],
            o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
            cores=1
        )
        self.kp.set_barrier(mm1_kn, [mm1_first_barrier_1], [load_k_cache_barrier_1], [0], [], addr_id=9)
        job._fn(mm1_kn)
        
        # K NOC polling
        k_current_barrier_1 = mm1_first_barrier_1
        job.set_scalar_addr_id(9)
        
        for r in range(self.k_round_times):
            noc_k_wait_barrier = k_current_barrier_1
            noc_k_set_barrier = (k_current_barrier_1 + 1) % 13
            mm1_round_set_barrier = (k_current_barrier_1 + 2) % 13
            add_score_set_barrier = (k_current_barrier_1 + 3) % 13
            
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
            
            k_current_barrier_1 = add_score_set_barrier
        
        k_end_inter_1 = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        k_end_internal_1 = k_current_barrier_1
        job.scalar_wait(True, [k_end_inter_1])
        
        # ========== Phase 1.3: Mask and Softmax ==========
        gen_mask_barrier_1 = (k_end_internal_1 + 1) % 13
        softmax_barrier_1 = (k_end_internal_1 + 2) % 13
        
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        gen_mask_kn = self.create_gen_mask_kn(
            mask_addr=loc_map['mask_addr'] + offset * ((cur_kv_valid_len + 63) // 64 * 64) * 2,
            kv_len=kv_len,
            block_idx=0,
            local_seq_len=first_seq_len,
            core_ids=range(1),
            prefix_len=prefix_len
        )
        self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier_1], [k_end_internal_1])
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
        self.kp.set_barrier(softmax_kn, [softmax_barrier_1], [gen_mask_barrier_1])
        job._fn(softmax_kn)
        
        # ========== Phase 1.4: Load V and MM2 with V NOC Polling ==========
        load_v_idx_barrier_1 = (softmax_barrier_1 + 1) % 13
        load_v_cache_barrier_1 = (softmax_barrier_1 + 2) % 13
        mm2_first_barrier_1 = (softmax_barrier_1 + 3) % 13
        
        load_v_idx_kn = self.create_load_v_idx_kn(
            tcm_addr=v_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_idx_kn, [load_v_idx_barrier_1], [])
        job._fn(load_v_idx_kn)
        
        load_v_cache_kn = self.create_load_v_cache_kn(
            l2_addr=loc_map['V_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_cache_kn, [load_v_cache_barrier_1], [load_v_idx_barrier_1, softmax_barrier_1])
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
        self.kp.set_barrier(mm2_kn, [mm2_first_barrier_1], [load_v_cache_barrier_1], [0], [], addr_id=9)
        job._fn(mm2_kn)
    
        # V NOC polling
        v_current_barrier_1 = mm2_first_barrier_1
     
        for r in range(self.v_round_times):
            noc_v_wait_barrier = v_current_barrier_1
            noc_v_set_barrier = (v_current_barrier_1 + 1) % 13
            mm2_round_set_barrier = (v_current_barrier_1 + 2) % 13
            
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
            
            v_current_barrier_1 = mm2_round_set_barrier
        
        v_end_inter_1 = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        v_end_internal_1 = v_current_barrier_1
        job.scalar_wait(True, [v_end_inter_1])
        job.scalar_wait(False, [v_end_internal_1])
        
        # ========== Phase 1.5: Output NOC Polling ==========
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
        
        o_end_barrier_1 = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        job.scalar_wait(True, [o_end_barrier_1])
        
        # ========== Phase 1.6: Read-before-write and Store Output ==========
        preload_addr = (L2.L2_GROUP_NUM - 1) * L2.L2_GROUP_SIZE
        load_output_barrier_1 = (o_end_barrier_1 + 1) % 13
        dlt_merge_barrier_1 = (o_end_barrier_1 + 2) % 13
        
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=first_seq_len
        )
        self.kp.set_barrier(load_output_remain_kn, [load_output_barrier_1], [o_end_barrier_1])
        job._fn(load_output_remain_kn)
       
        # DLT merge valid output with preloaded data
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
            dst_addr=preload_addr,
            core_remain_len=actual_remain,
            core_id=0,
            src_offset=offset,
            dst_offset=offset,
            mode=False,
        )
        self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_1], [load_output_barrier_1])
        job._fn(dlt_merge_kn)
     
        # Store output
        store_output_kn = VarLenScheduler.create_store_output_kn(
            self,
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=first_seq_len,
            mode=False
        )
        self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier_1])
        job._fn(store_output_kn)
        
        # ==================== Phase 2: Remaining 64-element blocks with AllRound ====================
        remaining_len = cur_q_valid_len - actual_remain
        new_q_base = q_base_addr + 4 * 16 * q_ele_bytes
        new_o_base = o_base_addr + 4 * 16 * q_ele_bytes
        local_seq_len = 64
        
        i = Var('i', dtype=SHType.int32)
        job._var_init(i, SHType.int32, 0)
        with job._initial_for(i, i < remaining_len // local_seq_len, 1):
            # ========== Phase 2.1: Load Q and Q NOC Polling ==========
            load_q_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_q_kn, [0], [13], [0], [], addr_id=14)
            job._fn(load_q_kn)
            
            # Q NOC polling rounds
            job.set_scalar_addr_id(14)
            for r in range(self.q_round_times):
                noc_q_kn = self.create_noc_q_kn(
                    q_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    round_id=r
                )
                self.kp.set_barrier(noc_q_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                job._fn(noc_q_kn)
                
                job.scalar_wait(False, [(2 * r + 1) % 13])
                job.scalar_wait(True, [(2 * r + 1) % 13])
                job.scalar_set([(2 * (r + 1)) % 13])
                job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
            
            # mv_feature kernel
            q_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
            mv_set_barrier = (q_end_barrier + 1) % 13
            mv_feature_kn = self.create_mv_feature_kn(
                src_addr=loc_map['dlt_q_i'],
                dst_addr=loc_map['Q_addr'],
                seq_length=local_seq_len,
                cores=L2.CORE_NUM
            )
            self.kp.set_barrier(mv_feature_kn, [mv_set_barrier], [q_end_barrier],
                               [], [q_end_barrier], addr_id=0)
            job._fn(mv_feature_kn)
            
            # ========== Phase 2.2: Load K and MM1 with K NOC Polling ==========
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
                m=local_seq_len,
                k=k_head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0)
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
                
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                
                is_last_round = (r == self.k_round_times - 1)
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
            
            k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
            k_end_internal = k_current_barrier
            job.scalar_wait(True, [k_end_inter])
            
            # ========== Phase 2.3: Mask and Softmax ==========
            gen_mask_barrier = (k_end_internal + 1) % 13
            softmax_barrier = (k_end_internal + 2) % 13
            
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
            self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier], [k_end_internal])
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
            
            # ========== Phase 2.4: Load V and MM2 with V NOC Polling ==========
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
                m=local_seq_len,
                k=kv_len,
                n=v_head_dim,
                f_addr=softmax_dst,
                w_addr=loc_map['V_addr'],
                o_addr=loc_map.get('ofeature_mm_2', 0)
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
            
            v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
            v_end_internal = v_current_barrier
            job.scalar_wait(True, [v_end_inter])
            job.scalar_wait(False, [v_end_internal])
            
            # ========== Phase 2.5: Output NOC Polling ==========
            job.set_scalar_addr_id(14)
            job.scalar_set_inter_barrier([0])
            job.scalar_set([0])
            
            for r in range(self.q_round_times):
                o_addr = loc_map.get('store_i_addr', 0)
                
                noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, local_seq_len, r)
                self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                job._fn(noc_attn_o_kn)
                
                job.scalar_wait(False, [(2 * r + 1) % 13])
                job.scalar_wait(True, [(2 * r + 1) % 13])
                job.scalar_set([(2 * (r + 1)) % 13])
                job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
            
            o_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
            job.scalar_wait(True, [o_end_barrier])
            
            # ========== Phase 2.6: Store Output ==========
            store_output_kn = self.create_store_output_kn(
                tcm_addr=new_o_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                seq_length=local_seq_len
            )
            self.kp.set_barrier(store_output_kn, [13], [o_end_barrier])
            job._fn(store_output_kn)
        
        # ==================== Phase 3: Remain part (if any) ====================
        full_blocks = remaining_len // local_seq_len
        remain_len = remaining_len % local_seq_len
        
        with job._if(remain_len != 0):
            remain_offset = full_blocks * local_seq_len
            
            # ========== Phase 3.1: Load Q and Q NOC Polling ==========
            load_q_remain_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(load_q_remain_kn, [0], [13], [0], [], addr_id=14)
            job._fn(load_q_remain_kn)
            
            # Q NOC polling
            job.set_scalar_addr_id(14)
            for r in range(self.q_round_times):
                noc_q_kn = self.create_noc_q_kn(
                    q_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    round_id=r,
                    mode=False
                )
                self.kp.set_barrier(noc_q_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                job._fn(noc_q_kn)
                
                job.scalar_wait(False, [(2 * r + 1) % 13])
                job.scalar_wait(True, [(2 * r + 1) % 13])
                job.scalar_set([(2 * (r + 1)) % 13])
                job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
            
            # mv_feature
            q_end_barrier_r = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
            mv_set_barrier_r = (q_end_barrier_r + 1) % 13
            mv_feature_kn = self.create_mv_feature_kn(
                src_addr=loc_map['dlt_q_i'],
                dst_addr=loc_map['Q_addr'],
                seq_length=local_seq_len,
                cores=L2.CORE_NUM
            )
            self.kp.set_barrier(mv_feature_kn, [mv_set_barrier_r], [q_end_barrier_r],
                               [], [q_end_barrier_r], addr_id=0)
            job._fn(mv_feature_kn)
            
            # ========== Phase 3.2: Load K and MM1 with K NOC Polling ==========
            load_k_idx_barrier_r = (mv_set_barrier_r + 1) % 13
            load_k_cache_barrier_r = (mv_set_barrier_r + 2) % 13
            
            load_k_idx_kn = self.create_load_k_idx_kn(
                tcm_addr=k_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_idx_kn, [load_k_idx_barrier_r], [])
            job._fn(load_k_idx_kn)
            
            load_k_cache_kn = self.create_load_k_cache_kn(
                l2_addr=loc_map['K_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_cache_kn, [load_k_cache_barrier_r], [load_k_idx_barrier_r, mv_set_barrier_r])
            job._fn(load_k_cache_kn)
            
            # First MM1
            mm1_first_barrier_r = (load_k_cache_barrier_r + 1) % 13
            mm1_kn = self.create_mm1_kn(
                m=local_seq_len,
                k=k_head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', [0])[0] if isinstance(loc_map.get('ofeature_mm_1'), list) else loc_map.get('ofeature_mm_1', 0),
                round_idx=0
            )
            self.kp.set_barrier(mm1_kn, [mm1_first_barrier_r], [load_k_cache_barrier_r], [0], [], addr_id=9)
            job._fn(mm1_kn)
            
            # K NOC polling
            k_current_barrier_r = mm1_first_barrier_r
            job.set_scalar_addr_id(9)
            
            for r in range(self.k_round_times):
                noc_k_wait_barrier = k_current_barrier_r
                noc_k_set_barrier = (k_current_barrier_r + 1) % 13
                mm1_round_set_barrier = (k_current_barrier_r + 2) % 13
                add_score_set_barrier = (k_current_barrier_r + 3) % 13
                
                noc_k_kn = self.create_noc_k_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_k_kn, [noc_k_set_barrier], [noc_k_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_k_kn)
                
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
                
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else loc_map.get('ofeature_mm_1', 0)
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else loc_map.get('ofeature_mm_1', 0)
                
                is_last_round = (r == self.k_round_times - 1)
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
            
            k_end_inter_r = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
            k_end_internal_r = k_current_barrier_r
            job.scalar_wait(True, [k_end_inter_r])
            
            # ========== Phase 3.3: Mask and Softmax ==========
            gen_mask_barrier_r = (k_end_internal_r + 1) % 13
            softmax_barrier_r = (k_end_internal_r + 2) % 13
            
            # For chunk prefill, prefix_len = kv_len - q_len
            prefix_len = cur_kv_valid_len - cur_q_valid_len
            gen_mask_kn = self.create_gen_mask_kn(
                mask_addr=loc_map.get('mask_addr', 0),
                kv_len=kv_len,
                block_idx=full_blocks,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                mode=False,
                offset=actual_remain,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(gen_mask_kn, [gen_mask_barrier_r], [k_end_internal_r])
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
            
            # ========== Phase 3.4: Load V and MM2 with V NOC Polling ==========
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
            
            # First MM2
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
            for r in range(self.v_round_times):
                noc_v_wait_barrier = v_current_barrier_r
                noc_v_set_barrier = (v_current_barrier_r + 1) % 13
                mm2_round_set_barrier = (v_current_barrier_r + 2) % 13
                
                noc_v_kn = self.create_noc_v_kn(loc_map, kv_len, r)
                self.kp.set_barrier(noc_v_kn, [noc_v_set_barrier], [noc_v_wait_barrier],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
                job._fn(noc_v_kn)
                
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
            
            v_end_inter_r = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
            v_end_internal_r = v_current_barrier_r
            job.scalar_wait(True, [v_end_inter_r])
            job.scalar_wait(False, [v_end_internal_r])
            
            # ========== Phase 3.5: Output NOC Polling ==========
            job.set_scalar_addr_id(14)
            job.scalar_set_inter_barrier([0])
            job.scalar_set([0])
            
            for r in range(self.q_round_times):
                o_addr = loc_map.get('store_i_addr', 0)
                
                noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, local_seq_len, r, mode=False)
                self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                                   [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
                job._fn(noc_attn_o_kn)
                
                job.scalar_wait(False, [(2 * r + 1) % 13])
                job.scalar_wait(True, [(2 * r + 1) % 13])
                job.scalar_set([(2 * (r + 1)) % 13])
                job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
            
            o_end_barrier_r = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
            job.scalar_wait(True, [o_end_barrier_r])
            
            # ========== Phase 3.6: Read-before-write pattern for remain ==========
            preload_addr_r = (L2.L2_GROUP_NUM - 1) * L2.L2_GROUP_SIZE
            load_output_barrier_r = (o_end_barrier_r + 1) % 13
            dlt_move_barrier_r = (o_end_barrier_r + 2) % 13
            dlt_merge_barrier_r = (o_end_barrier_r + 3) % 13
            
            load_output_remain_kn = self.create_load_output_for_remain_kn(
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=preload_addr_r,
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_output_remain_kn, [load_output_barrier_r], [o_end_barrier_r])
            job._fn(load_output_remain_kn)
            
            # Calculate core_id and core_remain_len
            core_id = remain_len // 16
            core_remain_len = remain_len % 16
            
            # DLT merge logic
            with job._if(core_id == 0):
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr_r,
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
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr_r,
                    core_ids=[0]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier_r], [load_output_barrier_r])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr_r,
                        core_remain_len=core_remain_len,
                        core_id=1
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier_r])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier_r])
                    job.scalar_set([dlt_merge_barrier_r])
            
            with job._elif(core_id == 2):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr_r,
                    core_ids=[0, 1]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier_r], [load_output_barrier_r])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr_r,
                        core_remain_len=core_remain_len,
                        core_id=2
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier_r])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier_r])
                    job.scalar_set([dlt_merge_barrier_r])
            
            with job._elif(core_id == 3):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr_r,
                    core_ids=[0, 1, 2]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier_r], [load_output_barrier_r])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr_r,
                        core_remain_len=core_remain_len,
                        core_id=3
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier_r], [dlt_move_barrier_r])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier_r])
                    job.scalar_set([dlt_merge_barrier_r])
            
            # ========== Phase 3.7: Store Output ==========
            store_output_kn = VarLenScheduler.create_store_output_kn(
                self,
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=preload_addr_r,
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier_r])
            job._fn(store_output_kn)
        
        job.scalar_wait(False, [13])
        
        return job

    def tiny_forward(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Override tiny_forward to use AllRound implementation.
        When kv_len >= 512, use Flash Attention for better performance.
        """
        job = SHJob()
        # Use Flash Attention when kv_len >= 512
        with job._if(((cur_kv_valid_len + 15) // 16 * 16) >= 512):
            job._job(self.flash_tiny_forward_allround(loc_map, cur_q_valid_len, cur_kv_valid_len,
                                                       cur_q_len_sum, cur_kv_len_sum))
        with job._else():
            job._job(self.tiny_forward_allround(loc_map, cur_q_valid_len, cur_kv_valid_len,
                                                 cur_q_len_sum, cur_kv_len_sum))
        return job
    
    def flash_tiny_forward_allround(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Flash Attention version of tiny_forward_allround with proper KV tiling.
        
        Follows GQARoundFlashScheduler pattern:
        - KV tiling: process KV in tilings, each tiling has K NOC polling and V NOC polling inside
        - prologue: handle first 2 KV tilings (tiling 0 and tiling 1)
        - pipeline: use _for loop to handle remaining KV tilings (2 tilings per iteration)
        - epilogue: handle remain and final div/store
        
        Currently only prologue is implemented for testing.
        """
        job = SHJob()
        
        # Helper to get address from loc_map (handle list or int)
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Setup parameters
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        
        # Calculate base addresses
        head_no = Var("head_no", dtype=SHType.int32)
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # KV tiling parameters
        local_seq_len = 64  # Fixed local_seq_len for flash attention
        kv_tiling_blocks = 8  # 8 blocks = 128 tokens per KV tiling
        kv_tiling_len = kv_tiling_blocks * 16  # = 128
        
        # Initialize group communication rings for K/V NOC polling
        job._group_init(self.k_round_times + 1)
        job._re_group(self.q_round_times + 1)
        
        job.scalar_set([13])
        
        # Check alignment
        with job._if(cur_q_len_sum % 4 == 0):
            full_blocks = cur_q_valid_len // local_seq_len
            q_loop = Var('q_loop', dtype=SHType.int32)
            
            # Calculate total KV tiling number
            # First ceil16 align kv_valid_len, then floor divide by kv_tiling_len
            aligned_kv_len = (cur_kv_valid_len + 15) // 16 * 16
            kv_tiling_num = aligned_kv_len // kv_tiling_len
            
            # Process 128-element Q blocks
            with job._for(q_loop, 0, q_loop < full_blocks, 1):
                q_offset = q_loop * local_seq_len
                
                # ========== Call fa_prologue for KV tiling 0 and tiling 1 ==========
                job, last_barrier = self.fa_prologue(
                    job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, q_offset, cur_q_valid_len, cur_kv_valid_len, local_seq_len
                )
                
                # ========== Call fa_pipeline for remaining KV tilings (tiling 2 onwards) ==========
                job, last_barrier = self.fa_pipeline(
                    job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, q_offset, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len, local_seq_len
                )

                # # ========== Call fa_epilogue_entry for final processing (includes O NOC polling and store) ==========
                job = self.fa_epilogue_entry(
                    job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                    q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                    k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len
                )

          
            # Handle Q remain (if cur_q_valid_len % local_seq_len != 0)
            remain_len = cur_q_valid_len - full_blocks * local_seq_len
            with job._if(remain_len != 0):
                remain_q_offset = full_blocks * local_seq_len
                
                # ========== Call fa_prologue for remain Q block ==========
                job, last_barrier = self.fa_prologue(
                    job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, remain_q_offset, cur_q_valid_len, cur_kv_valid_len, 64, q_mode=False
                )
          
                # ========== Call fa_pipeline for remain Q block ==========
                job, last_barrier = self.fa_pipeline(
                    job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
                    kv_tiling_blocks, remain_q_offset, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len, 64, q_mode=False
                )
     
                # ========== Call fa_epilogue_entry for remain Q block ==========
                job = self.fa_epilogue_entry(
                    job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                    remain_q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                    k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=64, remain_len=remain_len, q_mode=False
                )
                
            job.scalar_wait(False, [13])
        
        with job._else():
            # Unaligned case: cur_q_len_sum % 4 != 0
            offset = cur_q_len_sum % 4
            actual_remain = TernaryOp(cur_q_valid_len, 4 - offset, '<', cur_q_valid_len, 4 - offset)
            first_seq_len = 4

            # Calculate total KV tiling number
            aligned_kv_len = (cur_kv_valid_len + 15) // 16 * 16
            kv_tiling_num = aligned_kv_len // kv_tiling_len

            # ========== First unaligned 4-element block ==========
            # seq_len=4 uses dedicated single-core path in kernels.
            job, last_barrier = self.fa_prologue_unaligned(
                job, loc_map, q_base_addr, k_idx_tcm_addr, v_idx_tcm_addr,
                kv_tiling_blocks, 0, cur_q_valid_len, cur_kv_valid_len, first_seq_len, q_base_offset=offset
            )

            job, last_barrier = self.fa_pipeline_unaligned(
                job, loc_map, k_idx_tcm_addr, v_idx_tcm_addr,
                kv_tiling_blocks, 0, last_barrier, kv_tiling_num, cur_q_valid_len, cur_kv_valid_len, first_seq_len, q_base_offset=offset
            )

            job = self.unaligned_fa_epilogue_entry(
                job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                0, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=first_seq_len,
                remain_len=actual_remain, remain_offset=offset
            )
            job.scalar_wait(False, [13])
        return job

    def unaligned_fa_epilogue_entry(self, job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                    q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                                    k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=4, remain_len=None, remain_offset=0):
        """
        Flash epilogue entry for unaligned (cur_q_len_sum % 4 != 0) first block.
        Reuse unified fa_epilogue_entry remain logic directly.
        """
        return self.fa_epilogue_entry(
            job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
            q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
            k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=local_seq_len,
            remain_len=remain_len, remain_offset=remain_offset
        )

    def fa_epilogue_entry(self, job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                          q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                          k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=64, remain_len=None, remain_offset=None, q_mode=True):
        """
        Flash Attention epilogue entry point.
        
        This is the unified entry function for epilogue processing. It handles 4 cases
        based on two conditions:
        1. KV tiling has remain or not (cur_kv_valid_len % kv_tiling_len != 0)
        2. KV tiling number is odd or even (kv_tiling_num % 2)
        
        The 4 cases are:
        - Case 1: has_remain + odd  -> epilogue_remain_odd
        - Case 2: has_remain + even -> epilogue_remain_even (epilogue_even_remain)
        - Case 3: no_remain + odd   -> epilogue_no_remain_odd
        - Case 4: no_remain + even  -> epilogue_no_remain_even
        
        This function also includes O NOC polling and Store output at the end,
        so all epilogue processing is unified in one place.
        
        Args:
            job: SHJob instance (continued from pipeline)
            loc_map: Memory location map
            last_barrier: Last barrier from pipeline
            kv_tiling_num: Total number of KV tilings
            kv_tiling_blocks: Number of blocks per KV tiling
            q_offset: Q offset for current Q block
            o_base_addr: Output base address in TCM
            q_ele_bytes: Element bytes for Q/O tensors
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            k_idx_tcm_addr: K index TCM address
            v_idx_tcm_addr: V index TCM address
            local_seq_len: Local sequence length for Q block (default 64)
            
        Returns:
            job: Updated SHJob
        """
        kv_tiling_len = kv_tiling_blocks * 16
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Get output L2 address (same for all branches)
        ofeature_mm_2_base = get_addr('ofeature_mm_2', group_addr(0))
        o_l2_addr = loc_map.get('store_i_addr', ofeature_mm_2_base)
        
        # First level: check if KV tiling has remain
        cur_kv_align_len = (cur_kv_valid_len + 15) // 16 * 16
        with job._if(cur_kv_align_len % kv_tiling_len != 0):
            # Has KV remain - need to process remain KV tiling
            # Second level: check kv_tiling_num parity
            with job._if(kv_tiling_num % 2 == 1):
                # Case 1: has_remain + odd
                sub_job, v2t_barrier = self.fa_epilogue_remain_odd(loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                                                    q_offset, cur_q_valid_len, cur_kv_valid_len,
                                                                    k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len, q_mode=q_mode)
                job._job(sub_job)
            with job._else():
                # Case 2: has_remain + even
                sub_job, v2t_barrier = self.fa_epilogue_remain_even(loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                                                     q_offset, cur_q_valid_len, cur_kv_valid_len,
                                                                     k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len, q_mode=q_mode)
                job._job(sub_job)
        with job._else():
            # No KV remain - direct final V processing
            # Second level: check kv_tiling_num parity
            with job._if(kv_tiling_num % 2 == 1):
                # Case 3: no_remain + odd
                sub_job, v2t_barrier = self.fa_epilogue_no_remain_odd(loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                                                       q_offset, cur_q_valid_len, cur_kv_valid_len,
                                                                       k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len, q_mode=q_mode)
                job._job(sub_job)
            with job._else():
                # Case 4: no_remain + even
                sub_job, v2t_barrier = self.fa_epilogue_no_remain_even(loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                                                      v_idx_tcm_addr, local_seq_len)
                job._job(sub_job)
        
        # Wait for epilogue branch to complete (barrier from epilogue V2T)
        job.scalar_wait(False, [v2t_barrier])
        
        # ========== Output NOC Polling (Reverse Q Round) ==========
        job.set_scalar_addr_id(14)
        job.scalar_set_inter_barrier([0])
        job.scalar_set([0])
        
        for r in range(self.q_round_times):
            o_addr = loc_map.get('store_i_addr', o_l2_addr)
            noc_attn_o_kn = self.create_noc_attn_o_kn(o_addr, local_seq_len, r)
            self.kp.set_barrier(noc_attn_o_kn, [(2 * r + 1) % 13], [(2 * r) % 13],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=13)
            job._fn(noc_attn_o_kn)
            
            job.scalar_wait(False, [(2 * r + 1) % 13])
            job.scalar_wait(True, [(2 * r + 1) % 13])
            job.scalar_set([(2 * (r + 1)) % 13])
            job.scalar_set_inter_barrier([(2 * (r + 1)) % 13])
        
        # Wait for last O NOC polling
        o_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        job.scalar_wait(True, [o_end_barrier])
        
        # ========== Store output after O NOC polling ==========
        if remain_len is None:
            store_output_kn = self.create_store_output_kn(
                tcm_addr=o_base_addr + q_offset * 16 * q_ele_bytes,
                l2_addr=o_l2_addr,
                seq_length=local_seq_len,
                mode=True
            )
            self.kp.set_barrier(store_output_kn, [13], [o_end_barrier])
            job._fn(store_output_kn)
        else:
            # Read-before-write for remain: preserve invalid elements
            preload_addr = (L2.L2_GROUP_NUM - 1) * L2.L2_GROUP_SIZE
            load_output_barrier = (o_end_barrier + 1) % 13
            dlt_move_barrier = (o_end_barrier + 2) % 13
            dlt_merge_barrier = (o_end_barrier + 3) % 13

            load_output_remain_kn = self.create_load_output_for_remain_kn(
                tcm_addr=o_base_addr + q_offset * 16 * q_ele_bytes,
                l2_addr=preload_addr,
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_output_remain_kn, [load_output_barrier], [o_end_barrier])
            job._fn(load_output_remain_kn)

            # Unaligned first 4-token block uses dedicated remain merge semantics.
            # Do not use 64-token (/16 core) split logic here.
            if isinstance(local_seq_len, int) and local_seq_len == 4 and remain_offset is not None:
                dlt_merge_kn = self.create_dlt_merge_remain_kn(
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr,
                    core_remain_len=remain_len,
                    core_id=0,
                    src_offset=remain_offset,
                    dst_offset=remain_offset,
                    mode=False,
                )
                self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [load_output_barrier])
                job._fn(dlt_merge_kn)

                store_output_kn = VarLenScheduler.create_store_output_kn(
                    self,
                    tcm_addr=o_base_addr + q_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len,
                    mode=False
                )
                self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier])
                job._fn(store_output_kn)
                return job

            # Calculate core_id and core_remain_len
            core_id = remain_len // 16
            core_remain_len = remain_len % 16

            # DLT merge logic (same pattern as tiny_forward_allround remain)
            with job._if(core_id == 0):
                with job._if(core_remain_len != 0):
                    if remain_offset is None:
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=0
                        )
                    else:
                        # Unaligned first block: apply offset within the 4-element block
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=0,
                            src_offset=remain_offset,
                            dst_offset=remain_offset,
                            mode=False,
                        )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [load_output_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [load_output_barrier])
                    job.scalar_set([dlt_merge_barrier])

            with job._elif(core_id == 1):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr,
                    core_ids=[0]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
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
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr,
                    core_ids=[0, 1]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=2
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier])
                    job.scalar_set([dlt_merge_barrier])

            with job._else():
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                    dst_addr=preload_addr,
                    core_ids=[0, 1, 2]
                )
                self.kp.set_barrier(move_kn, [dlt_move_barrier], [load_output_barrier])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('store_i_addr', loc_map.get('ofeature_mm_2', 0)),
                        dst_addr=preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=3
                    )
                    self.kp.set_barrier(dlt_merge_kn, [dlt_merge_barrier], [dlt_move_barrier])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [dlt_move_barrier])
                    job.scalar_set([dlt_merge_barrier])

            store_output_kn = VarLenScheduler.create_store_output_kn(
                self,
                tcm_addr=o_base_addr + q_offset * 16 * q_ele_bytes,
                l2_addr=preload_addr,
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(store_output_kn, [13], [dlt_merge_barrier])
            job._fn(store_output_kn)
        
        return job
    
    def fa_epilogue_remain_odd(self, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                               q_offset, cur_q_valid_len, cur_kv_valid_len,
                               k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=64, q_mode=True):
        """
        Flash Attention epilogue: has KV remain + kv_tiling_num is odd.
        
        Corresponds to GQARoundFlashScheduler.epilogue_remain when loop_times_list[1] % 2 == 1.
        After pipeline odd iteration, need to process remain KV tiling.
        
        Key requirement (same as fa_scheduler.py epilogue_remain odd-branch):
        - flush one NORMAL tiling (the previous odd tiling's V path)
        - process one NORMAL full tiling (tail even tiling K-side + online update + V-side)
        - then process one REMAIN tiling (partial KV, K-side + online update + V-side)
        
        Returns:
            inner_job: Updated SHJob
            o_end_barrier: Final barrier after epilogue
        """
        kv_tiling_len = kv_tiling_blocks * 16
        aligned_kv_len = (cur_kv_valid_len + 15) // 16 * 16
        remain_kv_len = aligned_kv_len % kv_tiling_len
        remain_kv_blocks = remain_kv_len // 16

        inner_job = SHJob()

        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        remain_kv_len = remain_kv_blocks * 16

        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val

        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)

        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))
        mask_add_o_addr = get_addr('mask_add_o', group_addr(4))
        scale_o_addr = get_addr('scale_o', group_addr(4.75))
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        odd_P_addr = get_addr('odd_P', get_addr('P_next', group_addr(3)))
        even_P_addr = get_addr('even_P', get_addr('P_next', group_addr(3)))
        even_O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))
        odd_O_tmp_addr = get_addr('odd_O_tmp', group_addr(3.5))

        even_m_i_addr = get_addr('even_m_i', group_addr(1.5))
        even_max_o_addr = get_addr('even_max_o', even_m_i_addr)
        odd_max_o_addr = get_addr('odd_max_o', get_addr('odd_m_i', group_addr(0.5)))
        rdm_tmp_addr = get_addr('rdm_tmp', group_addr(2.5))

        even_l_i_addr = get_addr('even_l_i', group_addr(1.75))
        odd_l_tmp_addr = get_addr('odd_l_tmp', group_addr(2.75))
        odd_l_i_addr = get_addr('odd_l_i', group_addr(0.625))
        even_l_tmp_addr = get_addr('even_l_tmp', group_addr(2.75))

        even_O_i_addr = get_addr('even_O_i', group_addr(7))
        odd_O_i_addr = get_addr('odd_O_i', group_addr(6.5))

        # Full-tiling tail indices (kv_tiling_num counts ONLY full tilings)
        tail_tiling_idx = kv_tiling_num - 1  # even (since kv_tiling_num is odd)
        prev_odd_tiling_idx = tail_tiling_idx - 1  # odd, whose V/MM2 is not flushed by pipeline
        tail_kv_offset = tail_tiling_idx * kv_tiling_len
        remain_kv_offset = kv_tiling_num * kv_tiling_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len

        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores

        # ================================================================
        # Phase 0: Flush previous odd tiling V/MM2 (NORMAL)
        #   even_P -> V -> O_tmp
        # ================================================================
        inner_job.scalar_wait(False, [last_barrier])
        inner_job.scalar_set([0])

        v2t_prev_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_prev_kn, [1], [0])
        inner_job._fn(v2t_prev_kn)

        v_idx_offset_prev = prev_odd_tiling_idx * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_prev_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset_prev, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_prev_kn, [2], [])
        inner_job._fn(load_v_idx_prev_kn)

        load_v_cache_prev_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_prev_kn, [3], [2, 1])
        inner_job._fn(load_v_cache_prev_kn)

        mm2_prev_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                            loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_prev_kn, [4], [3], [0], [], addr_id=8)
        inner_job._fn(mm2_prev_kn)

        v_noc_barrier_prev = 4
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = (v_noc_barrier_prev + 1 + r * 2) % 13
            mm2_r_barrier = (v_noc_barrier_prev + 2 + r * 2) % 13

            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier_prev],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)

            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier_prev = mm2_r_barrier

        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        t2v_prev_barrier = (v_noc_barrier_prev + 1) % 13
        t2v_prev_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_prev_kn, [t2v_prev_barrier], [v_noc_barrier_prev], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_prev_kn)

        # ================================================================
        # Phase 1: Tail full tiling K-side (NORMAL) + online update (even->odd)
        #   K(tail) -> odd_P/odd_l_tmp/odd_max_o, then update odd_l_i/odd_O_i using O_tmp from Phase0
        # ================================================================
        inner_job.set_scalar_addr_id(0)
        inner_job.scalar_wait(False, [t2v_prev_barrier])
        inner_job.scalar_set([0])

        k_idx_offset_tail = tail_tiling_idx * kv_tiling_blocks * self.i_list[3].ele_bytes
        load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset_tail, kv_tiling_blocks)
        self.kp.set_barrier(load_k_idx_kn, [1], [0])
        inner_job._fn(load_k_idx_kn)

        load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        inner_job._fn(load_k_cache_kn)

        fill_inf_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_kn, [3], [2])
        inner_job._fn(fill_inf_kn)

        overwrite_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_offset % local_seq_len,
            kv_offset=tail_kv_offset,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_kn, [4], [3])
        inner_job._fn(overwrite_kn)

        mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                    loc_map['K_addr'], ofeature_mm_1_base)
        self.kp.set_barrier(mm1_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm1_kn)

        add_score_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.k_round_times):
            noc_k_barrier = 6 + (r * 3) % 6
            mm1_r_barrier = 7 + (r * 3) % 6
            add_score_r_barrier = 8 + (r * 3) % 6

            noc_k_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [add_score_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_k_kn)

            weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                          weight_addr, ofeature_addr, r + 1)
            self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier], [], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm1_r_kn)

            is_last_round = (r == self.k_round_times - 1)
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
            self.kp.set_barrier(add_score_kn, [add_score_r_barrier], [mm1_r_barrier],
                               [(2 * (r + 1)) % 13], [], addr_id=8)
            inner_job._fn(add_score_kn)
            add_score_barrier = add_score_r_barrier

        k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        inner_job.scalar_wait(True, [k_end_inter])

        mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
        mulsadd_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                            local_seq_len, kv_tiling_len)
        self.kp.set_barrier(mulsadd_kn, [0], [add_score_barrier])
        inner_job._fn(mulsadd_kn)

        rdm_kn = self.create_rdm_kn(mask_add_o_addr, rdm_tmp_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rdm_kn, [], [0])
        inner_job._fn(rdm_kn)

        max_kn = self.create_max_kn(rdm_tmp_addr, even_m_i_addr, odd_max_o_addr, local_seq_len)
        self.kp.set_barrier(max_kn, [1], [])
        inner_job._fn(max_kn)

        subexp_kn = self.create_subexp_kn(mask_add_o_addr, odd_max_o_addr, odd_P_addr,
                                          local_seq_len, kv_tiling_len)
        self.kp.set_barrier(subexp_kn, [2], [1])
        inner_job._fn(subexp_kn)

        rds_kn = self.create_rds_kn(odd_P_addr, odd_l_tmp_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rds_kn, [3], [2])
        inner_job._fn(rds_kn)

        scale_o_kn = self.create_subexp_kn(even_m_i_addr, odd_max_o_addr, scale_o_addr,
                                           local_seq_len, 16, is_vector=True)
        self.kp.set_barrier(scale_o_kn, [4], [3])
        inner_job._fn(scale_o_kn)

        mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_i_addr, odd_l_tmp_addr,
                                            odd_l_i_addr, local_seq_len)
        self.kp.set_barrier(mul_add_kn, [5], [4])
        inner_job._fn(mul_add_kn)

        add_mul_kn = self.create_add_mul_kn(even_O_tmp_addr, even_O_i_addr, scale_o_addr,
                                            odd_O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(add_mul_kn, [6], [5])
        inner_job._fn(add_mul_kn)

        # ================================================================
        # Phase 2: Tail full tiling V-side (NORMAL)
        #   odd_P -> V -> O_tmp
        # ================================================================
        v2t_kn = self.create_v2t_kn(odd_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [7], [6])
        inner_job._fn(v2t_kn)

        v_idx_offset_tail = tail_tiling_idx * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset_tail, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [8], [])
        inner_job._fn(load_v_idx_kn)

        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [9], [8, 7])
        inner_job._fn(load_v_cache_kn)

        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [10], [9], [0], [], addr_id=8)
        inner_job._fn(mm2_kn)

        v_noc_barrier = 10
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = (v_noc_barrier + 1 + r * 2) % 13
            mm2_r_barrier = (v_noc_barrier + 2 + r * 2) % 13

            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)

            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier

        v_end_inter_tail = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter_tail], addr_id=0)
        inner_job._fn(t2v_kn)

        # ================================================================
        # Phase 3: Remain tiling K-side (REMAIN) + online update (odd->even buffers for max/P/tmp,
        # but keep final O in odd_O_i and l in even_l_i to match common_remain(is_odd=True)).
        # ================================================================
        inner_job.set_scalar_addr_id(0)
        inner_job.scalar_wait(False, [t2v_barrier])
        inner_job.scalar_set([0])

        k_idx_offset_remain = kv_tiling_num * kv_tiling_blocks * self.i_list[3].ele_bytes
        load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset_remain, remain_kv_blocks)
        self.kp.set_barrier(load_k_idx_kn, [1], [0])
        inner_job._fn(load_k_idx_kn)

        load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], remain_kv_blocks)
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        inner_job._fn(load_k_cache_kn)

        fill_inf_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=remain_kv_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_kn, [3], [2])
        inner_job._fn(fill_inf_kn)

        overwrite_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=loc_map['mask_addr'],
            kv_len=remain_kv_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_offset % local_seq_len,
            kv_offset=remain_kv_offset,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_kn, [4], [3])
        inner_job._fn(overwrite_kn)

        mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, remain_kv_len, loc_map['Q_addr'],
                                    loc_map['K_addr'], ofeature_mm_1_base, 0)
        self.kp.set_barrier(mm1_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm1_kn)

        add_score_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.k_round_times):
            noc_k_barrier = 6 + (r * 3) % 6
            mm1_r_barrier = 7 + (r * 3) % 6
            add_score_r_barrier = 8 + (r * 3) % 6

            noc_k_kn = self.create_noc_k_kn(loc_map, remain_kv_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [add_score_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_k_kn)

            weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, remain_kv_len, loc_map['Q_addr'],
                                          weight_addr, ofeature_addr, r + 1)
            self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier],
                               [], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm1_r_kn)

            is_last_round = (r == self.k_round_times - 1)
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, remain_kv_len,
                                                    is_last_round=is_last_round)
            self.kp.set_barrier(add_score_kn, [add_score_r_barrier], [mm1_r_barrier],
                               [(2 * (r + 1)) % 13], [], addr_id=8)
            inner_job._fn(add_score_kn)
            add_score_barrier = add_score_r_barrier

        k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        inner_job.scalar_wait(True, [k_end_inter])

        mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (
            loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
        mulsadd_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                            local_seq_len, remain_kv_len)
        self.kp.set_barrier(mulsadd_kn, [0], [add_score_barrier])
        inner_job._fn(mulsadd_kn)

        rdm_kn = self.create_rdm_kn(mask_add_o_addr, rdm_tmp_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(rdm_kn, [1], [0])
        inner_job._fn(rdm_kn)

        max_kn = self.create_max_kn(rdm_tmp_addr, odd_max_o_addr, even_max_o_addr, local_seq_len)
        self.kp.set_barrier(max_kn, [2], [1])
        inner_job._fn(max_kn)

        subexp_kn = self.create_subexp_kn(mask_add_o_addr, even_max_o_addr, even_P_addr,
                                          local_seq_len, remain_kv_len)
        self.kp.set_barrier(subexp_kn, [3], [2])
        inner_job._fn(subexp_kn)

        rds_kn = self.create_rds_kn(even_P_addr, even_l_tmp_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(rds_kn, [4], [3])
        inner_job._fn(rds_kn)

        scale_o_kn = self.create_subexp_kn(odd_max_o_addr, even_max_o_addr, scale_o_addr,
                                           local_seq_len, 16, is_vector=True)
        self.kp.set_barrier(scale_o_kn, [5], [4])
        inner_job._fn(scale_o_kn)

        mul_add_kn = self.create_mul_add_kn(scale_o_addr, odd_l_i_addr, even_l_tmp_addr,
                                            even_l_i_addr, local_seq_len)
        self.kp.set_barrier(mul_add_kn, [6], [5])
        inner_job._fn(mul_add_kn)

        # Avoid in-place add_mul on odd_O_i (group 6.x): write into even_O_i (alias of odd_O_old in allocator),
        # then common_remain(is_odd=True) will do final add_res into odd_O_i.
        add_mul_kn = self.create_add_mul_kn(even_O_tmp_addr, odd_O_i_addr, scale_o_addr,
                                            even_O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(add_mul_kn, [7], [6])
        inner_job._fn(add_mul_kn)

        # ================================================================
        # Phase 4: Remain tiling V-side (REMAIN)
        #   even_P -> V -> odd_O_tmp, then common_remain(is_odd=True)
        # ================================================================
        v2t_kn_2 = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(v2t_kn_2, [8], [7])
        inner_job._fn(v2t_kn_2)

        v_idx_offset_remain = kv_tiling_num * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_kn2 = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset_remain, remain_kv_blocks)
        self.kp.set_barrier(load_v_idx_kn2, [9], [])
        inner_job._fn(load_v_idx_kn2)

        load_v_cache_kn2 = self.create_load_v_cache_kn(loc_map['V_addr'], remain_kv_blocks)
        self.kp.set_barrier(load_v_cache_kn2, [10], [9, 8])
        inner_job._fn(load_v_cache_kn2)

        mm2_kn2 = self.create_fa_mm2_kn(local_seq_len, remain_kv_len, v_head_dim, tensor_i_addr,
                                        loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn2, [11], [10], [0], [], addr_id=8)
        inner_job._fn(mm2_kn2)

        v_noc_barrier_2 = 11
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier_2 = (v_noc_barrier_2 + 1 + r * 2) % 13
            mm2_r_barrier_2 = (v_noc_barrier_2 + 2 + r * 2) % 13
            noc_v_kn2 = self.create_noc_v_kn(loc_map, remain_kv_len, r)
            self.kp.set_barrier(noc_v_kn2, [noc_v_barrier_2], [v_noc_barrier_2],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn2)
            weight_v_addr2 = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r2 = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn2 = self.create_fa_mm2_kn(local_seq_len, remain_kv_len, v_head_dim, tensor_i_addr,
                                              weight_v_addr2, mm2_o_addr_r2)
            self.kp.set_barrier(mm2_r_kn2, [mm2_r_barrier_2], [noc_v_barrier_2],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn2)
            v_noc_barrier_2 = mm2_r_barrier_2

        v_end_inter_2 = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        t2v_barrier2 = (v_noc_barrier_2 + 1) % 13
        t2v_kn2 = self.create_t2v_kn(mm2_o_addr, odd_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn2, [t2v_barrier2], [v_noc_barrier_2], [], [v_end_inter_2], addr_id=0)
        inner_job._fn(t2v_kn2)

        inner_job, v2t_res_barrier = self.fa_common_remain(inner_job, loc_map, t2v_barrier2, True, local_seq_len)
        inner_job.scalar_wait(False, [v2t_res_barrier])
        inner_job.scalar_set([13])
        return inner_job, 13
    
    def fa_epilogue_remain_even(self, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                q_offset, cur_q_valid_len, cur_kv_valid_len,
                                k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=64, q_mode=True):
        """
        Flash Attention epilogue: has KV remain + kv_tiling_num is even.
        
        Corresponds to GQARoundFlashScheduler.epilogue_even_remain.
        After pipeline even iteration (kv_tiling_num full tilings processed),
        need to flush last full tiling V (even_P), then process remain KV tiling
        with mask generation, K NOC polling (mm1), V NOC polling (mm2).
        
        Flow:
          Phase 1 : V path for last full tiling  (even_P -> MM2 -> odd_O_tmp)
          Phase 2 : K path + mask + softmax/update for remain tiling  (odd->even update)
          Phase 3 : V path for remain tiling     (even_P -> MM2 -> even_O_tmp)
        
        Returns:
            inner_job: Updated SHJob
            o_end_barrier: Final barrier after epilogue
        """
        # Calculate remain KV tiling length (aligned to 16) and blocks
        kv_tiling_len = kv_tiling_blocks * 16
        aligned_kv_len = (cur_kv_valid_len + 15) // 16 * 16
        remain_kv_len = aligned_kv_len % kv_tiling_len
        remain_kv_blocks = remain_kv_len // 16

        inner_job = SHJob()

        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        kv_tiling_len = kv_tiling_blocks * 16
        remain_kv_len = remain_kv_blocks * 16

        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)

        tensor_i_addr    = get_addr('tensor_i',   group_addr(5.5))
        mm2_o_addr       = get_addr('mm2_o',      group_addr(7.5))
        even_P_addr      = get_addr('even_P',     get_addr('P_next', group_addr(3)))
        odd_O_tmp_addr   = get_addr('odd_O_tmp',  group_addr(3.5))
        odd_m_i_addr     = get_addr('odd_m_i',    group_addr(0.5))
        even_max_o_addr  = get_addr('even_max_o', group_addr(1.5))
        rdm_tmp_addr     = get_addr('rdm_tmp',    group_addr(2.5))
        even_l_tmp_addr  = get_addr('even_l_tmp', group_addr(2.75))
        even_l_i_addr    = get_addr('even_l_i',   group_addr(1.75))
        odd_l_i_addr     = get_addr('odd_l_i',    group_addr(0.625))
        scale_o_addr     = get_addr('scale_o',    group_addr(4.75))
        even_O_i_addr    = get_addr('even_O_i',   group_addr(7))
        odd_O_i_addr     = get_addr('odd_O_i',    group_addr(6.5))
        even_O_tmp_addr  = get_addr('even_O_tmp', group_addr(3.5))
        mask_add_o_addr  = get_addr('mask_add_o', group_addr(4))
        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))

        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores

        # ================================================================
        # Phase 1: V path for last full tiling
        #   even_P -> v2t -> tensor_i -> load_V -> MM2 -> odd_O_tmp
        # ================================================================
        inner_job.scalar_wait(False, [last_barrier])
        inner_job.scalar_set([0])

        v2t_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [2], [0])
        inner_job._fn(v2t_kn)

        v_idx_offset = (kv_tiling_num - 1) * kv_tiling_blocks * self.i_list[4].ele_bytes
        v_idx_addr = v_idx_tcm_addr + v_idx_offset
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_addr, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [3], [])
        inner_job._fn(load_v_idx_kn)

        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [4], [3, 2])
        inner_job._fn(load_v_cache_kn)

        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm2_kn)

        # V NOC polling for full tiling
        v_noc_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = 6 + (r * 2) % 7
            mm2_r_barrier = 7 + (r * 2) % 7
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)
            weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier

        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, odd_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_kn)

        # Reset barriers before Phase 2 (absolute numbering from here)
        inner_job.set_scalar_addr_id(0)
        inner_job.scalar_wait(False, [t2v_barrier])
        inner_job.scalar_set([0])

        # ================================================================
        # Phase 2: K path + mask generation + softmax/update (odd->even)
        #   load K -> fill_inf -> overwrite -> MM1 -> K NOC -> softmax/update
        # ================================================================
        k_idx_offset_remain = kv_tiling_num * kv_tiling_blocks * self.i_list[3].ele_bytes
        load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset_remain,
                                                   remain_kv_blocks)
        self.kp.set_barrier(load_k_idx_kn, [1], [0])
        inner_job._fn(load_k_idx_kn)

        load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], remain_kv_blocks)
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        inner_job._fn(load_k_cache_kn)

        # Mask generation: step 1 fill -inf, step 2 overwrite valid positions
        remain_kv_offset = kv_tiling_num * kv_tiling_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len

        fill_inf_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=remain_kv_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_kn, [3], [2])
        inner_job._fn(fill_inf_kn)

        overwrite_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=loc_map['mask_addr'],
            kv_len=remain_kv_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_offset % local_seq_len,
            kv_offset=remain_kv_offset,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_kn, [4], [3])
        inner_job._fn(overwrite_kn)

        # MM1 (first K tile), sets inter barrier 0 for K NOC polling round 0
        mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, remain_kv_len, loc_map['Q_addr'],
                                    loc_map['K_addr'], ofeature_mm_1_base, 0)
        self.kp.set_barrier(mm1_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm1_kn)

        # K NOC polling: noc_k + mm1_round + add_score
        add_score_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.k_round_times):
            noc_k_barrier       = 6 + (r * 3) % 6
            mm1_r_barrier       = 7 + (r * 3) % 6
            add_score_r_barrier = 8 + (r * 3) % 6

            noc_k_kn = self.create_noc_k_kn(loc_map, remain_kv_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [add_score_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            inner_job._fn(noc_k_kn)

            weight_addr  = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, remain_kv_len, loc_map['Q_addr'],
                                          weight_addr, ofeature_addr, r + 1)
            self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier],
                               [], [(2*r+1) % 13], addr_id=8)
            inner_job._fn(mm1_r_kn)

            is_last_round = (r == self.k_round_times - 1)
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, remain_kv_len,
                                                    is_last_round=is_last_round)
            self.kp.set_barrier(add_score_kn, [add_score_r_barrier], [mm1_r_barrier],
                               [(2*(r+1)) % 13], [], addr_id=8)
            inner_job._fn(add_score_kn)
            add_score_barrier = add_score_r_barrier

        k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        inner_job.scalar_wait(True, [k_end_inter])

        # Softmax / online-softmax update (odd->even: odd_m_i, even_max_o, even_P, even_l, even_O)
        mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (
            loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
        mulsadd_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                            local_seq_len, remain_kv_len)
        self.kp.set_barrier(mulsadd_kn, [0], [add_score_barrier])
        inner_job._fn(mulsadd_kn)

        # Step 1: ReduceMax(score) -> rdm_tmp (group 2.5, avoids group conflict)
        rdm_kn = self.create_rdm_kn(mask_add_o_addr, rdm_tmp_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(rdm_kn, [1], [0])
        inner_job._fn(rdm_kn)

        # Step 2: Max(m_tmp[2.5], m_old=even_max_o[1.5]) -> m_new=odd_m_i[0.5]; all different groups
        # Pipeline ends on even → current m_old is in even_max_o (from last odd tiling kv_tiling_num-1)
        max_kn = self.create_max_kn(rdm_tmp_addr, even_max_o_addr, odd_m_i_addr, local_seq_len)
        self.kp.set_barrier(max_kn, [2], [1])
        inner_job._fn(max_kn)

        # P = exp(score - m_new); m_new is now in odd_m_i_addr
        subexp_kn = self.create_subexp_kn(mask_add_o_addr, odd_m_i_addr, even_P_addr,
                                          local_seq_len, remain_kv_len)
        self.kp.set_barrier(subexp_kn, [3], [2])
        inner_job._fn(subexp_kn)

        rds_kn = self.create_rds_kn(even_P_addr, even_l_tmp_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(rds_kn, [4], [3])
        inner_job._fn(rds_kn)

        # scale_o = exp(m_old - m_new) = exp(even_max_o - odd_m_i)
        scale_o_kn = self.create_subexp_kn(even_max_o_addr, odd_m_i_addr, scale_o_addr,
                                           local_seq_len, 16, is_vector=True)
        self.kp.set_barrier(scale_o_kn, [5], [4])
        inner_job._fn(scale_o_kn)

        # l_new = scale_o * l_old(even_l_i, from pipeline) + l_tmp(even_l_tmp, remain rds)
        mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_i_addr, even_l_tmp_addr,
                                            odd_l_i_addr, local_seq_len)
        self.kp.set_barrier(mul_add_kn, [6], [5])
        inner_job._fn(mul_add_kn)

        # O_new = O_tmp(Phase1=odd_O_tmp≡even_O_tmp) + scale_o * O_old(even_O_i, from pipeline)
        add_mul_kn = self.create_add_mul_kn(even_O_tmp_addr, even_O_i_addr, scale_o_addr,
                                            odd_O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(add_mul_kn, [7], [6])
        inner_job._fn(add_mul_kn)

        # ================================================================
        # Phase 3: V path for remain tiling
        #   even_P -> v2t -> tensor_i -> load_V -> MM2 + V NOC -> even_O_tmp
        # ================================================================
        v2t_kn_2 = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, remain_kv_len)
        self.kp.set_barrier(v2t_kn_2, [8], [7])
        inner_job._fn(v2t_kn_2)

        v_idx_offset_remain = kv_tiling_num * kv_tiling_blocks * self.i_list[4].ele_bytes
        v_idx_addr_remain = v_idx_tcm_addr + v_idx_offset_remain
        load_v_idx_kn2 = self.create_load_v_idx_kn(v_idx_addr_remain, remain_kv_blocks)
        self.kp.set_barrier(load_v_idx_kn2, [9], [])
        inner_job._fn(load_v_idx_kn2)

        load_v_cache_kn2 = self.create_load_v_cache_kn(loc_map['V_addr'], remain_kv_blocks)
        self.kp.set_barrier(load_v_cache_kn2, [10], [9, 8])
        inner_job._fn(load_v_cache_kn2)

        mm2_kn2 = self.create_fa_mm2_kn(local_seq_len, remain_kv_len, v_head_dim, tensor_i_addr,
                                        loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn2, [11], [10], [0], [], addr_id=8)
        inner_job._fn(mm2_kn2)

        # V NOC polling for remain tiling
        v_noc_barrier_2 = 11
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier_2 = (v_noc_barrier_2 + 1 + r * 2) % 13
            mm2_r_barrier_2 = (v_noc_barrier_2 + 2 + r * 2) % 13
            noc_v_kn2 = self.create_noc_v_kn(loc_map, remain_kv_len, r)
            self.kp.set_barrier(noc_v_kn2, [noc_v_barrier_2], [v_noc_barrier_2],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn2)
            weight_v_addr2 = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r2 = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn2 = self.create_fa_mm2_kn(local_seq_len, remain_kv_len, v_head_dim, tensor_i_addr,
                                              weight_v_addr2, mm2_o_addr_r2)
            self.kp.set_barrier(mm2_r_kn2, [mm2_r_barrier_2], [noc_v_barrier_2],
                               [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn2)
            v_noc_barrier_2 = mm2_r_barrier_2

        v_end_inter_2 = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        t2v_barrier2 = (v_noc_barrier_2 + 1) % 13
        t2v_kn2 = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn2, [t2v_barrier2], [v_noc_barrier_2], [], [v_end_inter_2], addr_id=0)
        inner_job._fn(t2v_kn2)

        inner_job, v2t_res_barrier = self.fa_common_remain(inner_job, loc_map, t2v_barrier2, False, local_seq_len)
        inner_job.scalar_wait(False, [v2t_res_barrier])
        inner_job.scalar_set([13])
        return inner_job, 13
    
    def fa_epilogue_no_remain_odd(self, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                  q_offset, cur_q_valid_len, cur_kv_valid_len,
                                  k_idx_tcm_addr, v_idx_tcm_addr, local_seq_len=64, q_mode=True):
        """
        Flash Attention epilogue: no KV remain + kv_tiling_num is odd.
        
        Corresponds to GQARoundFlashScheduler.epilogue_no_remain when loop_times_list[1] % 2 == 1.
        After pipeline odd iteration, directly do final V processing.
        
        Returns:
            inner_job: Updated SHJob
            o_end_barrier: Final barrier after epilogue
        """
        inner_job = SHJob()

        # Parameters
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        kv_tiling_len = kv_tiling_blocks * 16

        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)

        # Buffers
        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))
        mask_add_o_addr = get_addr('mask_add_o', group_addr(4))
        scale_o_addr = get_addr('scale_o', group_addr(4.75))
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        odd_P_addr = get_addr('odd_P', get_addr('P_next', group_addr(3)))
        even_P_addr = get_addr('even_P', get_addr('P_next', group_addr(3)))
        even_O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))

        even_m_i_addr = get_addr('even_m_i', group_addr(1.5))
        odd_max_o_addr = get_addr('odd_max_o', get_addr('odd_m_i', group_addr(0.5)))
        rdm_tmp_addr = get_addr('rdm_tmp', group_addr(2.5))
        even_l_i_addr = get_addr('even_l_i', group_addr(1.75))
        odd_l_tmp_addr = get_addr('odd_l_tmp', group_addr(2.75))
        odd_l_i_addr = get_addr('odd_l_i', group_addr(0.625))
        even_O_i_addr = get_addr('even_O_i', group_addr(7))
        odd_O_i_addr = get_addr('odd_O_i', group_addr(6.5))

        # Tail tiling index (even)
        tail_tiling_idx = kv_tiling_num - 1
        kv_offset = tail_tiling_idx * kv_tiling_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len

        # ---- K-side tail: compute odd_P / odd_l_tmp / odd_max_o and update odd_l_i ----
        inner_job.scalar_wait(False, [last_barrier])
        inner_job.scalar_set([0])

        # ---- Flush previous odd tiling V/MM2 (missing stage) ----
        # When kv_tiling_num is odd, the last pipeline iteration ends on an odd tiling (kv_tiling_num - 2),
        # whose P is stored in the even-P buffer and whose V/MM2 is normally executed at the beginning of the
        # next even-tiling phase. Epilogue starts from the tail even tiling directly, so we must flush it here.
        prev_odd_tiling_idx = tail_tiling_idx - 1

        # P (even buffer) -> tensor_i for MM2
        v2t_prev_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_prev_kn, [1], [0])
        inner_job._fn(v2t_prev_kn)

        # Load V idx/cache for previous odd tiling
        v_idx_offset_prev = prev_odd_tiling_idx * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_prev_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset_prev, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_prev_kn, [2], [])
        inner_job._fn(load_v_idx_prev_kn)

        load_v_cache_prev_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_prev_kn, [3], [2, 1])
        inner_job._fn(load_v_cache_prev_kn)

        # MM2 (+ V NOC polling rounds)
        mm2_prev_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                            loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_prev_kn, [4], [3], [0], [], addr_id=8)
        inner_job._fn(mm2_prev_kn)

        v_noc_barrier_prev = 4
        inner_job.set_scalar_addr_id(8)
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        for r in range(self.v_round_times):
            noc_v_barrier = (v_noc_barrier_prev + 1 + r * 2) % 13
            mm2_r_barrier = (v_noc_barrier_prev + 2 + r * 2) % 13

            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier_prev],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)

            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier_prev = mm2_r_barrier

        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0

        # MM2 output -> O_tmp (same buffer as existing flow expects)
        t2v_prev_barrier = (v_noc_barrier_prev + 1) % 13
        t2v_prev_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_prev_kn, [t2v_prev_barrier], [v_noc_barrier_prev], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_prev_kn)

        # Ensure V/K share buffer is free before starting tail K-side load.
        inner_job.set_scalar_addr_id(0)
        inner_job.scalar_wait(False, [t2v_prev_barrier])

        # Reset barrier 0 for tail K-side (same as original flow).
        inner_job.scalar_set([0])
   
        # Load K idx/cache
        k_idx_offset = tail_tiling_idx * kv_tiling_blocks * self.i_list[3].ele_bytes
        load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + k_idx_offset, kv_tiling_blocks)
        self.kp.set_barrier(load_k_idx_kn, [1], [0])
        inner_job._fn(load_k_idx_kn)

        load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_k_cache_kn, [2], [1])
        inner_job._fn(load_k_cache_kn)

        # Mask for tail tiling
        fill_inf_kn = self.create_fill_inf_mask_kn(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode
        )
        self.kp.set_barrier(fill_inf_kn, [3], [2])
        inner_job._fn(fill_inf_kn)

        overwrite_kn = self.create_gen_mask_kn_kv_tiling(
            mask_addr=loc_map['mask_addr'],
            kv_len=kv_tiling_len,
            block_idx=q_offset // local_seq_len,
            local_seq_len=local_seq_len,
            core_ids=range(L2.CORE_NUM),
            mode=q_mode,
            offset=q_offset % local_seq_len,
            kv_offset=kv_offset,
            prefix_len=prefix_len
        )
        self.kp.set_barrier(overwrite_kn, [4], [3])
        inner_job._fn(overwrite_kn)

        # MM1 + K NOC polling + add_score
        mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                    loc_map['K_addr'], ofeature_mm_1_base)
        self.kp.set_barrier(mm1_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm1_kn)

        add_score_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.k_round_times):
            noc_k_barrier = 6 + (r * 3) % 6
            mm1_r_barrier = 7 + (r * 3) % 6
            add_score_r_barrier = 8 + (r * 3) % 6

            noc_k_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [add_score_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_k_kn)

            weight_addr = loc_map['weight_mm_1'][r + 1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
            ofeature_addr = loc_map['ofeature_mm_1'][r + 1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
            mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                          weight_addr, ofeature_addr, r + 1)
            self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier], [], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm1_r_kn)

            is_last_round = (r == self.k_round_times - 1)
            add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
            add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
            add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
            add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
            self.kp.set_barrier(add_score_kn, [add_score_r_barrier], [mm1_r_barrier],
                               [(2 * (r + 1)) % 13], [], addr_id=8)
            inner_job._fn(add_score_kn)
            add_score_barrier = add_score_r_barrier
        
        k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
        inner_job.scalar_wait(True, [k_end_inter])

        # # MulsAdd + UpdateGlobalMax + SubExp + ReduceSum
        mask_add_a = loc_map['mask_add_a'] if 'mask_add_a' in loc_map else (loc_map['add_c'][-1] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base)
        mulsadd_kn = self.create_mulsadd_kn(mask_add_a, loc_map['mask_addr'], mask_add_o_addr,
                                            local_seq_len, kv_tiling_len)
        self.kp.set_barrier(mulsadd_kn, [0], [add_score_barrier])
        inner_job._fn(mulsadd_kn)
        
        # Step 1: ReduceMax(score) -> rdm_tmp (group 2.5); set [1] wait [0]
        rdm_kn = self.create_rdm_kn(mask_add_o_addr, rdm_tmp_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rdm_kn, [], [0])
        inner_job._fn(rdm_kn)

        # Step 2: Max(m_tmp[2.5], m_old[1.5]) -> m_new[0.5]; all different groups; set [2] wait [1]
        max_kn = self.create_max_kn(rdm_tmp_addr, even_m_i_addr, odd_max_o_addr, local_seq_len)
        self.kp.set_barrier(max_kn, [1], [])
        inner_job._fn(max_kn)

        subexp_kn = self.create_subexp_kn(mask_add_o_addr, odd_max_o_addr, odd_P_addr,
                                          local_seq_len, kv_tiling_len)
        self.kp.set_barrier(subexp_kn, [2], [1])
        inner_job._fn(subexp_kn)

        rds_kn = self.create_rds_kn(odd_P_addr, odd_l_tmp_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(rds_kn, [3], [2])
        inner_job._fn(rds_kn)

        # Update l_i for final normalization
        scale_o_kn = self.create_subexp_kn(even_m_i_addr, odd_max_o_addr, scale_o_addr,
                                           local_seq_len, 16, is_vector=True)
        self.kp.set_barrier(scale_o_kn, [4], [3])
        inner_job._fn(scale_o_kn)

        mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_i_addr, odd_l_tmp_addr,
                                            odd_l_i_addr, local_seq_len)
        self.kp.set_barrier(mul_add_kn, [5], [4])
        inner_job._fn(mul_add_kn)

        # Update O_i for final accumulation: O_new = O_tmp + scale_o * O_old
        # Required when the last K-side update changes the global max (online softmax).
        add_mul_kn = self.create_add_mul_kn(even_O_tmp_addr, even_O_i_addr, scale_o_addr,
                                            odd_O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(add_mul_kn, [6], [5])
        inner_job._fn(add_mul_kn)

        # ---- V-side: process tail tiling ----
        v2t_kn = self.create_v2t_kn(odd_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [7], [6])
        inner_job._fn(v2t_kn)

        v_idx_offset = tail_tiling_idx * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + v_idx_offset, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [8], [])
        inner_job._fn(load_v_idx_kn)

        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [9], [8, 7])
        inner_job._fn(load_v_cache_kn)

        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [10], [9], [0], [], addr_id=8)
        inner_job._fn(mm2_kn)

        # V NOC polling
        v_noc_barrier = 10
        inner_job.set_scalar_addr_id(8)
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        for r in range(self.v_round_times):
            noc_v_barrier = (v_noc_barrier + 1 + r * 2) % 13
            mm2_r_barrier = (v_noc_barrier + 2 + r * 2) % 13

            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2 * r + 1) % 13], [(2 * r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)

            weight_v_addr = loc_map['weight_mm_2'][r + 1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2 * (r + 1)) % 13], [(2 * r + 1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier

        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0

        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_kn)
       
        # Final add/div/v2t
        inner_job, v2t_res_barrier = self.fa_common_remain(inner_job, loc_map, t2v_barrier, False, local_seq_len)
        inner_job.scalar_wait(False, [v2t_res_barrier])
        inner_job.scalar_set([13])
        return inner_job, 13
    
    def fa_epilogue_no_remain_even(self, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                   v_idx_tcm_addr, local_seq_len=64):
        """
        Flash Attention epilogue: no KV remain + kv_tiling_num is even.
        
        Corresponds to GQARoundFlashScheduler.epilogue_no_remain when loop_times_list[1] % 2 == 0.
        After pipeline even iteration, directly do final V processing.
        
        Returns:
            inner_job: Updated SHJob
            o_end_barrier: Final barrier after epilogue
        """
        # Use the existing fa_epilogue_even implementation
        return self.fa_epilogue_even(loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                                     v_idx_tcm_addr, local_seq_len)

    def fa_epilogue_even(self, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                         v_idx_tcm_addr, local_seq_len=64):
        """
        Flash Attention epilogue for even kv_tiling_num case.
        
        When kv_tiling_num % 2 == 0, the last processed tiling was odd (index 2*t+1).
        Need to process final V from even buffer (even_P_addr -> V -> even_O).
        
        Args:
            Same as fa_epilogue_entry
            
        Returns:
            job: Updated SHJob as inner job
        """
        inner_job = SHJob()
        
        # Get parameters
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        kv_tiling_len = kv_tiling_blocks * 16
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Get buffer addresses
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        even_P_addr = get_addr('even_P', get_addr('P_next', group_addr(3)))
        odd_O_tmp_addr = get_addr('odd_O_tmp', group_addr(3.5))
        
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        
        # Wait for pipeline to complete
        inner_job.scalar_wait(False, [last_barrier])
        inner_job.scalar_set([0])  # Reset barrier 0 for v2t_kn
        
        # V2T for even P -> tensor_i
        v2t_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [2], [0])
        inner_job._fn(v2t_kn)
        
        # Load V idx for last tiling
        v_idx_offset = (kv_tiling_num - 1) * kv_tiling_blocks * self.i_list[4].ele_bytes
        v_idx_addr = v_idx_tcm_addr + v_idx_offset
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_addr, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [3], [])
        inner_job._fn(load_v_idx_kn)
        
        # Load V cache
        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [4], [3, 2])
        inner_job._fn(load_v_cache_kn)
        
        # MM2
        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm2_kn)
        
        # V NOC polling
        v_noc_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = 6 + (r * 2) % 7
            mm2_r_barrier = 7 + (r * 2) % 7
            
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)
            
            weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier
        
        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        
        # T2V
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, odd_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_kn)
        
        # Call common_remain with is_odd=True (use odd O buffer, even l buffer)
        # fa_common_remain directly operates on inner_job, no need to embed sub-job
        inner_job, v2t_res_barrier = self.fa_common_remain(inner_job, loc_map, t2v_barrier, True, local_seq_len)
        inner_job.scalar_wait(False, [v2t_res_barrier])
        inner_job.scalar_set([13])
        return inner_job, 13

    def fa_epilogue_odd(self, job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                        q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                        k_idx_tcm_addr, v_idx_tcm_addr):
        """
        Flash Attention epilogue for odd kv_tiling_num case.
        
        When kv_tiling_num % 2 == 1, the last processed tiling was even (index 2*t).
        Need to process final V from odd buffer (odd_P_addr -> V -> odd_O).
        
        Args:
            Same as fa_epilogue_entry
            
        Returns:
            job: Updated SHJob as inner job
        """
        inner_job = SHJob()
        
        # Get parameters
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        local_seq_len = 64  # Fixed local_seq_len for flash attention
        kv_tiling_len = kv_tiling_blocks * 16
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Get buffer addresses
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        odd_P_addr = get_addr('odd_P', get_addr('P_next', group_addr(3)))
        even_O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))
        
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        
        # Reset barriers
        inner_job.scalar_wait(False, [last_barrier])
        inner_job.scalar_set([0])  # Reset barrier 0 for v2t_kn
        
        # V2T for odd P -> tensor_i
        v2t_kn = self.create_v2t_kn(odd_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [2], [0])
        inner_job._fn(v2t_kn)
        
        # Load V idx for last tiling
        v_idx_offset = (kv_tiling_num - 1) * kv_tiling_blocks * self.i_list[4].ele_bytes
        v_idx_addr = v_idx_tcm_addr + v_idx_offset
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_addr, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [3], [])
        inner_job._fn(load_v_idx_kn)
        
        # Load V cache
        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [4], [3, 2])
        inner_job._fn(load_v_cache_kn)
        
        # MM2
        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [5], [4], [0], [], addr_id=8)
        inner_job._fn(mm2_kn)
        
        # V NOC polling
        v_noc_barrier = 5
        inner_job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = 6 + (r * 2) % 7
            mm2_r_barrier = 7 + (r * 2) % 7
            
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            inner_job._fn(noc_v_kn)
            
            weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            inner_job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier
        
        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        
        # T2V
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
        inner_job._fn(t2v_kn)
        
        # Call common_remain with is_odd=False (use even O buffer, odd l buffer)
        # fa_common_remain directly operates on inner_job, no need to embed sub-job
        inner_job, v2t_res_barrier = self.fa_common_remain(inner_job, loc_map, t2v_barrier, False, local_seq_len)
        
        # Set a fixed barrier (0) for fa_epilogue_entry to wait on
        # This ensures all branches signal completion on the same barrier
        inner_job.scalar_wait(False, [v2t_res_barrier])
        inner_job.scalar_set([0])
        
        return inner_job, 0  # Return fixed barrier 0

    
    def fa_common_remain(self, job, loc_map, last_barrier, is_odd, local_seq_len):
        """
        Flash Attention common remain: final accumulation, div and V2T.
        
        Performs:
        1. Add final O_tmp to accumulated O
        2. Div by l_i for final normalization
        3. V2T for output format conversion
        
        Note: This function directly operates on the passed job, NOT creating a new sub-job.
        This ensures barrier synchronization works correctly.
        
        Args:
            job: SHJob instance to operate on directly
            loc_map: Memory location map
            last_barrier: Last barrier from epilogue V processing
            is_odd: True if last processed tiling was odd (use odd buffers)
            local_seq_len: Local sequence length (64)
            
        Returns:
            job: Updated SHJob (same as input)
            v2t_res_barrier: The barrier after V2T (for O NOC polling to wait on)
        """
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Get buffer addresses based on is_odd
        if is_odd:
            # Last was odd iteration, use odd buffers for O, even for l
            O_tmp_addr = get_addr('odd_O_tmp', group_addr(3.5))
            O_old_addr = get_addr('odd_O_old', get_addr('odd_O_i', group_addr(7)))
            O_i_addr = get_addr('odd_O_i', group_addr(6.5))
            l_i_addr = get_addr('even_l_i', group_addr(1.75))
        else:
            # Last was even iteration, use even buffers for O, odd for l
            O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))
            O_old_addr = get_addr('even_O_old', get_addr('even_O_i', group_addr(6.5)))
            O_i_addr = get_addr('even_O_i', group_addr(7))
            l_i_addr = get_addr('odd_l_i', group_addr(0.625))
      
        ofeature_mm_2_base = get_addr('ofeature_mm_2', group_addr(0))
        
        # ==================== Add final O_tmp to accumulated O ====================
        add_barrier = (last_barrier + 1) % 13
        add_res_kn = self.create_add_res_kn(O_tmp_addr, O_old_addr, O_i_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(add_res_kn, [add_barrier], [last_barrier])
        job._fn(add_res_kn)

        # ==================== Div: O_final = O / l_i ====================
        # Output to O_tmp_addr (instead of ofeature_mm_2) since O_tmp is no longer needed after add_res
        # This avoids L2 conflict in subsequent V2T (src != dst)
        div_barrier = (add_barrier + 1) % 13
        div_out_addr = 2 * L2.L2_GROUP_SIZE  # Reuse O_tmp buffer for div output (free after add_res)
        div_kn = self.create_div_kn(O_i_addr, l_i_addr, div_out_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(div_kn, [div_barrier], [add_barrier])
        job._fn(div_kn)

        # ==================== V2T for output before O NOC polling ====================
        # Convert 2D output back to tensor format for store
        # src: div_out_addr (O_tmp buffer), dst: store_i_addr or ofeature_mm_2_base (for O NOC polling)
        v2t_res_barrier = (div_barrier + 1) % 13
        v2t_dst_addr = get_addr('store_i_addr', ofeature_mm_2_base)  # Must match o_l2_addr returned by caller
        v2t_res_kn = self.create_v2t_res_kn(div_out_addr, v2t_dst_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(v2t_res_kn, [v2t_res_barrier], [div_barrier])
        job._fn(v2t_res_kn)

        return job, v2t_res_barrier
    
    def create_add_res_kn(self, o_tmp_addr, o_old_addr, o_i_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create Add kernel for final O accumulation: O_i = O_tmp + O_old
        Used in Flash Attention epilogue when no more max updates are needed.
        """
        o_ref = self.o_list[0]
        shape = (seq_length, head_dim)
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
        
        o_tmp_tensor = self.lm.gen_l2_tensor(o_ref, 'add_res_tmp', o_tmp_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        o_old_tensor = self.lm.gen_l2_tensor(o_ref, 'add_res_old', o_old_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        o_i_tensor = self.lm.gen_l2_tensor(o_ref, 'add_res_i', o_i_addr, shape, data_map, strides=None, dtype=SHType.fp32)
        
        add_res_kn = self.kp.gen_kernel('Add', [o_tmp_tensor, o_old_tensor, o_i_tensor], name='add_res', cores=cores)
        return add_res_kn
    
    def create_v2t_res_kn(self, src_addr, dst_addr, seq_length, head_dim, cores=L2.CORE_NUM):
        """
        Create V2T kernel for converting div result to tensor format for store.
        Converts from 2D (m, k) to 3D (k//16, m, 16) with proper strides.
        
        Note: Input is fp16/bf16 (after div output), output is also fp16/bf16.
        """
        o_ref = self.o_list[0]
        
        if isinstance(seq_length, int) and seq_length == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
            m = seq_length
        else:
            data_map = self._create_data_map(core_idx=0, cores=cores)
            m = seq_length // cores
        
        k = head_dim
        mem_unit = L2.DLT_UNITS
        ele_bytes = 2  # fp16/bf16
        
        # Source shape: 2D (m, k)
        src_shape = (m, k)
        # Destination shape: 3D (k // 16, m, 16)
        dst_shape = (k // self.c16, m, self.c16)
        
        # Generate strides for dst tensor
        len2 = m
        len1 = k // self.c16
        len0 = self.c16 * ele_bytes // mem_unit
        str2 = len0
        str1 = m * len0
        strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        
        # Use original dtype for both input and output
        src_tensor = self.lm.gen_l2_tensor(o_ref, 'v2t_res_src', src_addr, src_shape, data_map, strides=None)
        dst_tensor = self.lm.gen_l2_tensor(o_ref, 'v2t_res_dst', dst_addr, dst_shape, data_map, strides=strides)
        
        v2t_res_kn = KlDLT('v2t_res')
        v2t_res_kn.construct([src_tensor], [dst_tensor], {})
        return v2t_res_kn
    
    def fa_epilogue_no_remain(self, job, loc_map, last_barrier, kv_tiling_num, kv_tiling_blocks,
                               q_offset, o_base_addr, q_ele_bytes, cur_q_valid_len, cur_kv_valid_len,
                               k_idx_tcm_addr, v_idx_tcm_addr):
        """
        Flash Attention epilogue when no Q remain: handle final KV tiling based on odd/even.
        
        This is used when cur_q_valid_len is perfectly divisible by local_seq_len.
        Processes the final V of the last KV tiling and performs div/store.
        
        Args:
            job: SHJob instance
            loc_map: Memory location map
            last_barrier: Last barrier from pipeline
            kv_tiling_num: Total number of KV tilings
            kv_tiling_blocks: Number of blocks per KV tiling
            q_offset: Q offset for current Q block
            o_base_addr: Output base address in TCM
            q_ele_bytes: Element bytes
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len
            k_idx_tcm_addr: K index TCM address
            v_idx_tcm_addr: V index TCM address
            
        Returns:
            job: Updated SHJob
        """
        # Get parameters
        k_head_dim = int(self.qkv_pertile_heads[1] * self.head_dim)
        v_head_dim = int(self.qkv_pertile_heads[2] * self.head_dim)
        local_seq_len = 64  # Fixed local_seq_len for flash attention
        kv_tiling_len = kv_tiling_blocks * 16
        
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        
        # Helper to get address from loc_map
        def get_addr(key, default=0):
            val = loc_map.get(key, default)
            if isinstance(val, list):
                return val[0] if val else default
            return val
        group_addr = lambda gid: int(L2.L2_GROUP_SIZE * gid)
        
        # Get buffer addresses
        tensor_i_addr = get_addr('tensor_i', group_addr(5.5))
        scale_o_addr = get_addr('scale_o', group_addr(4.75))
        mm2_o_addr = get_addr('mm2_o', group_addr(7.5))
        ofeature_mm_1_base = get_addr('ofeature_mm_1', group_addr(3))
        ofeature_mm_2_base = get_addr('ofeature_mm_2', group_addr(0))
        mask_add_o_addr = get_addr('mask_add_o', group_addr(4))
        
        # Even/Odd buffer addresses
        even_P_addr = get_addr('even_P', get_addr('P_next', group_addr(3)))
        even_m_i_addr = get_addr('even_m_i', group_addr(1.5))
        even_max_a_addr = get_addr('even_max_a', group_addr(0.5))
        even_max_o_addr = get_addr('even_max_o', group_addr(1.5))
        even_l_i_addr = get_addr('even_l_i', group_addr(1.75))
        even_l_tmp_addr = get_addr('even_l_tmp', group_addr(2.75))
        even_O_i_addr = get_addr('even_O_i', group_addr(7))
        even_O_tmp_addr = get_addr('even_O_tmp', group_addr(3.5))
        
        odd_P_addr = get_addr('odd_P', get_addr('P_next', group_addr(3)))
        odd_m_i_addr = get_addr('odd_m_i', group_addr(0.5))
        odd_max_a_addr = get_addr('odd_max_a', group_addr(1.5))
        odd_max_o_addr = get_addr('odd_max_o', group_addr(0.5))
        rdm_tmp_addr = get_addr('rdm_tmp', group_addr(2.5))
        odd_l_i_addr = get_addr('odd_l_i', group_addr(0.625))
        odd_l_tmp_addr = get_addr('odd_l_tmp', group_addr(2.75))
        odd_O_i_addr = get_addr('odd_O_i', group_addr(6.5))
        odd_O_tmp_addr = get_addr('odd_O_tmp', group_addr(3.5))
        
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            cores = 1
        else:
            cores = L2.CORE_NUM
        mm2_o_size = (v_head_dim // 16) * local_seq_len * 16 * 4 // cores
        
        # Reset barriers
        job.scalar_wait(False, [last_barrier])
        job.scalar_set([0])  # Reset barrier 0 for v2t_kn
        
        # V2T for last P -> tensor_i
        v2t_kn = self.create_v2t_kn(even_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
        self.kp.set_barrier(v2t_kn, [2], [0])
        job._fn(v2t_kn)
        
        # Load V idx for last tiling
        last_v_idx_offset = (kv_tiling_num - 1) * kv_tiling_blocks * self.i_list[4].ele_bytes
        load_v_idx_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + last_v_idx_offset, kv_tiling_blocks)
        self.kp.set_barrier(load_v_idx_kn, [3], [])
        job._fn(load_v_idx_kn)
        
        # Load V cache
        load_v_cache_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
        self.kp.set_barrier(load_v_cache_kn, [4], [3, 2])
        job._fn(load_v_cache_kn)
        
        # MM2
        mm2_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                       loc_map['V_addr'], mm2_o_addr)
        self.kp.set_barrier(mm2_kn, [5], [4], [0], [], addr_id=8)
        job._fn(mm2_kn)
        
        # V NOC polling
        v_noc_barrier = 5
        job.set_scalar_addr_id(8)
        for r in range(self.v_round_times):
            noc_v_barrier = 6 + (r * 2) % 7
            mm2_r_barrier = 7 + (r * 2) % 7
            
            noc_v_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
            self.kp.set_barrier(noc_v_kn, [noc_v_barrier], [v_noc_barrier],
                               [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
            job._fn(noc_v_kn)
            
            weight_v_addr = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
            mm2_o_addr_r = mm2_o_addr + (r + 1) * mm2_o_size
            mm2_r_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                             weight_v_addr, mm2_o_addr_r)
            self.kp.set_barrier(mm2_r_kn, [mm2_r_barrier], [noc_v_barrier],
                               [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
            job._fn(mm2_r_kn)
            v_noc_barrier = mm2_r_barrier
        
        v_end_inter = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
        
        # T2V
        t2v_barrier = (v_noc_barrier + 1) % 13
        t2v_kn = self.create_t2v_kn(mm2_o_addr, odd_O_tmp_addr, local_seq_len, self.head_dim)
        self.kp.set_barrier(t2v_kn, [t2v_barrier], [v_noc_barrier], [], [v_end_inter], addr_id=0)
        job._fn(t2v_kn)
        
        # Based on kv_tiling_num % 2, determine which buffer to use for final common_remain
        with job._if(kv_tiling_num % 2 == 1):
            # Odd number of tilings: need one more K-V iteration
            # Load K for last tiling
            load_k_idx_kn = self.create_load_k_idx_kn(k_idx_tcm_addr + last_v_idx_offset, kv_tiling_blocks)
            next_barrier = (t2v_barrier + 1) % 13
            self.kp.set_barrier(load_k_idx_kn, [next_barrier], [t2v_barrier])
            job._fn(load_k_idx_kn)
            
            load_k_cache_kn = self.create_load_k_cache_kn(loc_map['K_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_k_cache_kn, [(next_barrier + 1) % 13], [next_barrier])
            job._fn(load_k_cache_kn)
            
            # MM1
            mm1_barrier = (next_barrier + 2) % 13
            mm1_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                        loc_map['K_addr'], ofeature_mm_1_base)
            self.kp.set_barrier(mm1_kn, [mm1_barrier], [(next_barrier + 1) % 13], [0], [], addr_id=8)
            job._fn(mm1_kn)
            
            # K NOC polling
            k_current_barrier = mm1_barrier
            job.set_scalar_addr_id(8)
            for r in range(self.k_round_times):
                noc_k_barrier = (k_current_barrier + 1) % 13
                mm1_r_barrier = (k_current_barrier + 2) % 13
                add_score_barrier = (k_current_barrier + 3) % 13
                
                noc_k_kn = self.create_noc_k_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_k_kn, [noc_k_barrier], [k_current_barrier],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_k_kn)
                
                weight_addr = loc_map['weight_mm_1'][r+1] if isinstance(loc_map.get('weight_mm_1'), list) else loc_map['noc_k_o'][r]
                ofeature_addr = loc_map['ofeature_mm_1'][r+1] if isinstance(loc_map.get('ofeature_mm_1'), list) else ofeature_mm_1_base
                mm1_r_kn = self.create_mm1_kn(local_seq_len, k_head_dim, kv_tiling_len, loc_map['Q_addr'],
                                              weight_addr, ofeature_addr, r+1)
                self.kp.set_barrier(mm1_r_kn, [mm1_r_barrier], [noc_k_barrier], [], [(2*r+1) % 13], addr_id=8)
                job._fn(mm1_r_kn)
                
                add_a = loc_map['add_a'][r] if isinstance(loc_map.get('add_a'), list) else ofeature_mm_1_base
                add_b = loc_map['add_b'][r] if isinstance(loc_map.get('add_b'), list) else ofeature_addr
                add_c = loc_map['add_c'][r] if isinstance(loc_map.get('add_c'), list) else ofeature_mm_1_base
                is_last_round = (r == self.k_round_times - 1)
                add_score_kn = self.create_add_score_kn(add_a, add_b, add_c, local_seq_len, kv_tiling_len, is_last_round=is_last_round)
                self.kp.set_barrier(add_score_kn, [add_score_barrier], [mm1_r_barrier],
                                   [(2*(r+1)) % 13], [], addr_id=8)
                job._fn(add_score_kn)
                k_current_barrier = add_score_barrier
            
            k_end_inter = (2 * self.k_round_times) % 13 if self.k_round_times > 0 else 0
            job.scalar_wait(True, [k_end_inter])
            
            # MulsAdd
            mulsadd_barrier = (k_current_barrier + 1) % 13
            mulsadd_kn = self.create_mulsadd_kn(loc_map.get('mask_add_a', ofeature_mm_1_base),
                                                loc_map['mask_addr'], mask_add_o_addr,
                                                local_seq_len, kv_tiling_len)
            self.kp.set_barrier(mulsadd_kn, [mulsadd_barrier], [k_current_barrier])
            job._fn(mulsadd_kn)
            
            # Step 1: ReduceMax(score) -> rdm_tmp (group 2.5); set +1 wait mulsadd_barrier
            rdm_kn = self.create_rdm_kn(mask_add_o_addr, rdm_tmp_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rdm_kn, [(mulsadd_barrier + 1) % 13], [mulsadd_barrier])
            job._fn(rdm_kn)

            # Step 2: Max(m_tmp[2.5], m_old[1.5]) -> m_new[0.5]; all different groups; set +2 wait +1
            max_kn = self.create_max_kn(rdm_tmp_addr, odd_max_a_addr, odd_max_o_addr, local_seq_len)
            self.kp.set_barrier(max_kn, [(mulsadd_barrier + 2) % 13], [(mulsadd_barrier + 1) % 13])
            job._fn(max_kn)
            
            subexp_kn = self.create_subexp_kn(mask_add_o_addr, odd_m_i_addr, odd_P_addr,
                                              local_seq_len, kv_tiling_len)
            self.kp.set_barrier(subexp_kn, [(mulsadd_barrier + 3) % 13], [(mulsadd_barrier + 2) % 13])
            job._fn(subexp_kn)
            
            rds_kn = self.create_rds_kn(odd_P_addr, odd_l_tmp_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(rds_kn, [(mulsadd_barrier + 4) % 13], [(mulsadd_barrier + 3) % 13])
            job._fn(rds_kn)
            
            # scale_o, mul_add, add_mul
            scale_o_kn = self.create_subexp_kn(even_max_a_addr, odd_max_o_addr, scale_o_addr,
                                               local_seq_len, 16, is_vector=True)
            self.kp.set_barrier(scale_o_kn, [(mulsadd_barrier + 5) % 13], [(mulsadd_barrier + 4) % 13])
            job._fn(scale_o_kn)
            
            mul_add_kn = self.create_mul_add_kn(scale_o_addr, even_l_i_addr, odd_l_tmp_addr,
                                                odd_l_i_addr, local_seq_len)
            self.kp.set_barrier(mul_add_kn, [(mulsadd_barrier + 6) % 13], [(mulsadd_barrier + 5) % 13])
            job._fn(mul_add_kn)
            
            add_mul_kn = self.create_add_mul_kn(odd_O_tmp_addr, even_O_i_addr, scale_o_addr,
                                                odd_O_i_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(add_mul_kn, [(mulsadd_barrier + 7) % 13], [(mulsadd_barrier + 6) % 13])
            job._fn(add_mul_kn)
            
            # V2T for odd_P, load V, MM2, T2V
            v2t_odd_kn = self.create_v2t_kn(odd_P_addr, tensor_i_addr, local_seq_len, kv_tiling_len)
            self.kp.set_barrier(v2t_odd_kn, [(mulsadd_barrier + 8) % 13], [(mulsadd_barrier + 7) % 13])
            job._fn(v2t_odd_kn)
            
            # Load V for final iteration
            last_v_offset_final = kv_tiling_num * kv_tiling_blocks * self.i_list[4].ele_bytes
            load_v_idx_final_kn = self.create_load_v_idx_kn(v_idx_tcm_addr + last_v_offset_final, kv_tiling_blocks)
            self.kp.set_barrier(load_v_idx_final_kn, [(mulsadd_barrier + 9) % 13], [])
            job._fn(load_v_idx_final_kn)
            
            load_v_cache_final_kn = self.create_load_v_cache_kn(loc_map['V_addr'], kv_tiling_blocks)
            self.kp.set_barrier(load_v_cache_final_kn, [(mulsadd_barrier + 10) % 13], 
                               [(mulsadd_barrier + 9) % 13, (mulsadd_barrier + 8) % 13])
            job._fn(load_v_cache_final_kn)
            
            mm2_final_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                                 loc_map['V_addr'], mm2_o_addr)
            self.kp.set_barrier(mm2_final_kn, [(mulsadd_barrier + 11) % 13], [(mulsadd_barrier + 10) % 13], [0], [], addr_id=8)
            job._fn(mm2_final_kn)
            
            # V NOC polling for final
            v_final_barrier = (mulsadd_barrier + 11) % 13
            for r in range(self.v_round_times):
                noc_v_barrier_f = (v_final_barrier + 1 + r * 2) % 13
                mm2_r_barrier_f = (v_final_barrier + 2 + r * 2) % 13
                
                noc_v_f_kn = self.create_noc_v_kn(loc_map, kv_tiling_len, r)
                self.kp.set_barrier(noc_v_f_kn, [noc_v_barrier_f], [v_final_barrier],
                                   [(2*r+1) % 13], [(2*r) % 13], addr_id=8)
                job._fn(noc_v_f_kn)
                
                weight_v_addr_f = loc_map['weight_mm_2'][r+1] if isinstance(loc_map.get('weight_mm_2'), list) else loc_map['noc_v_o'][r]
                mm2_o_addr_r_f = mm2_o_addr + (r + 1) * mm2_o_size
                mm2_r_f_kn = self.create_fa_mm2_kn(local_seq_len, kv_tiling_len, v_head_dim, tensor_i_addr,
                                                   weight_v_addr_f, mm2_o_addr_r_f)
                self.kp.set_barrier(mm2_r_f_kn, [mm2_r_barrier_f], [noc_v_barrier_f],
                                   [(2*(r+1)) % 13], [(2*r+1) % 13], addr_id=8)
                job._fn(mm2_r_f_kn)
                v_final_barrier = mm2_r_barrier_f
            
            v_end_inter_f = (2 * self.v_round_times) % 13 if self.v_round_times > 0 else 0
            
            t2v_final_barrier = (v_final_barrier + 1) % 13
            t2v_final_kn = self.create_t2v_kn(mm2_o_addr, even_O_tmp_addr, local_seq_len, self.head_dim)
            self.kp.set_barrier(t2v_final_kn, [t2v_final_barrier], [v_final_barrier], [], [v_end_inter_f], addr_id=0)
            job._fn(t2v_final_kn)
            
            # fa_common_remain directly operates on job, no need to embed sub-job
            job, o_end_barrier = self.fa_common_remain(job, loc_map, t2v_final_barrier, False, local_seq_len)
        
        with job._else():
            # Even number of tilings: directly call common_remain with is_odd=True
            # fa_common_remain directly operates on job, no need to embed sub-job
            job, o_end_barrier = self.fa_common_remain(job, loc_map, t2v_barrier, True, local_seq_len)
        
        # Calculate final barrier (same formula for all branches)
        o_end_barrier = (2 * self.q_round_times) % 13 if self.q_round_times > 0 else 0
        o_l2_addr = loc_map.get('store_i_addr', ofeature_mm_2_base)
        
        return job, o_end_barrier, o_l2_addr
