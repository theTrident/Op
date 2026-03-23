"""
Variable Length Attention Base Scheduler.

This module provides the base scheduler class for variable length multi-head attention.
It contains common kernel generation methods used by both prefill and decode schedulers.
"""

import numpy as np
from AGOPS.operator_compiler.task.tensor.attention.schedule.kernel_pool import KernelPool
from AGOPS.operator_compiler.task.tensor.attention.helper import KernelAdapter
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import L2BufferManager, create_data_map
from AGOPS.utility import Var, SHJob, SHType, ParallelDataMap, L2, TernaryOp


class VarLenScheduler:
    """
    Base scheduler for Variable Length Attention.
    Provides common kernel generation methods for both prefill and decode.
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads):
        """
        Initialize VarLen Scheduler.
        
        Args:
            i_list: List of input tensors [Q, K, V, KIdx, VIdx, valid_lens, LUT, stage_flag]
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
        """
        self.i_list = i_list
        self.o_list = o_list
        self.ka = KernelAdapter(i_list)
        self.kp = KernelPool(None)
        self.lm = L2BufferManager()
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier
        self.attrs = attrs
        self.qkv_pertile_heads = qkv_pertile_heads
        self.head_dim = attrs['head_dim']
        self.c16 = 16  # Standard block size

    def _create_data_map(self, core_idx=1, cores=None):
        """Create ParallelDataMap for tensor distribution across cores."""
        if cores is None:
            cores = L2.CORE_NUM
        return ParallelDataMap(core_idx, cores, list(range(cores)))

    def _create_tcm_tensor(self, ref_tensor, name, shape, tcm_addr, strides=None, dtype=None):
        """
        Create a TCM tensor by cloning from reference tensor.
        
        Args:
            ref_tensor: Reference tensor to clone from
            name: Name of the new tensor
            shape: Shape of the tensor
            tcm_addr: TCM address
            strides: Optional strides
            dtype: Optional dtype override
        
        Returns:
            New TCM tensor
        """
        return self.lm.gen_tcm_tensor(
            ref_tensor, name, shape, None, strides,
            addr=tcm_addr, dtype=dtype
        )

    def _create_l2_tensor(self, ref_tensor, name, shape, l2_addr, strides=None, dtype=None):
        """
        Create an L2 tensor by cloning from reference tensor.
        
        Args:
            ref_tensor: Reference tensor to clone from
            name: Name of the new tensor
            shape: Shape of the tensor
            l2_addr: L2 address
            strides: Optional strides
            dtype: Optional dtype override
        
        Returns:
            New L2 tensor
        """
        data_map = self._create_data_map()
        return self.lm.gen_l2_tensor(
            ref_tensor, name, l2_addr, shape, data_map,
            strides=strides, dtype=dtype
        )

    def _create_noc_tensor(self, ref_tensor, name, shape, l2_addr, strides=None, dtype=None):
        """
        Create a NOC_L2 tensor by cloning from reference tensor.
        
        Args:
            ref_tensor: Reference tensor to clone from
            name: Name of the new tensor
            shape: Shape of the tensor
            l2_addr: L2 address
            strides: Optional strides
            dtype: Optional dtype override
        
        Returns:
            New NOC_L2 tensor
        """
        data_map = self._create_data_map()
        return self.lm.gen_noc_tensor(
            ref_tensor, name, l2_addr, shape, data_map,
            strides=strides, dtype=dtype
        )

    def create_load_q_kn(self, tcm_addr, l2_addr, seq_length, mode=True):
        """
        Create load Q kernel.
        
        Args:
            tcm_addr: TCM destination address
            l2_addr: L2 source address
            seq_length: Sequence length (can be Var or int)
            mode: Layout mode
        
        Returns:
            RDMA kernel for loading Q
        """
        # Get reference Q tensor from input list
        q_ref = self.i_list[0]
        ele_bytes = q_ref.ele_bytes
        
        # Calculate per-tile head dimension
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = self.head_dim
        
        # Shape: (head_dim/16, seq_len, 16)
        shape = (pertile_head_dim // 16, seq_length, self.c16)
        ori_len = q_ref.shape[-2]
        # Generate TCM strides (destination)
        tcm_len0 = seq_length * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = pertile_head_dim // self.c16
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, ori_len * self.c16 * ele_bytes // L2.DMA_UNITS, 0, 0]]

        # Generate L2 strides (source)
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
        
        # Create TCM tensor (destination) with strides
        tcm_q = self._create_tcm_tensor(q_ref, 'tcm_q', shape, tcm_addr, strides=tcm_strides)
     
        # Create L2 tensor (source) with strides
        l2_q = self._create_l2_tensor(q_ref, 'l2_q', shape, l2_addr, strides=l2_strides)
        
        # Generate RDMA kernel
        load_q_kn = self.kp.gen_kernel('RDMA', [tcm_q, l2_q], name='load_q')
        
        return load_q_kn

    def create_load_k_kn(self, tcm_addr, l2_addr, seq_length):
        """
        Create load K kernel.
        
        Args:
            tcm_addr: TCM destination address
            l2_addr: L2 source address
            seq_length: Sequence length (can be Var or int)
        
        Returns:
            RDMA kernel for loading K
        """
        # Get reference K tensor from input list
        k_ref = self.i_list[1]
        ele_bytes = k_ref.ele_bytes
        
        # Calculate per-tile head dimension
        k_head = self.qkv_pertile_heads[1]
        if isinstance(k_head, float) and k_head < 1:
            pertile_head_dim = int(k_head * self.head_dim)
        else:
            pertile_head_dim = int(k_head * self.head_dim) if isinstance(k_head, (int, float)) else self.head_dim
        
        # Shape for K: (seq_len/16, head_dim/16, 16, 16) - transposed layout
        shape = (seq_length // 16, pertile_head_dim // 16, 16, 16)
        
        # Generate TCM strides (destination)
        tcm_len0 = self.c16 * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = pertile_head_dim // self.c16
        tcm_len2 = seq_length // 16 if isinstance(seq_length, int) else seq_length // 16
        tcm_strides = [[tcm_len0, tcm_len1, tcm_len2, 1], [1, tcm_len0, tcm_len0 * tcm_len1, 0]]
        
        # Generate L2 strides (source)
        seq_blocks = seq_length // 16 if isinstance(seq_length, int) else seq_length // 16
        l2_len1 = pertile_head_dim // self.c16 * seq_blocks
        l2_strides = [[L2.CORE_NUM, l2_len1, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        
        # Create TCM tensor (destination) with strides
        tcm_k = self._create_tcm_tensor(k_ref, 'tcm_k', shape, tcm_addr, strides=tcm_strides)
        
        # Create L2 tensor (source) with strides
        l2_k = self._create_l2_tensor(k_ref, 'l2_k', shape, l2_addr, strides=l2_strides)
        
        # Generate RDMA kernel
        load_k_kn = self.kp.gen_kernel('RDMA', [tcm_k, l2_k], name='load_k')
        
        return load_k_kn

    def create_load_k_idx_kn(self, tcm_addr, kv_blocks):
        """
        Create load K index kernel.
        
        K index is used for gather operation, indicating which blocks to load from K cache.
        K index is stored in DMA internal buffer, no L2 address needed.
        
        Args:
            tcm_addr: TCM source address for K index (with cur_kv_len_sum offset)
            kv_blocks: Number of KV blocks to load (kv_len // 16)
        
        Returns:
            RDMA kernel for loading K index
        """
        # Get reference KIdx tensor from input list (index 3)
        k_idx_ref = self.i_list[3]
        
        # Shape: (kv_blocks,) - one index per block
        shape = (kv_blocks,)
        
        # Create TCM tensor (source) - K index loads from TCM to DMA internal buffer
        tcm_k_idx = self._create_tcm_tensor(k_idx_ref, 'tcm_k_idx', shape, tcm_addr, strides=None)
        
        # Create L2 tensor placeholder (address 0)
        l2_k_idx = self._create_l2_tensor(k_idx_ref, 'l2_k_idx', shape, 0, strides=None)
        
        # Generate RDMA kernel
        load_k_idx_kn = self.kp.gen_kernel('RDMA', [tcm_k_idx, l2_k_idx], name='load_k_idx')
        
        # Set fill_param attribute for gather operation
        self.kp.set_kn_attrs(load_k_idx_kn, self.ka.gen_fill_param_attrs())
        
        return load_k_idx_kn

    def create_load_k_cache_kn(self, l2_addr, kv_blocks):
        """
        Create load K cache kernel with gather support.
        
        Uses K index as gather index to load specified blocks from K cache.
        TCM base address is 0 for gather operation.
        
        Args:
            l2_addr: L2 source address of K cache
            kv_blocks: Number of KV blocks to load (kv_len // 16)
        
        Returns:
            RDMA kernel for loading K cache with gather
        """
        # Get reference K tensor from input list (index 1)
        k_ref = self.i_list[1]
        ele_bytes = k_ref.ele_bytes
        
        # Calculate per-tile head dimension
        k_head = self.qkv_pertile_heads[1]
        if isinstance(k_head, float) and k_head < 1:
            pertile_head_dim = int(k_head * self.head_dim)
        else:
            pertile_head_dim = int(k_head * self.head_dim) if isinstance(k_head, (int, float)) else self.head_dim
        
        # Shape: (kv_blocks, head_dim/16, 16, 16) - K cache layout
        shape = (kv_blocks, pertile_head_dim // 16, 16, 16)
        
        # TCM strides (dst):
        if isinstance(k_head, float) and k_head < 1:
            tcm_len0 = int(k_head * self.head_dim) * self.c16 * ele_bytes // L2.DMA_UNITS
        else:
            tcm_len0 = self.head_dim * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = kv_blocks
        tcm_str1 = k_ref.shape[-3] * self.c16 * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, tcm_str1, 0, 0]]

        l2_len0 = L2.CORE_NUM
        l2_str0 = L2.L2_SIZE // L2.DMA_UNITS
        l2_len1 = kv_blocks * k_ref.shape[-3]
        l2_str1 = 1
        l2_strides = [[l2_len0, l2_len1, 1, 1], [l2_str0, l2_str1, 0, 0]]
        
        # Create TCM tensor (destination) - base address is 0 for gather
        tcm_k = self._create_tcm_tensor(k_ref, 'tcm_k_cache', shape, 0, strides=tcm_strides)
        
        # Create L2 tensor (source)
        l2_k = self._create_l2_tensor(k_ref, 'l2_k_cache', shape, l2_addr, strides=l2_strides)
        
        # Clear addr_generator for gather mode
        tcm_k.addr_generator = None
       
        # Generate RDMA kernel
        load_k_cache_kn = self.kp.gen_kernel('RDMA', [tcm_k, l2_k], name='load_k_cache')
        
        # Set gather attributes
        self.kp.set_kn_attrs(load_k_cache_kn, self.ka.gen_gather_attrs())
        self.kp.update_kernel_attribute(load_k_cache_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
        
        return load_k_cache_kn

    def create_load_v_idx_kn(self, tcm_addr, kv_blocks):
        """
        Create load V index kernel.
        
        V index is used for gather operation, indicating which blocks to load from V cache.
        V index is stored in DMA internal buffer, no L2 address needed.
        
        Args:
            tcm_addr: TCM source address for V index (with cur_kv_len_sum offset)
            kv_blocks: Number of KV blocks to load (kv_len // 16)
        
        Returns:
            RDMA kernel for loading V index
        """
        # Get reference VIdx tensor from input list (index 4)
        v_idx_ref = self.i_list[4]
        
        # Shape: (kv_blocks,) - one index per block
        shape = (kv_blocks,)
        
        # Create TCM tensor (source) - V index loads from TCM to DMA internal buffer
        tcm_v_idx = self._create_tcm_tensor(v_idx_ref, 'tcm_v_idx', shape, tcm_addr, strides=None)
        
        # Create L2 tensor placeholder (address 0)
        l2_v_idx = self._create_l2_tensor(v_idx_ref, 'l2_v_idx', shape, 0, strides=None)
        
        # Generate RDMA kernel
        load_v_idx_kn = self.kp.gen_kernel('RDMA', [tcm_v_idx, l2_v_idx], name='load_v_idx')
        
        # Set fill_param attribute for gather operation
        self.kp.set_kn_attrs(load_v_idx_kn, self.ka.gen_fill_param_attrs())
        
        return load_v_idx_kn

    def create_load_v_cache_kn(self, l2_addr, kv_blocks):
        """
        Create load V cache kernel with gather support.
        
        Uses V index as gather index to load specified blocks from V cache.
        TCM base address is 0 for gather operation.
        
        Args:
            l2_addr: L2 source address of V cache
            kv_blocks: Number of KV blocks to load (kv_len // 16)
        
        Returns:
            RDMA kernel for loading V cache with gather
        """
        # Get reference V tensor from input list (index 2)
        v_ref = self.i_list[2]
        ele_bytes = v_ref.ele_bytes
        
        # Calculate per-tile head dimension
        v_head = self.qkv_pertile_heads[2]
        if isinstance(v_head, float) and v_head < 1:
            pertile_head_dim = int(v_head * self.head_dim)
        else:
            pertile_head_dim = int(v_head * self.head_dim) if isinstance(v_head, (int, float)) else self.head_dim
        
        # Shape: (kv_blocks, head_dim/16, 16, 16) - V cache layout
        shape = (kv_blocks, pertile_head_dim // 16, 16, 16)
        
        # TCM strides (dst):
        if isinstance(v_head, float) and v_head < 1:
            tcm_len0 = int(v_head * self.head_dim) * self.c16 * ele_bytes // L2.DMA_UNITS
        else:
            tcm_len0 = self.head_dim * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = kv_blocks
        tcm_str1 = v_ref.shape[-3] * self.c16 * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, tcm_str1, 0, 0]]

        l2_len0 = L2.CORE_NUM
        l2_str0 = L2.L2_SIZE // L2.DMA_UNITS
        l2_len1 = v_ref.shape[-3]
        l2_len2 = kv_blocks
        l2_str2 = 1
        l2_str1 = kv_blocks
        l2_strides = [[l2_len0, l2_len1, l2_len2, 1], [l2_str0, l2_str1, l2_str2, 0]]
        
        # Create TCM tensor (destination) - base address is 0 for gather
        tcm_v = self._create_tcm_tensor(v_ref, 'tcm_v_cache', shape, 0, strides=tcm_strides)
    
        # Create L2 tensor (source)
        l2_v = self._create_l2_tensor(v_ref, 'l2_v_cache', shape, l2_addr, strides=l2_strides)
        
        # Clear addr_generator for gather mode
        tcm_v.addr_generator = None
       
        # Generate RDMA kernel
        load_v_cache_kn = self.kp.gen_kernel('RDMA', [tcm_v, l2_v], name='load_v_cache')
        
        # Set gather attributes
        self.kp.set_kn_attrs(load_v_cache_kn, self.ka.gen_gather_attrs())
        self.kp.update_kernel_attribute(load_v_cache_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
        
        return load_v_cache_kn

    def create_mm1_kn(self, m, k, n, f_addr, w_addr, o_addr, cores=L2.CORE_NUM):
        """
        Create matmul1 kernel for Q @ K^T.
        
        Args:
            m: M dimension (seq_len of Q)
            k: K dimension (head_dim)
            n: N dimension (seq_len of K)
            f_addr: Feature address (Q tensor L2 address)
            w_addr: Weight address (K tensor L2 address)
            o_addr: Output address (score tensor TCM address)
            cores: Number of cores to use
        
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
        l2_f = self.lm.gen_l2_tensor(q_ref, 'mm1_f', f_addr, f_shape, data_map, strides=None)
        
        # Create weight tensor (K): shape (n // 16, k // 16, 16, 16), on L2
        w_shape = (n // 16, k // 16, 16, 16)
        l2_w = self.lm.gen_l2_tensor(k_ref, 'mm1_w', w_addr, w_shape, data_map, strides=None)
        
        # Create output tensor (score): shape (n // 16, m, 16), on L2
        o_shape = (n // 16, m, 16)
        l2_o = self.lm.gen_l2_tensor(q_ref, 'mm1_o', o_addr, o_shape, data_map, strides=None)
        
        # Generate Gemm kernel
        mm1_kn = self.kp.gen_kernel('Gemm', [l2_f, l2_w, l2_o], name='mm1', cores=cores)
        
        # Set matmul attributes (transB=True for K^T)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(True, False))
        return mm1_kn

    def create_mm2_kn(self, m, k, n, f_addr, w_addr, o_addr, round_idx: int = 0, cores=L2.CORE_NUM):
        """
        Create matmul2 kernel for softmax(QK^T) @ V.
        
        Args:
            m: M dimension (seq_len of Q, i.e., local_seq_len)
            k: K dimension (kv_len)
            n: N dimension (head_dim)
            f_addr: Feature address (softmax output L2 address)
            w_addr: Weight address (V tensor L2 address)
            o_addr: Output address (attention output L2 address)
            round_idx: Round index for output address offset
            cores: Number of cores to use
        
        Returns:
            Gemm kernel for matmul2
        """
        # Get reference tensors
        q_ref = self.i_list[0]
        v_ref = self.i_list[2]
        
        # Create feature tensor (softmax output): shape (k // 16, m, 16), on L2
        f_shape = (k // 16, m, 16)
        if isinstance(m, int) and m == 4:
            data_map = self._create_data_map(core_idx=1, cores=1)
        else:
            data_map = self._create_data_map(core_idx=1)
        l2_f = self.lm.gen_l2_tensor(q_ref, 'mm2_f', f_addr, f_shape, data_map, strides=None)
        
        # Create weight tensor (V): shape (n // 16, k // 16, 16, 16), on L2
        w_shape = (n // 16, k // 16, 16, 16)
        l2_w = self.lm.gen_l2_tensor(v_ref, 'mm2_w', w_addr, w_shape, data_map, strides=None)
        
        # Create output tensor (attention output): shape (n // 16, m, 16), on L2
        o_shape = (n // 16, m, 16)
        o_offset = round_idx * m * n * q_ref.ele_bytes // cores
        l2_o = self.lm.gen_l2_tensor(q_ref, 'mm2_o', o_addr + o_offset, o_shape, data_map, strides=None)
        
        # Generate Gemm kernel
        mm2_kn = self.kp.gen_kernel('Gemm', [l2_f, l2_w, l2_o], name='mm2', cores=cores)
        
        # Set matmul attributes for mm2
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        return mm2_kn

    def create_store_output_kn(self, tcm_addr, l2_addr, seq_length, mode=True):
        """
        Create store output kernel to write mm2 output from L2 to TCM.
        
        Args:
            tcm_addr: TCM destination address
            l2_addr: L2 source address (mm2 output)
            seq_length: Sequence length (local_seq_len)
            mode: Layout mode
        
        Returns:
            RDMA kernel for storing output
        """
        # Get reference Q tensor from input list for dtype/ele_bytes
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # Calculate per-tile head dimension (same as Q)
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim)
        
        # Shape: (head_dim/16, seq_len, 16) - same as mm2 output
        shape = (pertile_head_dim // 16, seq_length, self.c16)
        ori_len = o_ref.shape[-2]
        
        # Generate TCM strides (destination)
        tcm_len0 = seq_length * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = pertile_head_dim // self.c16
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, ori_len * self.c16 * ele_bytes // L2.DMA_UNITS, 0, 0]]
        
        # Generate L2 strides (source)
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
        # Create TCM tensor (destination) with strides
        tcm_o = self._create_tcm_tensor(o_ref, 'tcm_output', shape, tcm_addr, strides=tcm_strides)
        
        # Create L2 tensor (source) with strides
        l2_o = self._create_l2_tensor(o_ref, 'l2_output', shape, l2_addr, strides=l2_strides)
        
        # Generate WDMA kernel for store
        store_output_kn = self.kp.gen_kernel('WDMA', [l2_o, tcm_o], name='store_output')
        
        return store_output_kn

    def create_load_output_for_remain_kn(self, tcm_addr, l2_addr, seq_length):
        """
        Create load output kernel for remain processing (read-before-write pattern).
        
        Pre-loads the target TCM data to L2 before MM2 computation. This ensures
        that when writing back, the data beyond remain_len is preserved.
        
        Args:
            tcm_addr: TCM source address (output position)
            l2_addr: L2 destination address (same as mm2 output address)
            seq_length: Sequence length to load (typically local_seq_len = 64)
        
        Returns:
            RDMA kernel for loading output data for remain processing
        """
        # Get reference output tensor
        o_ref = self.o_list[0]
        ele_bytes = o_ref.ele_bytes
        
        # Calculate per-tile head dimension (same as Q)
        q_head = self.qkv_pertile_heads[0]
        if isinstance(q_head, float) and q_head < 1:
            pertile_head_dim = int(q_head * self.head_dim)
        else:
            pertile_head_dim = int(q_head * self.head_dim) if isinstance(q_head, (int, float)) else self.head_dim
        
        # Shape: (head_dim/16, seq_len, 16) - same as output layout
        shape = (pertile_head_dim // 16, seq_length, self.c16)
        ori_len = o_ref.shape[-2]
        
        # Generate TCM strides (source) - same as store_output's TCM strides
        tcm_len0 = seq_length * self.c16 * ele_bytes // L2.DMA_UNITS
        tcm_len1 = pertile_head_dim // self.c16
        tcm_strides = [[tcm_len0, tcm_len1, 1, 1], [1, ori_len * self.c16 * ele_bytes // L2.DMA_UNITS, 0, 0]]
        
        # Generate L2 strides (destination)
        l2_len2 = pertile_head_dim // self.c16
        l2_len1 = L2.CORE_NUM
        l2_len0 = seq_length // L2.CORE_NUM * self.c16 * ele_bytes // L2.DMA_UNITS  
        l2_str2 = l2_len0
        l2_str1 = L2.L2_SIZE // L2.DMA_UNITS
        l2_str0 = 1
        l2_strides = [[l2_len0, l2_len1, l2_len2, 1], [l2_str0, l2_str1, l2_str2, 0]]
        
        if isinstance(seq_length, int) and seq_length == 4:
            l2_strides = None
        # Create TCM tensor (source) with strides
        tcm_o = self._create_tcm_tensor(o_ref, 'tcm_output_preload', shape, tcm_addr, strides=tcm_strides)
        
        # Create L2 tensor (source) with strides
        l2_o = self._create_l2_tensor(o_ref, 'l2_output_preload', shape, l2_addr, strides=l2_strides)

        # Generate RDMA kernel for load
        load_output_kn = self.kp.gen_kernel('RDMA', [tcm_o, l2_o], name='load_output_for_remain')
        
        return load_output_kn

    def create_dlt_merge_remain_kn(self, src_addr, dst_addr, core_remain_len, core_id, src_offset=0, dst_offset=0):
        """
        Create DLT kernel to merge valid data with preloaded data for remain processing.
        
        Args:
            src_addr: L2 source address (preloaded original data)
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
        
        # Apply offsets (in elements, each element is c16 * ele_bytes bytes)
        src_addr_with_offset = src_addr + src_offset * self.c16 * ele_bytes
        dst_addr_with_offset = dst_addr + dst_offset * self.c16 * ele_bytes
        
        # Create source tensor
        src_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_src_remain', src_addr_with_offset, shape, data_map, strides=src_strides
        )
        
        # Create destination tensor
        dst_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_dst_remain', dst_addr_with_offset, shape, data_map, strides=dst_strides
        )
       
        # Generate DLT kernel
        dlt_merge_kn = self.kp.gen_kernel('DLT', [src_tensor, dst_tensor], name='dlt_merge_remain')
        return dlt_merge_kn

    def create_dlt_copy_full_cores_kn(self, src_addr, dst_addr, core_ids):
        """
        Create DLT kernel to copy full 16-element blocks from specified cores.
        
        Args:
            src_addr: L2 source address (MM2 output with valid data)
            dst_addr: L2 destination address (preloaded buffer)
            core_ids: List of core IDs to copy (e.g., [1, 2, 3] or [3])
        
        Returns:
            DLT kernel for copying full core data
        """
        # Get reference output tensor
        o_ref = self.o_list[0]
        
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
        
        # Create source tensor (linear copy, no custom strides)
        src_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_src_full_cores', src_addr, shape, data_map, strides=None
        )
        
        # Create destination tensor (linear copy, no custom strides)
        dst_tensor = self.lm.gen_l2_tensor(
            o_ref, 'dlt_dst_full_cores', dst_addr, shape, data_map, strides=None
        )
        
        # Generate DLT kernel
        dlt_copy_kn = self.kp.gen_kernel('DLT', [src_tensor, dst_tensor], name='dlt_copy_full_cores')
        return dlt_copy_kn

    def create_decode_mask_kn(self, mask_addr, kv_len, cur_kv_valid_len, offset=0):
        """
        Create TDMA kernel to generate mask for decode attention.
        
        Args:
            mask_addr: L2 address to store the generated mask
            kv_len: Aligned KV sequence length (aligned to 16)
            cur_kv_valid_len: Actual valid KV length
            offset: Position of decode token within 4-element block (cur_q_len_sum % 4)
        
        Returns:
            TDMA kernel for generating decode mask
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
        
        # Mask shape: (4, kv_len aligned to 64) - 4 for alignment
        mask_len = (cur_kv_valid_len + 63) // 64 * 64
        shape = (4, mask_len)
        
        data_map = self._create_data_map(core_idx=0)
        
        # No strides for decode (4 elements)
        dst_strides = None
        
        nop = self.lm.gen_l2_tensor(q_ref, 'nop', mask_addr+offset, shape, data_map, strides=None)
        l2_mask = self.lm.gen_l2_tensor(q_ref, 'l2_mask', mask_addr+offset, shape, data_map, strides=dst_strides)
        
        # Generate TDMA kernel
        mask_kn = self.kp.gen_kernel('TDMA', [nop, l2_mask], name='gen_decode_mask')
        
        attrs = {
            'valid_length': cur_kv_valid_len,
            'left_index': 0,
            'right_index': cur_kv_valid_len,
        }
        self.kp.set_kn_attrs(mask_kn, attrs)
        
        return mask_kn

    def create_gen_mask_kn(self, mask_addr, kv_len, block_idx, local_seq_len, core_ids, mode=True, offset=0, prefix_len=0):
        """
        Create TDMA kernel to generate causal mask for attention.
        
        Args:
            mask_addr: L2 address to store the generated mask
            kv_len: Total KV sequence length (aligned to 16)
            block_idx: Current block index (i in the loop)
            local_seq_len: Size of each Q block (e.g., 64)
            core_ids: List of core IDs
            mode: Layout mode
            offset: Offset for init_index (Q offset within block)
            prefix_len: Prefix cache length for chunk prefill (default 0).
                        For chunk prefill: prefix_len = kv_len - q_len (dist)
                        Query[i] can attend to Key[0...i + prefix_len]
        
        Returns:
            TDMA kernel for generating mask
        
        Note:
            - For normal prefill (stage_flag=0): prefix_len = 0
              mask[row][col] = 0 if (init_index + row) >= col else -inf
            - For chunk prefill (stage_flag=2): prefix_len = kv_len - q_len
              mask[row][col] = 0 if (init_index + row + prefix_len) >= col else -inf
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
        
        # Mask shape: (q_len, kv_len aligned to 64)
        mask_len = (kv_len + 63) // 64 * 64
        shape = (((local_seq_len + 15) // 16) * 16, mask_len)
        
        data_map = self._create_data_map(core_idx=1)
        
        if mode == True:
            dst_len0 = 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, len(core_ids), shape[0] // 16, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, dst_len0, 0]]
        else:
            dst_len1 = len(core_ids)
            dst_str1 = L2.L2_SIZE // L2.DMA_UNITS
            dst_len0 = shape[0] // 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, dst_len1, 1, 1], [1, dst_str1, 0, 0]]
       
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            dst_strides = None
            shape = (local_seq_len, mask_len)

        nop = self.lm.gen_l2_tensor(q_ref, 'nop', mask_addr, shape, data_map, strides=None)
        # Create output mask tensor
        l2_mask = self.lm.gen_l2_tensor(q_ref, 'l2_mask', mask_addr, shape, data_map, strides=dst_strides)

        # Generate TDMA kernel
        mask_kn = self.kp.gen_kernel('TDMA', [nop, l2_mask], name='gen_mask')
        
        # For chunk prefill, add prefix_len to init_index to shift the causal boundary
        # This allows Query[i] to attend to Key[0...i + prefix_len]
        init_index = block_idx * local_seq_len + offset + prefix_len
        right_index = mask_len
        valid_length = local_seq_len * mask_len
        attrs = {
            'valid_length': valid_length,
            'left_index': 0,
            'right_index': right_index,
            'init_index': init_index,
        }
        self.kp.set_kn_attrs(mask_kn, attrs)
        
        return mask_kn

    def create_fill_inf_mask_kn(self, mask_addr, kv_len, local_seq_len, core_ids, mode=True):
        """
        Create TDMA kernel to fill entire mask with -inf.
        
        This is the first step of the two-step causal mask generation approach.
        It fills all positions with -inf as a conservative default.
        
        Args:
            mask_addr: L2 address to store the generated mask
            kv_len: KV sequence length for this tiling (aligned to 16)
            local_seq_len: Size of each Q block (e.g., 64)
            core_ids: List of core IDs
            mode: Layout mode
        
        Returns:
            TDMA kernel that fills entire mask with -inf
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
        
        # Mask shape: (q_len, kv_len aligned to 64)
        mask_len = (kv_len + 63) // 64 * 64
        shape = (((local_seq_len + 15) // 16) * 16, mask_len)
        
        data_map = self._create_data_map(core_idx=1)
        
        if mode == True:
            dst_len0 = 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, len(core_ids), shape[0] // 16, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, dst_len0, 0]]
        else:
            dst_len1 = len(core_ids)
            dst_str1 = L2.L2_SIZE // L2.DMA_UNITS
            dst_len0 = shape[0] // 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, dst_len1, 1, 1], [1, dst_str1, 0, 0]]
       
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            dst_strides = None
            shape = (local_seq_len, mask_len)

        valid_length = local_seq_len * mask_len
        
        nop = self.lm.gen_l2_tensor(q_ref, 'nop_fill', mask_addr, shape, data_map, strides=None)
        l2_mask = self.lm.gen_l2_tensor(q_ref, 'l2_mask_fill', mask_addr, shape, data_map, strides=dst_strides)
        
        fill_inf_kn = self.kp.gen_kernel('TDMA', [nop, l2_mask], name='gen_mask_fill_inf')
        
        # Set init_index = left_index = right_index = mask_len to make all positions fill value0.
        # When local_seq_len==4 (unaligned head), fill with 0 so that no -inf leaks into output.
        fill_attrs = {
            'valid_length': valid_length,
            'left_index': mask_len,
            'right_index': mask_len,
            'init_index': mask_len,
            'tiling_enable': True,
        }
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            fill_attrs['imm_value0'] = 0  # bf16 0; fill_inf produces all-zero mask
        self.kp.set_kn_attrs(fill_inf_kn, fill_attrs)
        
        return fill_inf_kn

    def create_gen_mask_kn_kv_tiling(self, mask_addr, kv_len, block_idx, local_seq_len, core_ids, mode=True, offset=0, kv_offset=0, prefix_len=0):
        """
        Create TDMA kernel to overwrite mask positions that should be 0.
        
        This is the second step of the two-step causal mask generation approach.
        It uses ternary operators to compute parameters and overwrite positions
        where mask[row][col] should be 0 (instead of -inf).
        
        IMPORTANT: Must call create_fill_inf_mask_kn first to fill the mask with -inf!
        
        Args:
            mask_addr: L2 address to store the generated mask
            kv_len: KV sequence length for this tiling (aligned to 16)
            block_idx: Current block index
            local_seq_len: Size of each Q block (e.g., 64)
            core_ids: List of core IDs
            mode: Layout mode
            offset: Q offset within block
            kv_offset: Start position of current KV tiling (can be a variable)
                       For KV Tiling 0: kv_offset = 0
                       For KV Tiling 1: kv_offset = kv_tiling_len
            prefix_len: Prefix cache length for chunk prefill (default 0).
                        For chunk prefill: prefix_len = total_kv_len - q_len
                        Query[i] can attend to Key[0...i + prefix_len]
        
        Returns:
            TDMA kernel for overwriting 0 positions
        
        Note:
            Uses ternary operators to handle all cases uniformly:
            - Case 1: q_offset >= kv_end (all 0)
            - Case 2: q_end <= kv_offset (all -inf, no overwrite)
            - Case 3: q_offset >= kv_offset (standard triangle)
            - Case 4: q_offset < kv_offset (skip rows, then triangle)
            
            Causal condition: mask[row][col] = 0 if (q_offset + row + prefix_len) >= (kv_offset + col) else -inf
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
        
        # Mask shape: (q_len, kv_len aligned to 64)
        mask_len = (kv_len + 63) // 64 * 64
        
        # Calculate key variables first (needed for skip_rows and adjusted_mask_addr)
        # Global Q position range: [q_offset, q_end) where q_offset = block_idx * local_seq_len + offset + prefix_len
        # Global KV position range: [kv_offset, kv_end) where kv_end = kv_offset + mask_len
        global_q_offset = block_idx * local_seq_len + offset + prefix_len
        global_q_end = global_q_offset + local_seq_len
        kv_end = kv_offset + mask_len
        
        # offset_diff = kv_offset - global_q_offset
        # - If offset_diff <= 0: q_offset >= kv_offset (case 1 or 3)
        # - If offset_diff > 0: q_offset < kv_offset (case 2 or 4, need to skip rows)
        offset_diff = kv_offset - global_q_offset
        
        # skip_rows: number of rows to skip (only when 0 < offset_diff < local_seq_len)
        # These rows are completely in upper-right, should remain -inf
        skip_rows = TernaryOp(offset_diff, 0, op='>',
                              if_expr=TernaryOp(offset_diff, local_seq_len, op='<',
                                                if_expr=offset_diff, else_expr=0),
                              else_expr=0)
        
        # Calculate actual_rows: number of rows to process (local_seq_len - skip_rows)
        actual_rows = local_seq_len - skip_rows
        
        # Adjusted mask address: skip_rows * mask_len * 2 bytes (fp16)
        # This offsets the destination address to start from the correct row
        addr_offset = skip_rows * mask_len * 2  # 2 bytes per fp16 element
        adjusted_mask_addr = mask_addr + addr_offset
    
        # Shape for actual work: (actual_rows aligned to 16, mask_len)
        # Note: actual_rows may be symbolic, so we use local_seq_len for shape definition
        # but valid_length will control the actual write range
        shape = (((local_seq_len + 15) // 16) * 16, mask_len)
        
        data_map = self._create_data_map(core_idx=1)
        
        if mode == True:
            dst_len0 = 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, len(core_ids), shape[0] // 16, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, dst_len0, 0]]
        else:
            dst_len1 = len(core_ids)
            dst_str1 = L2.L2_SIZE // L2.DMA_UNITS
            dst_len0 = shape[0] // 4 * mask_len * 2 // L2.DMA_UNITS
            dst_strides = [[dst_len0, dst_len1, 1, 1], [1, dst_str1, 0, 0]]
       
        if isinstance(local_seq_len, int) and local_seq_len == 4:
            dst_strides = None
            shape = (local_seq_len, mask_len)

        # Use adjusted_mask_addr to start from the correct row after skip_rows
        nop = self.lm.gen_l2_tensor(q_ref, 'nop_overwrite', adjusted_mask_addr, shape, data_map, strides=None)
        l2_mask = self.lm.gen_l2_tensor(q_ref, 'l2_mask_overwrite', adjusted_mask_addr, shape, data_map, strides=dst_strides)
        
        overwrite_kn = self.kp.gen_kernel('TDMA', [nop, l2_mask], name='gen_mask_overwrite')
        
        # no_work: entire tile should be -inf (case 2: q_end <= kv_offset, or offset_diff >= local_seq_len)
        # In this case, set init_index = left_index = right_index = mask_len to skip overwriting
        no_work_cond = TernaryOp(global_q_end, kv_offset, op='<=',
                                  if_expr=1,
                                  else_expr=TernaryOp(offset_diff, local_seq_len, op='>=',
                                                      if_expr=1, else_expr=0))
        
        # all_unmasked: entire tile should be 0 (case 1: q_offset >= kv_end)
        # In this case, init_index = mask_len - 1, left_index = 0, right_index = mask_len - 1
        all_unmasked_cond = TernaryOp(global_q_offset, kv_end, op='>=', if_expr=1, else_expr=0)
        
        # Calculate init_index using nested ternary operators:
        # - no_work: mask_len (skip all)
        # - all_unmasked: mask_len - 1 (overwrite all)
        # - offset_diff <= 0 (case 3): global_q_offset - kv_offset = -offset_diff
        # - offset_diff > 0 (case 4): 0 (start from adjusted position after skip_rows)
        base_init = TernaryOp(offset_diff, 0, op='<=',
                              if_expr=global_q_offset - kv_offset,  # -offset_diff
                              else_expr=0)
        
        init_index = TernaryOp(no_work_cond, 1, op='>=',
                               if_expr=mask_len,
                               else_expr=TernaryOp(all_unmasked_cond, 1, op='>=',
                                                   if_expr=mask_len - 1,
                                                   else_expr=base_init))
        
        # left_index: 0 for overwrite, mask_len for no_work
        left_index = TernaryOp(no_work_cond, 1, op='>=',
                               if_expr=mask_len,
                               else_expr=0)
        
        # right_index: 
        # - no_work: mask_len (must be >= left_index = mask_len)
        # - otherwise: mask_len - 1 (satisfies >= init_index since init_index <= mask_len - 1)
        # Note: Using simpler logic to avoid nested ternary issues
        # When base_init >= mask_len, use base_init; otherwise use mask_len - 1
        work_right_index = TernaryOp(base_init, mask_len - 1, op='>=',
                                     if_expr=base_init,
                                     else_expr=mask_len)
        right_index = TernaryOp(no_work_cond, 1, op='>=',
                                if_expr=mask_len,
                                else_expr=work_right_index)
        
        # valid_length: actual_rows * mask_len = (local_seq_len - skip_rows) * mask_len
        # Note: when no_work, skip_rows=0 but init/left/right make it safe
        valid_length = actual_rows * mask_len
        
        overwrite_attrs = {
            'valid_length': valid_length,
            'left_index': left_index,
            'right_index': right_index,
            'init_index': init_index,
            "tiling_enable": True,
        }
        self.kp.set_kn_attrs(overwrite_kn, overwrite_attrs)
        
        return overwrite_kn

    def create_softmax_kn(self, lhs_addr, rhs_addr, o_addr, q_len, kv_len, cores=L2.CORE_NUM):
        """
        Create softmax kernel for attention scores.
        
        Args:
            lhs_addr: L2 address of left-hand side tensor (attention scores)
            rhs_addr: L2 address of right-hand side tensor (mask)
            o_addr: L2 address of output tensor (softmax probabilities)
            q_len: Query sequence length
            kv_len: Key-Value sequence length (aligned)
            cores: Number of cores to use
        
        Returns:
            Elementwise kernel for softmax operation
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
        
        # Softmax shape: (kv_len // 16, q_len, 16)
        if isinstance(q_len, int):
            shape = (q_len, kv_len)
        else:
            shape = (64, kv_len)
        
        # Create data map for L2 tensor distribution
        data_map = self._create_data_map(core_idx=0, cores=cores)
        if cores == L2.CORE_NUM:
            lhs_strides = [[16 * 2 // L2.VECTOR_UNITS, shape[1] // 16, shape[0] // L2.CORE_NUM, 1], 
            [1, shape[0] // L2.CORE_NUM * 16 * 2 // L2.VECTOR_UNITS, 16 * 2 // L2.VECTOR_UNITS, 0]]
        else:
            lhs_strides = [[16 * 2 // L2.VECTOR_UNITS, shape[1] // 16, shape[0] // cores, 1], 
            [1, shape[0] // cores * 16 * 2 // L2.VECTOR_UNITS, 16 * 2 // L2.VECTOR_UNITS, 0]]
        # Create left-hand side tensor (attention scores from mm1)
        l2_lhs = self.lm.gen_l2_tensor(q_ref, 'softmax_lhs', lhs_addr, shape, data_map, strides=lhs_strides)
        
        # Create right-hand side tensor (mask)
        if cores == L2.CORE_NUM:
            rhs_strides = [[(kv_len + 15) // 16 * 16 * 2 // L2.VECTOR_UNITS, shape[0] // L2.CORE_NUM, 1, 1], 
            [1, (kv_len + 63) // 64 * 64 * 2 // L2.VECTOR_UNITS, 0, 0]]
        else:
            rhs_strides = [[(kv_len + 15) // 16 * 16 * 2 // L2.VECTOR_UNITS, shape[0] // cores, 1, 1], 
            [1, (kv_len + 63) // 64 * 64 * 2 // L2.VECTOR_UNITS, 0, 0]]
        l2_rhs = self.lm.gen_l2_tensor(q_ref, 'softmax_rhs', rhs_addr, shape, data_map, strides=rhs_strides)
        
        scalar = self.lm.gen_scalar_tensor(q_ref, "scalar", scalar=1 / np.sqrt(self.head_dim))

        dst_strides = lhs_strides
        # Create output tensor (softmax probabilities)
        l2_o = self.lm.gen_l2_tensor(q_ref, 'softmax_o', o_addr, shape, data_map, strides=dst_strides)
        
        # Generate Elementwise kernel for softmax
        softmax_kn = self.kp.gen_kernel('SoftMax', [l2_lhs, scalar, l2_rhs, l2_o], name='softmax', cores=cores)
        
        # Set softmax attributes
        softmax_attrs = self.ka.gen_softmax_attrs(is_large=False)
        self.kp.set_kn_attrs(softmax_kn, softmax_attrs)
        return softmax_kn

    def create_mulsadd_kn(self, score_addr, mask_addr, dst_addr, q_len, kv_len, scalar=None, cores=L2.CORE_NUM):
        """
        Create MulsAdd kernel to apply softmax scale and mask to attention scores.
        
        Computes: dst = score * scalar + mask
        
        Args:
            score_addr: L2 address of attention scores
            mask_addr: L2 address of mask
            dst_addr: L2 address for output
            q_len: Query sequence length
            kv_len: Key-Value sequence length (aligned)
            scalar: Softmax scale value (default: 1/sqrt(head_dim))
            cores: Number of cores to use
        
        Returns:
            MulsAdd kernel
        """
        # Get reference tensor for dtype
        q_ref = self.i_list[0]
       
        # Default scalar: 1/sqrt(head_dim)
        if scalar is None:
            scalar = 1.0 / np.sqrt(self.head_dim)
        
        # Shape: (q_len, kv_len) - same as softmax
        if isinstance(q_len, int):
            shape = (q_len, kv_len)
        else:
            shape = (64, kv_len)
        
        # Create data map for L2 tensor distribution
        data_map = self._create_data_map(core_idx=0, cores=cores)
        if isinstance(q_len, int) and q_len == 4:
            data_map = self._create_data_map(core_idx=0, cores=1)
            cores = 1
        # Score strides - same as softmax lhs_strides
        if cores == L2.CORE_NUM:
            score_strides = [[16 * 2 // L2.VECTOR_UNITS, shape[1] // 16, shape[0] // L2.CORE_NUM, 1], 
                            [1, shape[0] // L2.CORE_NUM * 16 * 2 // L2.VECTOR_UNITS, 16 * 2 // L2.VECTOR_UNITS, 0]]
        else:
            score_strides = [[16 * 2 // L2.VECTOR_UNITS, shape[1] // 16, shape[0] // cores, 1], 
                            [1, shape[0] // cores * 16 * 2 // L2.VECTOR_UNITS, 16 * 2 // L2.VECTOR_UNITS, 0]]
        
        # Create score tensor (lhs: to be multiplied by scalar) - dtype same as q_ref
        score_tensor = self.lm.gen_l2_tensor(q_ref, 'mulsadd_score', score_addr, shape, data_map, strides=score_strides)
        
        # Mask strides - same as softmax rhs_strides
        if cores == L2.CORE_NUM:
            mask_strides = [[(kv_len + 15) // 16 * 16 * 2 // L2.VECTOR_UNITS, shape[0] // L2.CORE_NUM, 1, 1], 
                           [1, (kv_len + 63) // 64 * 64 * 2 // L2.VECTOR_UNITS, 0, 0]]
        else:
            mask_strides = [[(kv_len + 15) // 16 * 16 * 2 // L2.VECTOR_UNITS, shape[0] // cores, 1, 1], 
                           [1, (kv_len + 63) // 64 * 64 * 2 // L2.VECTOR_UNITS, 0, 0]]
        
        # Create mask tensor (rhs: to be added) - dtype same as q_ref
        mask_tensor = self.lm.gen_l2_tensor(q_ref, 'mulsadd_mask', mask_addr, shape, data_map, strides=mask_strides)
        
        # Create scalar tensor
        scalar_tensor = self.lm.gen_scalar_tensor(q_ref, 'mulsadd_scalar', scalar=np.float32(scalar))
      
        # Output strides - same as score strides
        
        # Create output tensor - dtype same as q_ref
        dst_tensor = self.lm.gen_l2_tensor(q_ref, 'mulsadd_dst', dst_addr, shape, data_map, strides=None)
        
        # MulsAdd kernel: output = score * scalar + mask
        mulsadd_kn = self.kp.gen_kernel('MulsAdd', [score_tensor, mask_tensor, scalar_tensor, dst_tensor], name='mulsadd', cores=cores)
        return mulsadd_kn

