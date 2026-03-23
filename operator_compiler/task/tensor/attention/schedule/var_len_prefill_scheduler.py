"""
Variable Length Prefill Scheduler.

This module provides the VarLenPrefillScheduler class for variable length
multi-head attention prefill stage.
"""

from AGOPS.utility import Var, SHJob, SHType, L2, TernaryOp
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler


class VarLenPrefillScheduler(VarLenScheduler):
    """
    Scheduler for PD Fused MHA Prefill stage.
    Handles kernel creation and scheduling for prefill attention (TINY mode only).
    """

    def __init__(self, i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads, round_times):
        """
        Initialize PD Prefill Scheduler.
        
        Args:
            i_list: List of input tensors
            o_list: List of output tensors
            sbarrier: Scalar barrier
            wbarrier: Wait barrier
            attrs: Operator attributes dict
            qkv_pertile_heads: [q_heads, k_heads, v_heads] per tile
            round_times: Number of NOC round times for heads < 1
        """
        super().__init__(i_list, o_list, sbarrier, wbarrier, attrs, qkv_pertile_heads)
        self.round_times = round_times

    def tiny_forward_unaligned(self, job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill kernels for TINY mode when cur_q_len_sum % 4 != 0.
        
        This handles the case where Q data is not aligned to 4-core boundary,
        requiring special handling for data distribution across cores.
        
        Args:
            job: SHJob instance to add kernels to
            loc_map: Memory location map
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len (for prefix caching, may differ from q_len)
            cur_q_len_sum: Cumulative sum of q_lengths (not aligned to 4)
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes  # uint32 = 4 bytes
        
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
        # Output TCM address: similar to Q, write back to same location or dedicated output
        o_base_addr = self.o_list[0].addr + (cur_q_len_sum // 4) * 4 * 16 * q_ele_bytes + head_offset
       
        # K index TCM address: KIdx tensor address + offset
        # cur_kv_len_sum is cumulative kv block count, each index 4 bytes
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        # V index TCM address: VIdx tensor address + offset
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
        
        # Calculate aligned kv_len and kv_blocks
        kv_len = (cur_kv_valid_len + 15) // 16 * 16
        kv_blocks = (cur_kv_valid_len + 15) // 16  # kv_len // 16
       
        #consider valid_len > 4
        load_q_kn = self.create_load_q_kn(
            tcm_addr=q_base_addr,
            l2_addr=loc_map['Q_addr'],
            seq_length=4
        )
        self.kp.set_barrier(load_q_kn, [0], [])
        job._fn(load_q_kn)
      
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
        
        load_v_idx_kn = self.create_load_v_idx_kn(
            tcm_addr=v_idx_tcm_addr,
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_idx_kn, [6], [])
        job._fn(load_v_idx_kn)
        
        load_v_cache_kn = self.create_load_v_cache_kn(
            l2_addr=loc_map['V_addr'],
            kv_blocks=kv_blocks
        )
        self.kp.set_barrier(load_v_cache_kn, [7], [6])
        job._fn(load_v_cache_kn)
        
        offset = cur_q_len_sum % 4
        actual_remain = TernaryOp(cur_q_valid_len, 4 - offset, '<', cur_q_valid_len, 4 - offset)
        # For chunk prefill, prefix_len = kv_len - q_len
        prefix_len = cur_kv_valid_len - cur_q_valid_len
        gen_mask_kn = self.create_gen_mask_kn(
            mask_addr=loc_map['mask_addr'] + offset * ((cur_kv_valid_len + 63) // 64 * 64) * 2,
            kv_len=kv_len,
            block_idx=0,
            local_seq_len=4,
            core_ids=range(1),
            prefix_len=prefix_len
        )
        self.kp.set_barrier(gen_mask_kn, [4], [])
        job._fn(gen_mask_kn)
    
        mm1_kn = self.create_mm1_kn(
            m=4,
            k=self.head_dim,
            n=kv_len,
            f_addr=loc_map['Q_addr'],
            w_addr=loc_map['K_addr'],
            o_addr=loc_map.get('ofeature_mm_1', 0),
            cores = 1,
        )
        self.kp.set_barrier(mm1_kn, [3], [0, 2])
        job._fn(mm1_kn)

        softmax_kn = self.create_softmax_kn(loc_map['ofeature_mm_1'], 
        loc_map['mask_addr'], loc_map['softmax_dst'], 4, kv_len,
        cores = 1)
        self.kp.set_barrier(softmax_kn, [5], [3, 4])
        job._fn(softmax_kn)

        mm2_kn = self.create_mm2_kn(
            m=4,
            k=kv_len,
            n=self.head_dim,
            f_addr=loc_map['softmax_dst'],
            w_addr=loc_map['V_addr'],
            o_addr=loc_map.get('ofeature_mm_2', 0),
            cores = 1
        )
        self.kp.set_barrier(mm2_kn, [8], [5, 7])
        job._fn(mm2_kn)
        
        # ========== Read-before-write pattern for unaligned case ==========
        # Load original output data to preload_addr
        preload_addr = loc_map['Q_addr']
        load_output_remain_kn = self.create_load_output_for_remain_kn(
            tcm_addr=o_base_addr,
            l2_addr=preload_addr,
            seq_length=4,
        )
        self.kp.set_barrier(load_output_remain_kn, [10], [8])
        job._fn(load_output_remain_kn)
        # Calculate actual remain: elements in this 4-element block that are valid

        # Use DLT to merge valid MM2 output with preloaded data
        dlt_merge_kn = self.create_dlt_merge_remain_kn(
            src_addr=loc_map.get('ofeature_mm_2', 0),
            dst_addr=preload_addr,
            core_remain_len=actual_remain,
            core_id=0,
            src_offset = offset,
            dst_offset = offset,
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

        # ========== Process remaining Q blocks (64 elements each) ==========
        # After processing the first unaligned 4-element block, 
        # the remaining data is 4-aligned
        remaining_len = cur_q_valid_len - actual_remain
        
        # Calculate new base addresses for the remaining processing
        # The first 4-element block ends at (cur_q_len_sum // 4 + 1) * 4
        new_q_base = q_base_addr + 4 * 16 * q_ele_bytes
        new_o_base = o_base_addr + 4 * 16 * q_ele_bytes
        
        local_seq_len = 64
        i = Var('i', dtype=SHType.int32)
        job._var_init(i, SHType.int32, 0)
        with job._initial_for(i, i < remaining_len // local_seq_len, 1):
            # Load Q kernel
            load_q_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len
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
            
            # Load V index kernel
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
            
            # Generate causal mask
            # For chunk prefill, prefix_len = kv_len - q_len
            prefix_len = cur_kv_valid_len - cur_q_valid_len
            gen_mask_kn = self.create_gen_mask_kn(
                mask_addr=loc_map.get('mask_addr', 0),
                kv_len=kv_len,
                block_idx=i,
                local_seq_len=local_seq_len,
                core_ids=range(L2.CORE_NUM),
                offset = actual_remain,
                prefix_len=prefix_len
            )
            self.kp.set_barrier(gen_mask_kn, [4], [])
            job._fn(gen_mask_kn)
            
            # Matmul1: Q @ K^T -> score
            mm1_kn = self.create_mm1_kn(
                m=local_seq_len,
                k=self.head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', 0)
            )
            self.kp.set_barrier(mm1_kn, [3], [0, 2])
            job._fn(mm1_kn)
            
            # Softmax
            softmax_kn = self.create_softmax_kn(
                loc_map['ofeature_mm_1'], 
                loc_map['mask_addr'], 
                loc_map['softmax_dst'], 
                local_seq_len, 
                kv_len
            )
            self.kp.set_barrier(softmax_kn, [5], [3, 4])
            job._fn(softmax_kn)
            
            # Matmul2: softmax(QK^T) @ V -> output
            mm2_kn = self.create_mm2_kn(
                m=local_seq_len,
                k=kv_len,
                n=self.head_dim,
                f_addr=loc_map['softmax_dst'],
                w_addr=loc_map['V_addr'],
                o_addr=loc_map.get('ofeature_mm_2', 0)
            )
            self.kp.set_barrier(mm2_kn, [8], [5, 7])
            job._fn(mm2_kn)
            
            # Store output
            store_output_kn = self.create_store_output_kn(
                tcm_addr=new_o_base + i * local_seq_len * 16 * q_ele_bytes,
                l2_addr=loc_map.get('ofeature_mm_2', 0),
                seq_length=local_seq_len
            )
            self.kp.set_barrier(store_output_kn, [9], [8])
            job._fn(store_output_kn)
            
            job.scalar_wait(False, [9])
        
        # ========== Process remain part (if any) ==========
        # remain_len = cur_valid_len - actual_remain - i * local_seq_len
        # Since i = remaining_len // local_seq_len after loop, 
        # remain_len = remaining_len % local_seq_len
        full_blocks = remaining_len // local_seq_len
        remain_len = remaining_len % local_seq_len
        
        with job._if(remain_len != 0):
            remain_offset = full_blocks * local_seq_len
            
            # Load Q kernel for remain
            load_q_remain_kn = self.create_load_q_kn(
                tcm_addr=new_q_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=loc_map['Q_addr'],
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(load_q_remain_kn, [0], [])
            job._fn(load_q_remain_kn)
            
            # Load K index kernel
            load_k_idx_remain_kn = self.create_load_k_idx_kn(
                tcm_addr=k_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_idx_remain_kn, [1], [])
            job._fn(load_k_idx_remain_kn)
            
            # Load K cache kernel with gather
            load_k_cache_remain_kn = self.create_load_k_cache_kn(
                l2_addr=loc_map['K_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_k_cache_remain_kn, [2], [1])
            job._fn(load_k_cache_remain_kn)
            
            # Load V index kernel
            load_v_idx_remain_kn = self.create_load_v_idx_kn(
                tcm_addr=v_idx_tcm_addr,
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_idx_remain_kn, [6], [])
            job._fn(load_v_idx_remain_kn)
            
            # Load V cache kernel with gather
            load_v_cache_remain_kn = self.create_load_v_cache_kn(
                l2_addr=loc_map['V_addr'],
                kv_blocks=kv_blocks
            )
            self.kp.set_barrier(load_v_cache_remain_kn, [7], [6])
            job._fn(load_v_cache_remain_kn)
            
            # Generate causal mask for remain block
            # offset = actual_remain + full_blocks * local_seq_len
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
            self.kp.set_barrier(gen_mask_remain_kn, [4], [])
            job._fn(gen_mask_remain_kn)
            
            # Matmul1: Q @ K^T -> score
            mm1_remain_kn = self.create_mm1_kn(
                m=local_seq_len,
                k=self.head_dim,
                n=kv_len,
                f_addr=loc_map['Q_addr'],
                w_addr=loc_map['K_addr'],
                o_addr=loc_map.get('ofeature_mm_1', 0)
            )
            self.kp.set_barrier(mm1_remain_kn, [3], [0, 2])
            job._fn(mm1_remain_kn)
            
            # Softmax
            softmax_remain_kn = self.create_softmax_kn(
                loc_map['ofeature_mm_1'], 
                loc_map['mask_addr'], 
                loc_map['softmax_dst'], 
                local_seq_len, 
                kv_len
            )
            self.kp.set_barrier(softmax_remain_kn, [5], [3, 4])
            job._fn(softmax_remain_kn)
            
            # Matmul2
            mm2_remain_kn = self.create_mm2_kn(
                m=local_seq_len,
                k=kv_len,
                n=self.head_dim,
                f_addr=loc_map['softmax_dst'],
                w_addr=loc_map['V_addr'],
                o_addr=loc_map.get('ofeature_mm_2', 0)
            )
            self.kp.set_barrier(mm2_remain_kn, [8], [5, 7])
            job._fn(mm2_remain_kn)
            
            # Read-before-write: load original output for remain
            remain_preload_addr = loc_map['Q_addr']
            load_output_remain_kn = self.create_load_output_for_remain_kn(
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=remain_preload_addr,
                seq_length=local_seq_len
            )
            self.kp.set_barrier(load_output_remain_kn, [10], [8])
            job._fn(load_output_remain_kn)
            
            # Calculate core_id and core_remain_len for DLT
            # remain_len = cur_valid_len - actual_remain - full_blocks * local_seq_len
            core_id = remain_len // 16
            core_remain_len = remain_len % 16
            
            # DLT merge logic (similar to tiny_forward)
            with job._if(core_id == 0):
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=0,
                    )
                    self.kp.set_barrier(dlt_merge_kn, [12], [10])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [10])
                    job.scalar_set([12])

            with job._elif(core_id == 1):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0],
                )
                self.kp.set_barrier(move_kn, [11], [10])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=1,
                    )
                    self.kp.set_barrier(dlt_merge_kn, [12], [11])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [11])
                    job.scalar_set([12])

            with job._elif(core_id == 2):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0, 1],
                )
                self.kp.set_barrier(move_kn, [11], [10])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=2,
                    )
                    self.kp.set_barrier(dlt_merge_kn, [12], [11])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [11])
                    job.scalar_set([12])

            with job._elif(core_id == 3):
                move_kn = self.create_dlt_copy_full_cores_kn(
                    src_addr=loc_map.get('ofeature_mm_2', 0),
                    dst_addr=remain_preload_addr,
                    core_ids=[0, 1, 2],
                )
                self.kp.set_barrier(move_kn, [11], [10])
                job._fn(move_kn)
                with job._if(core_remain_len != 0):
                    dlt_merge_kn = self.create_dlt_merge_remain_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=remain_preload_addr,
                        core_remain_len=core_remain_len,
                        core_id=3,
                    )
                    self.kp.set_barrier(dlt_merge_kn, [12], [11])
                    job._fn(dlt_merge_kn)
                with job._else():
                    job.scalar_wait(False, [11])
                    job.scalar_set([12])

            # Store merged output
            store_output_remain_kn = self.create_store_output_kn(
                tcm_addr=new_o_base + remain_offset * 16 * q_ele_bytes,
                l2_addr=remain_preload_addr,
                seq_length=local_seq_len,
                mode=False
            )
            self.kp.set_barrier(store_output_remain_kn, [9], [12])
            job._fn(store_output_remain_kn)
            
            job.scalar_wait(False, [9])

        return job
        
    def tiny_forward(self, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill kernels for TINY mode (kv_len <= 256).
        
        Args:
            loc_map: Memory location map
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len (for prefix caching, may differ from q_len)
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing prefill kernels
        """
        job = SHJob()
        head_no = Var("head_no", dtype=SHType.int32)
        q_ele_bytes = self.i_list[0].ele_bytes
        k_idx_ele_bytes = self.i_list[3].ele_bytes  # uint32 = 4 bytes
        
        head_offset = head_no * self.head_dim * self.i_list[0].shape[-2] * q_ele_bytes
        q_base_addr = self.i_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        # Output TCM address: similar to Q, write back to same location or dedicated output
        o_base_addr = self.o_list[0].addr + cur_q_len_sum * 16 * q_ele_bytes + head_offset
        
        # K index TCM address: KIdx tensor address + offset
        # cur_kv_len_sum is cumulative kv block count, each index 4 bytes
        k_idx_tcm_addr = self.i_list[3].addr + cur_kv_len_sum * k_idx_ele_bytes
        # V index TCM address: VIdx tensor address + offset
        v_idx_tcm_addr = self.i_list[4].addr + cur_kv_len_sum * k_idx_ele_bytes
    
        # Check if cur_q_len_sum is aligned to 4
        with job._if(cur_q_len_sum % 4 == 0):
            # Calculate aligned kv_len and kv_blocks
            kv_len = (cur_kv_valid_len + 15) // 16 * 16
            kv_blocks = (cur_kv_valid_len + 15) // 16  # kv_len // 16
            
            # Loop over seq_len with block size 64
            i = Var('i', dtype=SHType.int32)
            local_seq_len = 64
            job._var_init(i, SHType.int32, 0)
            with job._initial_for(i, i < cur_q_valid_len // local_seq_len, 1):
                # Load Q kernel
                load_q_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len
                )
                self.kp.set_barrier(load_q_kn, [0], [])
                job._fn(load_q_kn)
           
                # Load K index kernel
                # K index loads from TCM to DMA internal buffer for gather operation
                load_k_idx_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_kn, [1], [])
                job._fn(load_k_idx_kn)
                
                # Load K cache kernel with gather (base address is 0)
                load_k_cache_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_kn, [2], [1])  # wait for k_idx
                job._fn(load_k_cache_kn)
                
                # Load V index kernel
                # V index loads from TCM to DMA internal buffer for gather operation
                load_v_idx_kn = self.create_load_v_idx_kn(
                    tcm_addr=v_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_idx_kn, [6], [])
                job._fn(load_v_idx_kn)
                
                # Load V cache kernel with gather (base address is 0)
                load_v_cache_kn = self.create_load_v_cache_kn(
                    l2_addr=loc_map['V_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_cache_kn, [7], [6])  # wait for v_idx
                job._fn(load_v_cache_kn)
           
                # Generate causal mask using TDMA
                # Mask is generated based on block index i and cur_q_valid_len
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
                self.kp.set_barrier(gen_mask_kn, [4], [])
                job._fn(gen_mask_kn)
          
                # Matmul1: Q @ K^T -> score
                # m = local_seq_len, k = head_dim, n = kv_len
                mm1_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=self.head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', 0)
                )
           
                self.kp.set_barrier(mm1_kn, [3], [0, 2])  # wait for Q and K
                job._fn(mm1_kn)
           
                softmax_kn = self.create_softmax_kn(loc_map['ofeature_mm_1'], loc_map['mask_addr'], loc_map['softmax_dst'], local_seq_len, kv_len)
                self.kp.set_barrier(softmax_kn, [5], [3, 4])
                job._fn(softmax_kn)
                
                # Matmul2: softmax(QK^T) @ V -> output
                # m = local_seq_len, k = kv_len, n = head_dim
                mm2_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=self.head_dim,
                    f_addr=loc_map['softmax_dst'],
                    w_addr=loc_map['V_addr'],
                    o_addr=loc_map.get('ofeature_mm_2', 0)
                )
                self.kp.set_barrier(mm2_kn, [8], [5, 7])  # wait for softmax and V
                job._fn(mm2_kn)
                
                # Store output: write mm2 output from L2 to TCM
                store_output_kn = self.create_store_output_kn(
                    tcm_addr=o_base_addr + i * local_seq_len * 16 * q_ele_bytes,
                    l2_addr=loc_map.get('ofeature_mm_2', 0),
                    seq_length=local_seq_len
                )

                self.kp.set_barrier(store_output_kn, [9], [8])  # wait for mm2
                job._fn(store_output_kn)
            
                job.scalar_wait(False, [9])  # wait for store output
        
            # ========== Remain part processing ==========
            # Calculate aligned length and check if there's remain using modulo
            full_blocks = cur_q_valid_len // local_seq_len
        
            # If aligned_len % local_seq_len != 0, there's remain to process
            with job._if(cur_q_valid_len % local_seq_len != 0):
                # Remain part: read full local_seq_len (64) block, compute, then write back
                # Use read-before-write pattern to preserve data beyond valid range
                remain_offset = full_blocks * local_seq_len
                
                # Load Q kernel - same as normal, just different TCM address
                load_q_remain_kn = self.create_load_q_kn(
                    tcm_addr=q_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=loc_map['Q_addr'],
                    seq_length=local_seq_len,
                    mode = False,
                )
                self.kp.set_barrier(load_q_remain_kn, [0], [])
                job._fn(load_q_remain_kn)
                
                # Load K index kernel
                load_k_idx_remain_kn = self.create_load_k_idx_kn(
                    tcm_addr=k_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_idx_remain_kn, [1], [])
                job._fn(load_k_idx_remain_kn)
                
                # Load K cache kernel with gather
                load_k_cache_remain_kn = self.create_load_k_cache_kn(
                    l2_addr=loc_map['K_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_k_cache_remain_kn, [2], [1])
                job._fn(load_k_cache_remain_kn)
                
                # Load V index kernel
                load_v_idx_remain_kn = self.create_load_v_idx_kn(
                    tcm_addr=v_idx_tcm_addr,
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_idx_remain_kn, [6], [])
                job._fn(load_v_idx_remain_kn)
                
                # Load V cache kernel with gather
                load_v_cache_remain_kn = self.create_load_v_cache_kn(
                    l2_addr=loc_map['V_addr'],
                    kv_blocks=kv_blocks
                )
                self.kp.set_barrier(load_v_cache_remain_kn, [7], [6])
                job._fn(load_v_cache_remain_kn)
                
                # Generate causal mask - block_idx is full_blocks (the remain block index)
                # For chunk prefill, prefix_len = kv_len - q_len
                prefix_len = cur_kv_valid_len - cur_q_valid_len
                gen_mask_remain_kn = self.create_gen_mask_kn(
                    mask_addr=loc_map.get('mask_addr', 0),
                    kv_len=kv_len,
                    block_idx=full_blocks,
                    local_seq_len=local_seq_len,
                    core_ids=range(L2.CORE_NUM),
                    mode=False,
                    prefix_len=prefix_len
                )
                self.kp.set_barrier(gen_mask_remain_kn, [4], [])
                job._fn(gen_mask_remain_kn)
                
                # Matmul1: Q @ K^T -> score
                mm1_remain_kn = self.create_mm1_kn(
                    m=local_seq_len,
                    k=self.head_dim,
                    n=kv_len,
                    f_addr=loc_map['Q_addr'],
                    w_addr=loc_map['K_addr'],
                    o_addr=loc_map.get('ofeature_mm_1', 0)
                )
                self.kp.set_barrier(mm1_remain_kn, [3], [0, 2])
                job._fn(mm1_remain_kn)
                
                # Softmax
                softmax_remain_kn = self.create_softmax_kn(
                    loc_map['ofeature_mm_1'], 
                    loc_map['mask_addr'], 
                    loc_map['softmax_dst'], 
                    local_seq_len, 
                    kv_len
                )
                self.kp.set_barrier(softmax_remain_kn, [5], [3, 4])
                job._fn(softmax_remain_kn)
                
                # Matmul2: softmax(QK^T) @ V -> output
                # Output goes to ofeature_mm_2, but contains dirty data beyond remain_len
                mm2_remain_kn = self.create_mm2_kn(
                    m=local_seq_len,
                    k=kv_len,
                    n=self.head_dim,
                    f_addr=loc_map['softmax_dst'],
                    w_addr=loc_map['V_addr'],
                    o_addr=loc_map.get('ofeature_mm_2', 0)
                )
                self.kp.set_barrier(mm2_remain_kn, [8], [5, 7])  # wait for softmax and V
                job._fn(mm2_remain_kn)
                
                # ========== Read-before-write pattern for remain ==========
                # Step 1: Load original TCM data to a temporary L2 address (reuse Q_addr)
                # This data contains the valid values beyond remain_len that we need to preserve
                preload_addr = loc_map['Q_addr']  # Reuse Q buffer since Q is no longer needed
                load_output_remain_kn = self.create_load_output_for_remain_kn(
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len,
                )
                self.kp.set_barrier(load_output_remain_kn, [10], [8])  # wait for mm2
                job._fn(load_output_remain_kn)
                
                # Step 2: Calculate full_cores and core_remain_len
                # Data is distributed across 4 cores, each with 16 elements
                # full_cores: number of cores with all 16 elements valid
                # core_remain_len: valid elements in the partial core (0-15)
                actual_remain = cur_q_valid_len - remain_offset
                core_id = actual_remain // 16
                core_remain_len = actual_remain % 16
       
                # Step 3: Use DLT to copy valid portion from MM2 output to preloaded buffer
                # This merges valid computed data with original data beyond actual_remain
                with job._if(core_id == 0):
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=0,
                        )
                        self.kp.set_barrier(dlt_merge_kn, [12], [10])  # wait for preload
                        job._fn(dlt_merge_kn)
                    with job._else():
                        job.scalar_wait(False, [10])
                        job.scalar_set([12])

                with job._elif(core_id==1):

                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0],
                    )
                    self.kp.set_barrier(move_kn, [11], [10])  # wait for preload
                    job._fn(move_kn)
        
                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=1,
                        )
                        self.kp.set_barrier(dlt_merge_kn, [12], [11])  # wait for preload
                        job._fn(dlt_merge_kn)

                    with job._else():
                        job.scalar_wait(False, [11])
                        job.scalar_set([12])


                with job._elif(core_id==2):
                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0, 1],
                    )
                    self.kp.set_barrier(move_kn, [11], [10])  # wait for preload
                    job._fn(move_kn)

                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=2,
                        )
                        self.kp.set_barrier(dlt_merge_kn, [12], [11])  # wait for preload
                        
                        job._fn(dlt_merge_kn)

                    with job._else():
                        job.scalar_wait(False, [11])
                        job.scalar_set([12])          

                with job._elif(core_id==3):
                    move_kn = self.create_dlt_copy_full_cores_kn(
                        src_addr=loc_map.get('ofeature_mm_2', 0),
                        dst_addr=preload_addr,
                        core_ids=[0, 1, 2],
                    )
                    self.kp.set_barrier(move_kn, [11], [10])  # wait for preload
                    job._fn(move_kn)

                    with job._if(core_remain_len != 0):
                        dlt_merge_kn = self.create_dlt_merge_remain_kn(
                            src_addr=loc_map.get('ofeature_mm_2', 0),
                            dst_addr=preload_addr,
                            core_remain_len=core_remain_len,
                            core_id=3,
                        )
                        self.kp.set_barrier(dlt_merge_kn, [12], [11])  # wait for preload
                        job._fn(dlt_merge_kn)        

                    with job._else():
                        job.scalar_wait(False, [11])
                        job.scalar_set([12])       

                # Store output: write back full block (now contains correct merged data)
                store_output_remain_kn = self.create_store_output_kn(
                    tcm_addr=o_base_addr + remain_offset * 16 * q_ele_bytes,
                    l2_addr=preload_addr,
                    seq_length=local_seq_len,
                    mode = False
                )
                self.kp.set_barrier(store_output_remain_kn, [9], [12])  # wait for DLT merge
                job._fn(store_output_remain_kn)
                
                job.scalar_wait(False, [9])
        
        with job._else():
            # Handle unaligned case: cur_q_len_sum % 4 != 0
            job._job(self.tiny_forward_unaligned(job, loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
        return job

    def forward(self, memory_info, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Generate prefill attention kernels.
        
        Args:
            memory_info: MemoryInfo instance
            cur_q_valid_len: Current batch's q_len
            cur_kv_valid_len: Current batch's kv_len (for prefix caching, may differ from q_len)
            cur_q_len_sum: Cumulative sum of q_lengths
            cur_kv_len_sum: Cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing the prefill kernels
        """
        job = SHJob()
   
        # Get memory location map from memory_info
        loc_map = memory_info.__dict__['l2_attr']['l2_alloc']
        
        # Generate TINY mode kernels
        cur_job = self.tiny_forward(loc_map, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job


