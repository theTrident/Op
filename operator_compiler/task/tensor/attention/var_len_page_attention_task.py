from typing import List
from AGOPS.operator_compiler.base import Context
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor, SHJob, SHType, Var, Condition
from AGOPS.operator_compiler.task.tensor.attention.schemes import Scheme
from AGOPS.operator_compiler.task.tensor.attention.schedule import (
    DMAParameterConfig, GQARoundGenerator, GQARoundCells, GQAAllRoundCells,
    GQARoundKnGenerator, GQARoundPrefillMemoryInfo, GQAPrefillMemoryInfo,
    GQAAllRoundPrefillMemoryInfo, MHAMemoryInfo, StandRoundMemoryInfo,
    MHARemapCells, RoundRemapCells, VarLenPrefillScheduler, VarLenDecodeScheduler,
    GQARemapCells, VarLenPrefillGQAAllRoundScheduler, VarLenGQAAllRoundPrefillMemoryInfo, VarLenDecodeGQAAllRoundScheduler,
    VarLenPrefillGQARoundScheduler, VarLenDecodeGQARoundScheduler, VarLenGQARoundPrefillMemoryInfo,
    VarLenMoveScheduler
)
from AGOPS.operator_compiler.task.tensor.attention.schedule.memory import Tiling


class VarLenPageAttentionTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def pre_process(self):
        self.i_size = []
        self.o_size = []
        for in_ten in self.tensor_in_list:
            self.i_size.append(in_ten.ele_bytes)

        for out_ten in self.tensor_out_list:
            self.o_size.append(out_ten.ele_bytes)

    def tile_split(self):
        """Split specified axis according to the tile_map."""
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def analyze_noc_round(self):
        """
        Analyze QKV NOC round (polling) situation.
        
        When per_tile_heads < 1, multiple tiles need to be combined via NOC 
        to form a complete head. This is called "round" or "polling".
        
        Returns:
            qkv_pertile_heads: [q_heads_per_tile, k_heads_per_tile, v_heads_per_tile]
                - int >= 1: each tile has complete heads, no NOC needed
                - float < 1: multiple tiles share one head, NOC needed
            qkv_round: [q_need_round, k_need_round, v_need_round]
                - True: this tensor needs NOC round
                - False: no NOC round needed
            qkv_round_times: [q_round_times, k_round_times, v_round_times]
                - Number of tiles to combine for one complete head
                - 0: no round needed (heads >= 1)
                - N > 0: need N tiles to form a complete head
        """
        # If heads is already specified in attrs, use it directly
     
        # Use Scheme to calculate per-tile heads
        tile_num = self.attrs.get('tile_num', 64)
        head_dim = self.attrs['head_dim']
        num_heads = self.attrs['num_heads']
        num_key_value_heads = self.attrs.get('num_key_value_heads', num_heads)
        
        scheme = Scheme(tile_num, head_dim, num_heads, num_key_value_heads)
        qkv_pertile_heads = scheme.get_per_tile_heads()
        
        # Determine if NOC round is needed for each of Q, K, V
        # When per_tile_head is a float < 1, NOC round is needed
        qkv_round = [isinstance(head, float) and head < 1 for head in qkv_pertile_heads]
        
        # Calculate round times (how many tiles to combine)
        # Must match calculate_round_times in memory.py: int(ceil(1/head)) - 1
        # 0 means no round needed, N > 0 means need N tiles to form a complete head
        qkv_round_times = []
        for head in qkv_pertile_heads:
            if isinstance(head, float) and head < 1:
                # Use ceil(1/head) - 1 to match memory allocator's calculation
                import numpy as np
                qkv_round_times.append(int(np.ceil(1 / head)) - 1)
            else:
                qkv_round_times.append(0)  # No round needed
        
        return qkv_pertile_heads, qkv_round, qkv_round_times

    def select_prefill_memory_info(self, var_list, head_dim):
        """
        Select the appropriate MemoryInfo class based on num_heads and num_key_value_heads.
        
        Selection logic:
        - MHA (num_heads == num_key_value_heads):
          - No round needed: MHAMemoryInfo
          - Round needed: StandRoundMemoryInfo
        - GQA (num_heads != num_key_value_heads):
          - KV needs round only: GQARoundPrefillMemoryInfo
          - All need round: GQAAllRoundPrefillMemoryInfo
        
        Args:
            var_list: [q_var, kv_var, mask_var]
            head_dim: head dimension
        
        Returns:
            (sch_type, MemoryInfo instance)
        """
        num_heads = self.attrs['num_heads']
        num_key_value_heads = self.attrs.get('num_key_value_heads', num_heads)
        
        q_head = self.qkv_pertile_heads[0]
        k_head = self.qkv_pertile_heads[1]
        v_head = self.qkv_pertile_heads[2]
        
        q_need_round = isinstance(q_head, float) and q_head < 1
        k_need_round = isinstance(k_head, float) and k_head < 1
        v_need_round = isinstance(v_head, float) and v_head < 1
        kv_need_round = k_need_round or v_need_round
        
        is_mha = (num_heads == num_key_value_heads)
        
        if is_mha:
            # MHA: num_heads == num_key_value_heads
            if not q_need_round and not kv_need_round:
                # No NOC round needed
                # MHAMemoryInfo.run(mode, need_mask)
                return ('MHA', MHAMemoryInfo(
                    1, var_list, self.qkv_pertile_heads, head_dim, max(self.i_size)
                ))
            else:
                # Q and KV both need round
                # StandRoundMemoryInfo.run(mode, need_mask)
                return ('StandRound', StandRoundMemoryInfo(
                    1, var_list, self.qkv_pertile_heads, head_dim, max(self.i_size)
                ))
        else:
            # GQA: num_heads != num_key_value_heads
            if not q_need_round and not kv_need_round:
                # No NOC round needed for GQA
                # GQAPrefillMemoryInfo.run(mode, use_all_collect)
                return ('GQA', GQAPrefillMemoryInfo(
                    1, var_list, self.qkv_pertile_heads, head_dim, max(self.i_size)
                ))
            elif not q_need_round and kv_need_round:
                # Only KV needs NOC round
                # Use PD-specific memory info for GQARound
                return ('GQARound', VarLenGQARoundPrefillMemoryInfo(
                    1, var_list, self.qkv_pertile_heads, head_dim, max(self.i_size)
                ))
            else:
                # All need NOC round (Q and KV both need round)
                # Use PD-specific memory info for AllRound
                return ('GQAAllRound', VarLenGQAAllRoundPrefillMemoryInfo(
                    1, var_list, self.qkv_pertile_heads, head_dim, max(self.i_size)
                ))

    def select_remap_cells(self, sch_type, var_list, head_dim, norm_m_list):
        """
        Select the appropriate RemapCells class based on sch_type.
        
        Selection logic matches MemoryInfo selection:
        - MHA (num_heads == num_kv_heads, no round): MHARemapCells
        - StandRound (num_heads == num_kv_heads, need round): RoundRemapCells
        - GQA (num_heads != num_kv_heads, no round): GQARemapCells
        - GQARound (num_heads != num_kv_heads, KV needs round): GQARoundCells
        - GQAAllRound (num_heads != num_kv_heads, all need round): GQAAllRoundCells
        
        Args:
            sch_type: Type string from select_prefill_memory_info
            var_list: [q_var, kv_var, mask_var]
            head_dim: head dimension
            norm_m_list: normalized M list from MemoryInfo.run()
        
        Returns:
            Appropriate RemapCells instance
        """
        if sch_type == 'MHA':
            return MHARemapCells(
                var_list, head_dim, norm_m_list,
                self.i_size, self.o_size, self.qkv_pertile_heads
            )
        elif sch_type == 'StandRound':
            return RoundRemapCells(
                var_list, head_dim, norm_m_list,
                self.i_size, self.o_size, self.qkv_pertile_heads
            )
        elif sch_type == 'GQA':
            return GQARemapCells(
                var_list, head_dim, norm_m_list,
                self.i_size, self.o_size, self.qkv_pertile_heads
            )
        elif sch_type == 'GQARound':
            return GQARoundCells(
                var_list, head_dim, norm_m_list,
                self.i_size, self.o_size, self.qkv_pertile_heads
            )
        else:  # GQAAllRound
            return GQAAllRoundCells(
                var_list, head_dim, norm_m_list,
                self.i_size, self.o_size, self.qkv_pertile_heads
            )

    def move_lower(self, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Lower move operation for a single batch when stage_flag = -1.
        
        Similar to decode stage (q_len = 1), performs simple RDMA read from Q
        and WDMA write to Output, without any attention computation.
        
        Args:
            cur_kv_valid_len: Var representing the current batch's kv_len (unused for move)
            cur_q_len_sum: Var representing the cumulative sum of q_lengths
            cur_kv_len_sum: Var representing the cumulative sum of kv_length blocks (unused for move)
        
        Returns:
            SHJob containing the move (RDMA read + WDMA write) operations
        """
        job = SHJob()
        
        # Get necessary attributes
        head_dim = self.attrs['head_dim']
        
        # For move (like decode): q_len = 1, kv_len = cur_kv_valid_len
        q_var = 1  # Move always has q_len = 1 (like decode)
        kv_var = cur_kv_valid_len
        mask_var = (cur_kv_valid_len + 15) // 16 * 16
        
        var_list = [q_var, kv_var, mask_var]
        
        # Select appropriate MemoryInfo (reuse prefill's for buffer allocation)
        sch_type, sch_info = self.select_prefill_memory_info(var_list, head_dim)
        
        # Initialize memory (we only need Q and Output buffers for move)
        if sch_type in ('MHA', 'StandRound'):
            norm_m_list = sch_info.run(mode=Tiling.TINY, need_mask=False)
        else:
            norm_m_list = sch_info.run(mode=False, use_all_collect=False)
        
        # Calculate round_times (for scheduler compatibility)
        if sch_type == 'GQAAllRound':
            round_times = self.qkv_round_times
        else:
            round_times = max(self.qkv_round_times)
        
        # Create VarLenMoveScheduler for data movement
        scheduler = VarLenMoveScheduler(
            self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
            self.attrs, self.qkv_pertile_heads, round_times,
        )
        
        # Generate move kernels using scheduler (like decode: q_len = 1)
        cur_job = scheduler.forward(sch_info, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job

    def prefill_lower(self, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Lower prefill attention for a single batch.
        Only supports kv_len <= 256 scenario (TINY tiling mode).
        
        Args:
            cur_q_valid_len: Var representing the current batch's q_len
            cur_kv_valid_len: Var representing the current batch's kv_len
            cur_q_len_sum: Var representing the cumulative sum of q_lengths
            cur_kv_len_sum: Var representing the cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing the prefill computation
        """
        job = SHJob()
        
        # Get necessary attributes
        head_dim = self.attrs['head_dim']
        q_var = cur_q_valid_len   # q_len from q_valid_lens
        kv_var = cur_kv_valid_len  # kv_len from kv_valid_lens (may differ due to prefix caching)
        mask_var = (cur_kv_valid_len + 15) // 16 * 16  # Aligned mask length based on kv_len
        
        # in_list = [Q, K, V, KIdx, VIdx, q_valid_lens, kv_valid_lens, LUT, stage_flag_tensor]
        
        # Only support kv_len <= 256 (TINY mode)
        var_list = [q_var, kv_var, mask_var]
        
        # Select appropriate MemoryInfo based on qkv heads
        sch_type, sch_info = self.select_prefill_memory_info(var_list, head_dim)
        
        # Call run() with TINY mode and appropriate parameters based on MemoryInfo type
        # MHA and StandRound use (mode, need_mask), GQA variants use (mode, use_all_collect)
        if sch_type in ('MHA', 'StandRound'):
            norm_m_list = sch_info.run(mode=Tiling.TINY, need_mask=True)
        else:  # GQA, GQARound, GQAAllRound
            norm_m_list = sch_info.run(mode=False, use_all_collect=False)  # mode=False means TINY for GQA
        
        # Select appropriate RemapCells based on qkv heads
        rc = self.select_remap_cells(sch_type, var_list, head_dim, norm_m_list)
        
        # Calculate round_times
        # For AllRound, use full list [q_round, k_round, v_round]
        # For others, use max of qkv_round_times
        if sch_type == 'GQAAllRound':
            round_times = self.qkv_round_times  # List: [q_round, k_round, v_round]
        else:
            round_times = max(self.qkv_round_times)

        # Create appropriate scheduler based on sch_type
        if sch_type == 'GQAAllRound':
            # Use GQA AllRound Scheduler with full round_times list
            scheduler = VarLenPrefillGQAAllRoundScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times,
            )
        elif sch_type == 'GQARound':
            # Use GQA Round Scheduler (only K/V NOC polling)
            scheduler = VarLenPrefillGQARoundScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times,
            )
        else:
            # Use standard PD Prefill Scheduler
            scheduler = VarLenPrefillScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times, 
            )
    
        # Generate kernels using scheduler
        cur_job = scheduler.forward(sch_info, cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job

    def decode_lower(self, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum):
        """
        Lower decode attention for a single batch.
        
        Decode stage has q_len = 1, and kv_len is the accumulated sequence length.
        No causal mask is needed since q_len = 1.
        
        Args:
            cur_kv_valid_len: Var representing the current batch's kv_len
            cur_q_len_sum: Var representing the cumulative sum of q_lengths
            cur_kv_len_sum: Var representing the cumulative sum of kv_length blocks
        
        Returns:
            SHJob containing the decode computation
        """
        job = SHJob()
        
        # Get necessary attributes
        head_dim = self.attrs['head_dim']
        
        # For decode: q_len = 1, kv_len = cur_kv_valid_len
        q_var = 1  # Decode always has q_len = 1
        kv_var = cur_kv_valid_len
        mask_var = (cur_kv_valid_len + 15) // 16 * 16  # Aligned mask length
        
        var_list = [q_var, kv_var, mask_var]
        
        # Select appropriate MemoryInfo based on qkv heads
        sch_type, sch_info = self.select_prefill_memory_info(var_list, head_dim)
        
        # Call run() with TINY mode
        if sch_type in ('MHA', 'StandRound'):
            norm_m_list = sch_info.run(mode=Tiling.TINY, need_mask=False)  # No mask for decode
        else:
            norm_m_list = sch_info.run(mode=False, use_all_collect=False)
        
        # Calculate round_times based on sch_type
        # For AllRound, use full list [q_round, k_round, v_round]
        # For others, use max of qkv_round_times
        if sch_type == 'GQAAllRound':
            round_times = self.qkv_round_times  # List: [q_round, k_round, v_round]
        else:
            round_times = max(self.qkv_round_times)
        
        # Create appropriate scheduler based on sch_type
        if sch_type == 'GQAAllRound':
            # Use GQA AllRound Decode Scheduler with full round_times list
            scheduler = VarLenDecodeGQAAllRoundScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times,
            )
        elif sch_type == 'GQARound':
            # Use GQA Round Decode Scheduler (only K/V NOC polling)
            scheduler = VarLenDecodeGQARoundScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times,
            )
        else:
            # Use standard PD Decode Scheduler
            scheduler = VarLenDecodeScheduler(
                self.tensor_in_list, self.tensor_out_list, self.sbarrier, self.wbarrier,
                self.attrs, self.qkv_pertile_heads, round_times,
            )
    
        # Generate kernels using scheduler
        cur_job = scheduler.forward(sch_info, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum)
        job._job(cur_job)
        
        return job

    def lower(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        self.pre_process()
        job = SHJob()
        if 'tile_num' not in self.attrs:
            self.attrs['tile_num'] = self.tensor_in_list[0].shape[0]
        self.tile_split()
        
        # Analyze QKV NOC round situation
        qkv_pertile_heads, qkv_round, qkv_round_times = self.analyze_noc_round()
        self.qkv_pertile_heads = qkv_pertile_heads
        self.qkv_round = qkv_round
        self.qkv_round_times = qkv_round_times
    
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            job.loading_variable(original_vars_list, self.vars_address)
        
        # Get stage_flag and valid_lens from input tensor list
        # in_list = [Q, K, V, KIdx, VIdx, q_valid_lens, kv_valid_lens, LUT, stage_flag_tensor]
        batch = self.tensor_in_list[-1].shape[-1]
        q_valid_lens_tensor = self.tensor_in_list[5]   # q_valid_lens is at index 5
        kv_valid_lens_tensor = self.tensor_in_list[6]  # kv_valid_lens is at index 6
        
        job.scalar_wait(False, self.wbarrier)
        
        # Initialize cumulative sum variables
        # cur_q_len_sum: cumulative sum of q_lengths (for Q/Output offset)
        # cur_kv_len_sum: cumulative sum of kv_length blocks (for KV cache offset)
        cur_q_len_sum = job._var_init('cur_q_len_sum', SHType.int32, 0)
        cur_kv_len_sum = job._var_init('cur_kv_len_sum', SHType.int32, 0)
        
        # Get number of heads per tile for head_no loop
        num_heads_per_tile = self.qkv_pertile_heads[0]
        if isinstance(num_heads_per_tile, float) and num_heads_per_tile < 1:
            num_heads_per_tile = 1  # For fractional heads, treat as 1 head per iteration
        else:
            num_heads_per_tile = int(num_heads_per_tile)
        
        b = Var("b", dtype=SHType.uint32)
        head_no = Var("head_no", dtype=SHType.int32)
        lid = Var("lid", dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            with job._for(b, 0, b < batch, 1):
                # Read current batch's q_valid_len and kv_valid_len
                cur_q_valid_len = Var('cur_q_valid_len', dtype=SHType.int32)
                job._gen_ptr_assign(cur_q_valid_len, q_valid_lens_tensor.var, b)
                
                cur_kv_valid_len = Var('cur_kv_valid_len', dtype=SHType.int32)
                job._gen_ptr_assign(cur_kv_valid_len, kv_valid_lens_tensor.var, b)

                # Read current batch's stage_flag
                cur_stage_flag = Var("cur_stage_flag", dtype=SHType.uint32)
                job._load_from_tensor(cur_stage_flag, self.tensor_in_list[-1], b, reg_region = self.tensor_in_list[-1].tcm_region)
                
                # Loop over heads - cur_q_len_sum stays constant within this loop
                with job._for(head_no, 0, head_no < num_heads_per_tile, 1):
                    with job._if(Condition(cur_stage_flag == 0) | Condition(cur_stage_flag == 2)):
                        # Prefill: use cur_q_valid_len for Q, cur_kv_valid_len for KV
                        # cur_q_len_sum is not updated here, stays constant for all heads
                        job._job(self.prefill_lower(cur_q_valid_len, cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
                    with job._elif(cur_stage_flag == 1):
                        # Decode: q_len = 1, kv_len = cur_kv_valid_len
                        job._job(self.decode_lower(cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
                    with job._elif(cur_stage_flag == -1):
                        # Move: simple RDMA read from Q and WDMA write to Output (q_len = 1, like decode)
                        job._job(self.move_lower(cur_kv_valid_len, cur_q_len_sum, cur_kv_len_sum))
                # Update cumulative sums AFTER processing all heads for caaent batch
                # cur_q_len_sum += cur_q_valid_len
                job._var_assgin(cur_q_len_sum.label, cur_q_valid_len.label)
                # cur_kv_len_sum += (cur_kv_valid_len + 15) / 16
                job._var_assgin(cur_kv_len_sum.label, f'({cur_kv_valid_len.label} + 15) / 16')

        job.scalar_set(self.sbarrier)
        return job

    def schedule(self, M_list) -> Context:
        ...
