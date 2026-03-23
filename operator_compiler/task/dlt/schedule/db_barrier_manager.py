from AGOPS.operator_compiler.task.dlt.schedule.barrier_manager import BarrierManager
from AGOPS.utility import KernelName as KN


class RopeOptimizedBarriers(BarrierManager):
    """
    优化的Barrier管理器。
    
    与原始RopeBarriers的区别：
    1. 处理K_=1/2场景的批量gather依赖
    2. 实现跨迭代双缓冲流水依赖
    """
    
    def __init__(self, kernel_block, rest_block=None):
        super().__init__(kernel_block, rest_block)
        # 配置loop的barrier ID
        self.b_rdma_x_to_dlt_x = 1
        self.b_rdma_cos_to_dlt_cos = 2
        self.b_rdma_sin_to_dlt_sin = 3
        self.b_dlt_x_to_rdma_x = 4
        self.b_compute_to_dlt_tran = 5
        self.b_dlt_tran_to_wdma = 6
        self.b_ids_to_rdma_cos = 7
        self.b_rdma_sin_to_ids = 8
        self.b_compute_to_dlt_x = 9
    
    def _detect_gather_batches(self):
        kblock = self.kernel_block
        batch_count = 0
        while f"{KN.Embed.rdma_ids}_{batch_count}" in kblock.kernels:
            batch_count += 1
        return max(batch_count, 1)  # 至少返回1
        
    
    def make_rest_batch_gather_barriers(self, sbarrier, wbarrier=None):
        """
        为尾块场景的gather循环配置barrier。
        循环同步模式：
        - 循环开始前：SCALAR_SET(0x8000) - 在rope_task.py中设置
        - 循环内第一个kernel (fill_param_0): wait_barrier = 0x8000
        - 循环内最后一个kernel (gather_sin_0): set_barrier = 0x8000
        - 循环结束后：DLT等待0x8000（最后一批gather完成）
        
        循环内依赖关系（每次迭代）：
        - barrier 1: fill_param_0 -> gather_cos_0
        - barrier 2: fill_param_0 -> gather_sin_0
        
        循环结束后依赖关系：
        - barrier 15 (0x8000): gather_sin -> dlt_cos
        - barrier 7: rdma_x -> dlt_x
        - barrier 8: dlt_x -> rope_compute
        - barrier 9: dlt_cos -> rope_compute
        - barrier 10: dlt_sin -> rope_compute
        - barrier 11: rope_compute -> dlt_trans
        - barrier 12: dlt_trans -> wdma
        """
        kblock = self.kernel_block
        
        # 固定的barrier编号
        B_IDS_TO_COS = 1
        B_IDS_TO_SIN = 2
        B_RDMA_X_TO_DLT = 7
        B_DLT_X_TO_COMPUTE = 8
        B_DLT_COS_TO_COMPUTE = 9
        B_DLT_SIN_TO_COMPUTE = 10
        B_COMPUTE_TO_TRANS = 11
        B_TRANS_TO_WDMA = 12
        
        # =============================================
        # _0后缀kernel的barrier配置（用于循环）
        # =============================================
        fill_param_key = f"{KN.Embed.rdma_ids}_0"
        gather_cos_key = f"{KN.Rope.rdma_cos}_0"
        gather_sin_key = f"{KN.Rope.rdma_sin}_0"
        
        if fill_param_key in kblock.kernels:
            # 循环内第一个kernel等待barrier 15 (0x8000)
            kblock.kernels[fill_param_key].wbarrier.extend(sbarrier)
            
            # 循环内依赖：fill_param -> gather_cos, gather_sin
            if gather_cos_key in kblock.kernels:
                kblock.set_barrier(fill_param_key, gather_cos_key, [B_IDS_TO_COS])
            if gather_sin_key in kblock.kernels:
                kblock.set_barrier(fill_param_key, gather_sin_key, [B_IDS_TO_SIN])
            
            # 循环内最后一个kernel设置barrier 15 (0x8000)
            if gather_sin_key in kblock.kernels:
                kblock.kernels[gather_sin_key].sbarrier.extend(sbarrier)
        
        # =============================================
        # 其他kernel的barrier配置
        # =============================================
        # rdma_x -> dlt_x
        if KN.Rope.rdma_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [B_RDMA_X_TO_DLT])
            kblock.kernels[KN.Rope.rdma_x].wbarrier.extend(sbarrier)
        
        # dlt_x -> rope_compute
        if KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [B_DLT_X_TO_COMPUTE])
        
        # dlt_cos, dlt_sin -> rope_compute
        if KN.Rope.dlt_cos in kblock.kernels:
            kblock.kernels[KN.Rope.dlt_cos].wbarrier.extend(sbarrier)
            kblock.set_barrier(KN.Rope.dlt_cos, KN.Rope.rope_compute, [B_DLT_COS_TO_COMPUTE])
        if KN.Rope.dlt_sin in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.rope_compute, [B_DLT_SIN_TO_COMPUTE])
        
        # rope_compute -> dlt_trans
        if KN.Rope.dlt_trans in kblock.kernels:
            kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [B_COMPUTE_TO_TRANS])
        
        # dlt_trans -> wdma
        if KN.Rope.wdma_x_pref in kblock.kernels and KN.Rope.dlt_trans in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [B_TRANS_TO_WDMA])
            kblock.kernels[KN.Rope.wdma_x_pref].sbarrier.extend(sbarrier)
        
        return kblock

    
    def make_prologue_barriers(self, sbarrier, wbarrier=None):
        """
        为Prologue阶段配置barrier。
        """
        kblock = self.kernel_block
        gather_batches = self._detect_gather_batches()
        
        # rdma_x -> dlt_x
        if KN.Rope.rdma_x in kblock.kernels and KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [self.b_rdma_x_to_dlt_x])
            kblock.kernels[KN.Rope.rdma_x].wbarrier.extend(sbarrier)
            kblock.kernels[KN.Rope.dlt_x].sbarrier.extend([self.b_dlt_x_to_rdma_x])

        for i in range(gather_batches):
            fill_param_key = f"{KN.Embed.rdma_ids}_{i}"
            gather_cos_key = f"{KN.Rope.rdma_cos}_{i}"
            gather_sin_key = f"{KN.Rope.rdma_sin}_{i}"
            
            # fill_param -> gather_cos, gather_sin
            if fill_param_key in kblock.kernels and gather_cos_key in kblock.kernels:
                kblock.set_barrier(fill_param_key, gather_cos_key, [self.b_ids_to_rdma_cos])
            
            # gather完成后 -> 下一批fill_param
            if i < gather_batches - 1:
                next_fill_param_key = f"{KN.Embed.rdma_ids}_{i+1}"
                if gather_sin_key in kblock.kernels and next_fill_param_key in kblock.kernels:
                    kblock.set_barrier(gather_sin_key, next_fill_param_key, [self.b_rdma_sin_to_ids])

        # 最后一批gather -> dlt_cos/sin
        last_gather_cos_key = f"{KN.Rope.rdma_cos}_{gather_batches-1}"
        last_gather_sin_key = f"{KN.Rope.rdma_sin}_{gather_batches-1}"
        
        if last_gather_cos_key in kblock.kernels and KN.Rope.dlt_cos in kblock.kernels:
            kblock.set_barrier(last_gather_cos_key, KN.Rope.dlt_cos, [self.b_rdma_cos_to_dlt_cos])
        
        if last_gather_sin_key in kblock.kernels and KN.Rope.dlt_sin in kblock.kernels:
            kblock.set_barrier(last_gather_sin_key, KN.Rope.dlt_sin, [self.b_rdma_sin_to_dlt_sin])
        
        # prologue last kernel
        if KN.Rope.dlt_sin in kblock.kernels:
            kblock.kernels[KN.Rope.dlt_sin].sbarrier.extend(sbarrier)
        
        return kblock
    
    def make_loop_body_barriers(self, sbarrier, wbarrier=None):
        """
        为Loop Body阶段配置barrier。
        """
        kblock = self.kernel_block
        gather_batches = self._detect_gather_batches()
        
        # =============================================
        # Compute vector的barrier
        # =============================================
        # dlt_x dlt_x_cos dlt_x_sin -> rope_compute
        if KN.Rope.rope_compute in kblock.kernels and KN.Rope.dlt_trans in kblock.kernels and KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [self.b_compute_to_dlt_tran])
            kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_x, [self.b_compute_to_dlt_x])
            kblock.kernels[KN.Rope.rope_compute].wbarrier.extend(sbarrier)
        
        # =============================================
        # 下次迭代Load rdma的barrier
        # =============================================
        # rdma_x -> dlt_x -> next rdma_x
        if KN.Rope.rdma_x in kblock.kernels and KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [self.b_rdma_x_to_dlt_x])
            kblock.kernels[KN.Rope.rdma_x].wbarrier.extend([self.b_dlt_x_to_rdma_x])

        for i in range(gather_batches):
            fill_param_key = f"{KN.Embed.rdma_ids}_{i}"
            gather_cos_key = f"{KN.Rope.rdma_cos}_{i}"
            gather_sin_key = f"{KN.Rope.rdma_sin}_{i}"
            
            # fill_param -> gather_cos, gather_sin
            if fill_param_key in kblock.kernels and gather_cos_key in kblock.kernels:
                kblock.set_barrier(fill_param_key, gather_cos_key, [self.b_ids_to_rdma_cos])
            
            # gather完成后 -> 下一批fill_param
            if i < gather_batches - 1:
                next_fill_param_key = f"{KN.Embed.rdma_ids}_{i+1}"
                if gather_sin_key in kblock.kernels and next_fill_param_key in kblock.kernels:
                    kblock.set_barrier(gather_sin_key, next_fill_param_key, [self.b_rdma_sin_to_ids])

        # 最后一批gather -> dlt_cos/dlt_sin
        last_gather_cos_key = f"{KN.Rope.rdma_cos}_{gather_batches-1}"
        last_gather_sin_key = f"{KN.Rope.rdma_sin}_{gather_batches-1}"
        
        if last_gather_cos_key in kblock.kernels and KN.Rope.dlt_cos in kblock.kernels:
            kblock.set_barrier(last_gather_cos_key, KN.Rope.dlt_cos, [self.b_rdma_cos_to_dlt_cos])

        if last_gather_sin_key in kblock.kernels and KN.Rope.dlt_sin in kblock.kernels:
            kblock.set_barrier(last_gather_sin_key, KN.Rope.dlt_sin, [self.b_rdma_sin_to_dlt_sin])
        
        # =============================================
        # 本次迭代 wdma的barrier
        # =============================================

        # dlt_trans -> wdma
        if KN.Rope.wdma_x_pref in kblock.kernels and KN.Rope.dlt_trans in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [self.b_dlt_tran_to_wdma])
            kblock.kernels[KN.Rope.wdma_x_pref].sbarrier.extend([self.b_dlt_x_to_rdma_x])
            kblock.kernels[KN.Rope.wdma_x_pref].sbarrier.extend(sbarrier)
        
        return kblock
    
    def make_epilogue_barriers(self, sbarrier, wbarrier=None):
        """
        为Epilogue阶段配置barrier。
        """
        kblock = self.kernel_block

        if KN.Rope.rope_compute in kblock.kernels:
            kblock.kernels[KN.Rope.rope_compute].wbarrier.extend([self.b_dlt_x_to_rdma_x])  # epilogue compute wait 消费掉barrier 4
            kblock.kernels[KN.Rope.rope_compute].wbarrier.extend(sbarrier)
        
        # rope_compute -> dlt_trans
        if KN.Rope.dlt_trans in kblock.kernels and KN.Rope.rope_compute in kblock.kernels:
            kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [self.b_compute_to_dlt_tran])
        
        # dlt_trans -> wdma
        if KN.Rope.wdma_x_pref in kblock.kernels and KN.Rope.dlt_trans in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [self.b_dlt_tran_to_wdma])
            kblock.kernels[KN.Rope.wdma_x_pref].sbarrier.extend(sbarrier)
        
        return kblock


class RopeAlignOptimizedBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None):
        super().__init__(kernel_block, rest_block)
        # 配置barrier ID
        self.b_rdma_x_to_dlt_x = 1
        self.b_dlt_x_to_compute = 2
        self.b_rdma_cs_to_compute = 3
        self.b_ids_to_rdma_cs = 4
        self.b_compute_to_dlt_tran = 5
        self.b_dlt_tran_to_wdma = 6
        self.b_wdma_to_next_load = 9  # wdma完成后允许下一次load
    
    def make_prologue_barriers(self, sbarrier, wbarrier=None):
        """
        Prologue: load_0 + compute_0(输出到buf0)
        
        依赖关系：
        - rdma_x -> dlt_x
        - rdma_ids -> rdma_cos_core
        - dlt_x -> rope_compute
        - rdma_sin_core -> rope_compute
        """
        kblock = self.kernel_block
        
        # rdma_ids -> rdma_cos_core
        if KN.Embed.rdma_ids in kblock.kernels and KN.Rope.rdma_cos_core in kblock.kernels:
            kblock.set_barrier(KN.Embed.rdma_ids, KN.Rope.rdma_cos_core, [self.b_ids_to_rdma_cs])
            kblock.kernels[KN.Embed.rdma_ids].wbarrier.extend(sbarrier)

        # rdma_x -> dlt_x
        if KN.Rope.rdma_x in kblock.kernels and KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [self.b_rdma_x_to_dlt_x])
        
        # dlt_x -> rope_compute
        if KN.Rope.dlt_x in kblock.kernels and KN.Rope.rope_compute in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [self.b_dlt_x_to_compute])
        
        # rdma_sin_core -> rope_compute
        if KN.Rope.rdma_sin_core in kblock.kernels and KN.Rope.rope_compute in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_sin_core, KN.Rope.rope_compute, [self.b_rdma_cs_to_compute])
        
        # prologue最后一个kernel设置sbarrier，使能loop body 并使能store流程
        if KN.Rope.rope_compute in kblock.kernels:
            kblock.kernels[KN.Rope.rope_compute].sbarrier.extend([self.b_compute_to_dlt_tran])
            kblock.kernels[KN.Rope.rope_compute].sbarrier.extend(sbarrier)
        
        return kblock
    
    def make_loop_body_barriers(self, sbarrier, wbarrier=None):
        """
        Loop Body: load_i + store_{i-1} + compute_i
        
        并行关系：
        - rope_compute_{i} 和 dlt_trans_{i-1}/wdma_x_{i-1} 并行执行
        
        依赖关系：
        - 等待上一迭代的compute完成（通过sbarrier）
        - rdma_x -> dlt_x
        - rdma_ids -> rdma_cos_core
        - dlt_x -> rope_compute
        - rdma_sin_core -> rope_compute
        - rope_compute -> dlt_trans (跨迭代)
        - dlt_trans -> wdma
        """
        kblock = self.kernel_block
        
        # rdma_ids -> rdma_cos_core
        if KN.Embed.rdma_ids in kblock.kernels and KN.Rope.rdma_cos_core in kblock.kernels:
            kblock.set_barrier(KN.Embed.rdma_ids, KN.Rope.rdma_cos_core, [self.b_ids_to_rdma_cs])
            kblock.kernels[KN.Embed.rdma_ids].wbarrier.extend(sbarrier)
        
        # rdma_x -> dlt_x
        if KN.Rope.rdma_x in kblock.kernels and KN.Rope.dlt_x in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [self.b_rdma_x_to_dlt_x])
        
        # store等待上一迭代的compute完成
        if KN.Rope.dlt_trans in kblock.kernels:
            kblock.kernels[KN.Rope.dlt_trans].wbarrier.extend([self.b_compute_to_dlt_tran])
        
        # dlt_trans -> wdma
        if KN.Rope.dlt_trans in kblock.kernels and KN.Rope.wdma_x_pref in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [self.b_dlt_tran_to_wdma])
        
        # dlt_x -> rope_compute
        if KN.Rope.dlt_x in kblock.kernels and KN.Rope.rope_compute in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [self.b_dlt_x_to_compute])
        
        # rdma_sin_core -> rope_compute
        if KN.Rope.rdma_sin_core in kblock.kernels and KN.Rope.rope_compute in kblock.kernels:
            kblock.set_barrier(KN.Rope.rdma_sin_core, KN.Rope.rope_compute, [self.b_rdma_cs_to_compute])
        
        # rope_compute完成后设置barrier，通知下一迭代的store可以开始
        if KN.Rope.rope_compute in kblock.kernels:
            kblock.kernels[KN.Rope.rope_compute].sbarrier.extend([self.b_compute_to_dlt_tran])
            kblock.kernels[KN.Rope.rope_compute].sbarrier.extend(sbarrier)
        
        return kblock
    
    def make_epilogue_barriers(self, sbarrier, wbarrier=None):
        """
        Epilogue: store_final(从buf[(Loop-1)%2]读取)
        
        依赖关系：
        - 等待最后一次compute完成
        - dlt_trans -> wdma
        """
        kblock = self.kernel_block
        
        # store等待最后一次compute完成
        if KN.Rope.dlt_trans in kblock.kernels:
            kblock.kernels[KN.Rope.dlt_trans].wbarrier.extend([self.b_compute_to_dlt_tran])
            kblock.kernels[KN.Rope.dlt_trans].wbarrier.extend(sbarrier)
        
        # dlt_trans -> wdma
        if KN.Rope.dlt_trans in kblock.kernels and KN.Rope.wdma_x_pref in kblock.kernels:
            kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [self.b_dlt_tran_to_wdma])
        
        # epilogue最后一个kernel设置sbarrier
        if KN.Rope.wdma_x_pref in kblock.kernels:
            kblock.kernels[KN.Rope.wdma_x_pref].sbarrier.extend(sbarrier)
        
        return kblock
