from AGOPS.operator_compiler.task.dlt.schedule.tiler_manager import RopeTiler
from AGOPS.utility import L2


class RopeOptimizedTiler(RopeTiler):
    """
    优化的Tiler，支持K_=1/2场景的批量gather和更大的tile size。
    """
    
    def __init__(self, ctx):
        super().__init__(ctx)
        self.gather_batch_size = 256 # 每批gather的position数量
        
    def calculate_optimized_limit(self, K_):
        """
        K_=1/2场景：使用批量gather优化，允许更大的tile size
        - K_=1: limit=1024, gather_batches=4 (4批 x 256 = 1024)
        - K_=2: limit=512, gather_batches=2 (2批 x 256 = 512)
        """
        # 标准计算方式
        if K_ <= 64:
            limit = (64 * 16) // K_
            limit = limit // 16 * 16
        else:
            limit = 16
        
        # K_=1/2场景使用批量gather优化
        if K_ == 1:
            # K_=1: 最大1024 tokens，分4批gather
            limit = min(limit, self.gather_batch_size * 4)  # 1024
            limit = (limit // 16) * 16
            gather_batches = (limit + self.gather_batch_size - 1) // self.gather_batch_size
        elif K_ == 2:
            # K_=2: 最大512 tokens，分2批gather
            limit = min(limit, self.gather_batch_size * 2)  # 512
            limit = (limit // 16) * 16
            gather_batches = (limit + self.gather_batch_size - 1) // self.gather_batch_size
        else:
            # 其他场景：限制在param buffer大小以内
            limit = min(limit, self.gather_batch_size)
            gather_batches = 1

        return limit, gather_batches
    
    def make_tensors(self, limit=None):
        """生成优化的tensor配置。"""
        K_ = self.in_data_tnsr.shape[1]
        
        if limit is None:
            limit, gather_batches = self.calculate_optimized_limit(K_)
        else:
            gather_batches = (limit + self.gather_batch_size - 1) // self.gather_batch_size
        
        self.ctx.gather_batches = gather_batches
        self.ctx.core_num = L2.CORE_NUM
        
        ctx_loops, ctx_rest, addr_gens = super().make_tensors(limit)
        
        ctx_loops.gather_batches = gather_batches
        ctx_loops.core_num = L2.CORE_NUM
        
        ctx_rest.gather_batches = gather_batches
        ctx_rest.core_num = L2.CORE_NUM
        
        return ctx_loops, ctx_rest, addr_gens

