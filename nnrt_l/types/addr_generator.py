"""Address Generator type for NNRT-L KL IR."""

from dataclasses import dataclass


@dataclass
class AddrGeneratorType:
    """地址生成器类型

    表示一个硬件地址生成器的句柄，用于动态地址计算。
    硬件自动管理内部状态，每次 DMA 调用自动递增地址。

    Attributes:
        dma_id: 唯一标识符，用于区分不同的地址生成器
        engine_type: 引擎类型，'rdma' 或 'wdma'
    """
    dma_id: int
    engine_type: str  # 'rdma' or 'wdma'

    def __repr__(self):
        return f"!addr_gen<{self.engine_type}, id={self.dma_id}>"

    def __str__(self):
        return self.__repr__()
