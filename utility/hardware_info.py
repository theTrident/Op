""" This decribe hardware fixed info."""


class L2(object):
    """The nameSpace of L2 buffer."""
    L2_ADDR = 0x0  # relative addr, using on cfg
    L2_ABS_ADDR = 0xf0400000  # absolute addr, using on dump
    L2_SIZE = 256 * 1024  # 256k
    L2_GROUP_SIZE = 32 * 1024  # 32KB
    L2_GROUP_NUM = 8  # the num of group
    DLT_UNITS = 16  # 16B
    DMA_UNITS = 128  # 128B
    TENSOR_UNITS = 32  # 32B
    VECTOR_UNITS = 32
    CORE_STRIDE = 256 * 1024  # 256k
    CORE_NUM = 4


class Weight(object):
    """ The nameSpace of Weight """
    WEI_BUF_ADDR = 0x0  # relative addr, using on cfg
    WEI_ABS_ADDR = 0xf0100000  # absolute addr, using on dump
    WEI_BUF_SIZE = 0x10000  # 64KB
    WEI_CLU_SIZE = 0x8000  # 32KB
    CLU_NUM = 4


class TPP(object):
    """ The nameSpace of TPP """
    TPP_BUF_ADDR = 0x4000  # relative addr, using on cfg
    TPP_ABS_ADDR = 0xf01e0000  # absolute addr, using on dump
    TPP_BUF_SIZE = 8192  # 8KB
    TPP_LUT0_ADDR = 0x4000
    TPP_LUT1_ADDR = 0x4040
    TPP_BIAS_ADDR = 0x4100
    TPP_SCALE_ADDR = 0x4200


class Vector_L1(object):
    """The nameSpace of vector L1 buffer."""
    L1_ADDR = 0x0  # relative addr, using on cfg
    L1_ABS_ADDR = 0xf0030000  # absolute addr, using on dump
    L1_UNITS = 64  # 16B
    L1_BANK_SZ = 64 * 2 * 8  # 1024 B of one bank.
    L1_BANK_NUM = 16  # the num of bank on l1.
    L1_SIZE = L1_BANK_SZ * L1_BANK_NUM  # 16KB
    L1_N_UNITS = 16  # mn mode: n must be the multiple of 16
    L1_BANK_OF_FP32 = L1_BANK_SZ // 4  #per L1 bank align as fp32
    # L1_SIZE_OF_FP32 = 64 * 1024 // 4     # l1 size align as fp32.


class Tensor_L1(object):
    """The nameSpace of tensor L1 buffer."""
    L1_SIZE = 0x4000  # 16KB
    L1_COUNT = 4


class Unit(object):
    """The core in the chip."""
    vector = 1
    tensor = 2
    dma = 3
    dlt = 4
    scalar = 5


class EngineName(object):
    """hw engine name according to custom_inst.h"""
    rdma = 'RDMA'
    wdma = 'WDMA'
    tdma = 'TDMA'
    vector = 'VECTOR'
    tensor = 'TENSOR'
    dlt = 'DLT'


class TCMId:
    Inst = 0
    Config = 1
    Offline = 2
    Online = 3
    KVcache = 4
    Custom = 5
    Evtlog = 6


class TCMRegion:
    Offline = 0
    Online = 1
    KVcache = 2
    Custom = 3


class TCMOffset:
    Inst = "offset_inst"
    Config = "offset_cfg"
    Offline = "offset_offline"
    Online = "offset_online"
    KVcache = "offset_kvcache"
    Custom = "offset_custom"
    Evtlog = "offset_evtlog"
    Scalar_RW_Offline_Offset = "Scalar_RW_Offline_Offset"
    Scalar_RW_Online_Offset = "Scalar_RW_Online_Offset"
    Scalar_RW_KVcache_Offset = "Scalar_RW_KVcache_Offset"
    Scalar_RW_Custom_Offset = "Scalar_RW_Custom_Offset"


TCMOffset_List = [TCMOffset.Inst, TCMOffset.Config, TCMOffset.Offline, TCMOffset.Online, TCMOffset.KVcache, TCMOffset.Custom, TCMOffset.Evtlog]


class TCMName:
    Inst = "inst"
    Config = "cfg"
    Offline = "offline"
    Online = "online"
    KVcache = "kvcache"
    Custom = "custom"
    Evtlog = "evtlog"


TCMName_List = [TCMName.Inst, TCMName.Config, TCMName.Offline, TCMName.Online, TCMName.KVcache, TCMName.Custom, TCMName.Evtlog]


class TCMSysAddr:
    Inst = 0x14
    Config = 0x18
    Offline = 0x1c
    Online = 0x20
    KVcache = 0x64
    Custom = 0x68
    Evtlog = 0x24


Region2Offset = {
    TCMRegion.Offline: TCMOffset.Offline,
    TCMRegion.Online: TCMOffset.Online,
    TCMRegion.KVcache: TCMOffset.KVcache,
    TCMRegion.Custom: TCMOffset.Custom,
}

Region2ScalarOffset = {
    TCMRegion.Offline: TCMOffset.Scalar_RW_Offline_Offset,
    TCMRegion.Online: TCMOffset.Scalar_RW_Online_Offset,
    TCMRegion.KVcache: TCMOffset.Scalar_RW_KVcache_Offset,
    TCMRegion.Custom: TCMOffset.Scalar_RW_Custom_Offset,
}

Region2Id = {
    TCMRegion.Offline: TCMId.Offline,
    TCMRegion.Online: TCMId.Online,
    TCMRegion.KVcache: TCMId.KVcache,
    TCMRegion.Custom: TCMId.Custom,
}

Region2Name = {
    TCMRegion.Offline: TCMName.Offline,
    TCMRegion.Online: TCMName.Online,
    TCMRegion.KVcache: TCMName.KVcache,
    TCMRegion.Custom: TCMName.Custom,
}
