class GraphTensorCls:
    ScalarTensor = "ScalarTensor"
    DynaTensor = "DynamicTensor"
    StatTensor = "StaticTensor"
    ListTensor = "ListTensor"
    WSTensor = "WorkSpaceTensor"
    LListTensor = "ListListTensor"
    KVTensor = "KVCacheTensor"


class GraphTensorType:
    DynaTensor = "DynamicTensor"
    StatTensor = "StaticTensor"


class GraphNodeCls:
    NormNode = "Node"
    LoopNode = "LoopNode"
    SubgraphNode = "TransformerGraph"


class KVcacheInfo:

    class KVcacheName:
        key = "past_key"
        key_end = "past_key_end"
        val = "past_value"
        val_end = "past_value_end"

    class KVcacheVar:
        key = "kcache_addr"
        key_end = "kcache_end_addr"
        val = "vcache_addr"
        val_end = "vcache_end_addr"
