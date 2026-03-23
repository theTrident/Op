import enum
import copy


class SHType(object):
    """The nameSpace of data type."""
    int8 = 0
    uint8 = 1
    bf16 = 2
    int16 = 3
    uint16 = 4
    int32 = 5
    uint32 = 6
    fp32 = 7
    int64 = 8
    uint64 = 9
    fp64 = 10
    fp16 = 11
    int4 = 12
    fp8 = 13


class CType(object):
    int32 = 'int'
    int64 = 'long'
    uint32 = 'unsigned int'


CType2Regform = {
    CType.int32: 'reg32',
    CType.uint32: 'reg32',
    CType.int64: 'reg64',
}

SHType2CType = {
    SHType.int16: CType.int32,  #TODO
    SHType.uint16: CType.uint32,  #TODO
    SHType.int32: CType.int32,
    SHType.uint32: CType.uint32,
    SHType.int64: CType.int64
}

FLOAT_TYPE = [SHType.bf16, SHType.fp32, SHType.fp64]
FIXED_TYPE = [SHType.int8, SHType.uint8, SHType.int16, SHType.uint16, SHType.int32, SHType.uint32, SHType.uint64]


class NodeType(object):
    """The nameSpace of Node."""
    NoType = 'NoType'
    Add = 'Add'
    Mul = 'Mul'
    Adamw = 'Adamw'
    MulsAdd = 'MulsAdd'
    Muls = 'Muls'
    Adds = 'Adds'
    Cast = 'Cast'
    Subs = 'Subs'
    Divs = 'Divs'
    Clip = 'Clip'
    ReduceSum = 'ReduceSum'
    ReduceMul = 'ReduceMul'
    ReduceMax = 'ReduceMax'
    SoftMax = 'SoftMax'
    SoftMax3Pass = 'SoftMax3Pass'
    OnlineSoftmax = 'OnlineSoftmax'
    MulAdd = 'MulAdd'
    AddMul = 'AddMul'
    SubExp = 'SubExp'
    Exp = 'Exp'
    UpdateGlobalMax = 'UpdateGlobalMax'
    Div = 'Div'
    Max = 'Max'
    DitMod = 'DitMod'
    TopK = 'TopK'
    GlobalTopK = 'GlobalTopK'
    TopKNew = 'TopKNew'
    GlobalTopKM = 'GlobalTopKM'
    Top2048 = 'Top2048'
    OptimTop2048 = 'OptimTop2048'
    GlobalOptimTop2048 = 'GlobalOptimTop2048'
    TopKSampling = 'TopKSampling'
    TopPSampling = 'TopPSampling'
    TopKTopPSampling = 'TopKTopPSampling'
    MinPSampling = 'MinPSampling'
    ArgMax = 'ArgMax'
    DitFusedGateAdd = 'DitFusedGateAdd'
    DerivSoftmax = 'DerivSoftmax'
    DerivRMSNorm = 'DerivRMSNorm'
    VROPE = 'VRope'
    dSoftMax = 'dSoftMax'
    dRMSNorm = 'dRMSNorm'
    DerivMul = 'DerivMul'
    dSwitch = 'dSwitch'
    DerivGelu = 'DerivGelu'
    DerivSwish = 'DerivSwish'
    Swish = 'Swish'
    DerivAdd = 'DerivAdd'
    DerivMulsAdd = 'DerivMulsAdd'
    DerivMulsadd = 'DerivMulsadd'
    DerivLayerNorm = 'DerivLayerNorm'
    RMSNorm = 'RMSNorm'
    RMSNormFusedAdd = 'RMSNormFusedAdd'
    RMSNormGated = 'RMSNormGated'
    RMSNormPowReduce = 'RMSNormPowReduce'
    L2Norm = 'L2Norm'
    RMSMulsAddsRsqrt = 'RMSMulsAddsRsqrt'
    RegInterrupt = 'RegInterrupt'
    GroupNorm = 'GroupNorm'
    LayerNorm = 'LayerNormalization'
    ReduceMax = 'ReduceMax'
    Embed = 'Embedding'
    DyncEmbed = 'DynamicEmbedding'
    Gather = 'Gather'
    Move = 'Move'
    RopeQ = 'RoPE_Q'
    RopeK = 'RoPE_K'
    TransConcat = 'TransConcat_V'
    RopeQLora = 'RoPE_Q_LoRA'
    RopeKLora = 'RoPE_K_LoRA'
    TransConcatLora = 'TransConcat_V_LoRA'
    RopeQDeriv = 'Rope_Q_Deriv'
    RopeKDeriv = 'Rope_K_Deriv'
    TransConcatDeriv = 'TransConcat_V_Deriv'
    LlamaTrans = 'LlamaTrans'
    Transpose = 'Transpose'
    FlipMatrix = 'FlipMatrix'
    DitTranspose = 'DitTranspose'
    DitUnTranspose = 'DitUnTranspose'
    Concat = 'Concat'
    BatchConcat = 'BatchConcat'
    Slice = 'Slice'
    BatchSlice = 'BatchSlice'
    Resize = 'Resize'
    Pad = 'Pad'
    Depad = 'Depad'
    Pad1TIle = 'Pad1TIle'
    Depad1TIle = 'Depad1TIle'
    OverWrite1Tile = 'OverWrite1Tile'
    NocDemo = 'NocDemo'
    T2TTask = "T2TTask"
    Gemm = "Gemm"
    Matmul = 'MatMul'
    Attention = "LlamaMultiHeadAttention"
    MLA = 'MLA'
    Reshape = "Reshape"
    FakeSplit = "FakeSplit"
    FakeConcat = "FakeConcat"
    LoraFakeConcat = "LoraFakeConcat"
    MLPFusedGemm = "MlpFusedGemm"
    Mask = "Mask"
    Dropout = "Dropout"
    Conv = "Conv"
    Conv3d = "Conv3d"
    CrossEntropy = "CrossEntropy"
    DerivCrossEntroLoss = "DerivCrossEntroLoss"
    BroadcastConv = "BroadcastConv"
    PerTileGemm = "PerTileGemm"
    OnlineFeatureGrad = "OnlineFeatureGrad"
    OnlineWeightGrad = "OnlineWeightGrad"
    DerivGemm = "DerivGemm"
    AllToAllMerge = "AllToAllMerge"
    D2DAllReduce = "D2DAllReduce"
    D2DSendReceive = 'D2DSendReceive'
    D2DBase = "D2DBase"
    D2DGemm = "D2DGemm"
    C2CBase = "C2CBase"
    C2CSendReceive = "C2CSendReceive"
    C2CAllReduce = "C2CAllReduce"
    C2CAllGather = "C2CAllGather"
    Lut = "Lut"
    BroadcastGemm = "BroadcastGemm"
    MultiEngine = 'MultiEngine'
    Lora_ROPE_K = 'Lora_RoPE_K'
    Lora_ROPE_Q = 'Lora_RoPE_Q'
    Softmax = 'Softmax'
    Lora_TransConcat_V = 'Lora_TransConcat_V'
    BMM = 'BMM',
    BatchMatMul = 'BatchMatMul'
    AllGatherGemm = 'AllGatherGemm'
    CrossEntropy = 'CrossEntroLoss'
    GradClipNorm = 'GradClipNorm'
    Fill = 'Fill'
    EmbeddingMask = 'EmbeddingMask'
    RdsDivMuls = 'RdsDivMuls'
    VVV = 'VVV'
    VSV = 'VSV'
    Sub = 'Sub'
    PDFusedMHA = 'PDFusedMHA'
    TransCache = 'TransCache'
    VarLenPageAttention = 'VarLenPageAttention'
    Rope = 'RoPE'
    RopeOnline = 'RoPE_Online'
    RecurrentGateDeltaRule = 'RecurrentGateDeltaRule'
    LmSlice = 'LmSlice'


class VectorAttrs(object):
    eps = "eps"
    num_groups = 'num_groups'
    num_channels = 'num_channels'
    relu_type = 'relu_type'
    leaky_relu = 'leaky_relu'
    alpha = 'alpha'  # use for add_leaky_relu
    relu_lower_bound = 'relu_lower_bound'
    relu_upper_bound = 'relu_upper_bound'
    out_zero_point = 'out_bias'
    in_zero_point = 'in_bias'
    weight_zero_point = 'weight_bias'
    valid_len = 'valid_length'
    cfg_addr = 'cfg_addr'
    epsilon = 'epsilon'
    inst_op0 = 'OP0LEN'
    inst_param = 'PARAM'
    inst_op0_param = inst_op0 + inst_param
    max_value = 'max'
    min_value = 'min'
    pergroup_valid_len = 'pergroup_valid_len'
    K = 'K'  # used for top k
    with_batch = 'with_batch'
    split_axis = 'split_axis'
    split_stride = 'split_stride'
    axis = 'axis'


class NodeClassification(object):
    pass
    # """The nameSpace of node class."""
    # reduce = [NodeType.ReduceSum, NodeType.ReduceMin, NodeType.ReduceMean]
    # vs = [NodeType.Subs, NodeType.Muls, NodeType.Adds]
    # vvv = [NodeType.Add, NodeType.Sub, NodeType.Mul, NodeType.Div, NodeType.Less, NodeType.Equal, NodeType.And]


class BufferType(object):
    """The nameSpace of Buffer."""
    L2 = 'L2'
    L1 = 'L1'
    Weight = 'Weight'
    Bias = 'Bias'
    LUT = "LUT"
    TCM = 'TCM'
    NOC_TCM = 'NOC_TCM'
    NOC_L2 = 'NOC_L2'
    Param_Gather = 'Param_Gather'
    Param_Cast = 'Param_Cast'
    Param_WDMA_Cast = 'Param_WDMA_Cast'
    Param_WDMA_Scatter = 'Param_WDMA_Scatter'


map_of_bytes_width = {
    SHType.int8: 1,
    SHType.uint8: 1,
    SHType.int16: 2,
    SHType.uint16: 2,
    SHType.bf16: 2,
    SHType.fp16: 2,
    SHType.int32: 4,
    SHType.uint32: 4,
    SHType.fp32: 4,
    SHType.int64: 8,
    SHType.uint64: 8,
    SHType.fp64: 8,
    SHType.int4: 0.5,
    SHType.fp8: 1,
    SHType.fp16: 2,
}

map_of_hw_format = {SHType.int8: 0, SHType.bf16: 1}

Str2SHType = {
    'int4': SHType.int4,
    'int8': SHType.int8,
    'uint8': SHType.uint8,
    'float8': SHType.fp8,
    'bfloat16': SHType.bf16,
    'float16': SHType.fp16,
    'int16': SHType.int16,
    'uint16': SHType.uint16,
    'int32': SHType.int32,
    'uint32': SHType.uint32,
    'float32': SHType.fp32,
    'int64': SHType.int64,
    'uint64': SHType.uint64,
    'float64': SHType.fp64,
    'None': None
}
SHType2Str = {value: key for key, value in Str2SHType.items()}

Type2SHType = {
    'SHTensorType.INT4': SHType.int4,
    'SHTensorType.INT8': SHType.int8,
    'SHTensorType.UINT8': SHType.uint8,
    'SHTensorType.FLOAT8': SHType.fp8,
    'SHTensorType.BFLOAT16': SHType.bf16,
    'SHTensorType.FLOAT16': SHType.fp16,
    'SHTensorType.INT16': SHType.int16,
    'SHTensorType.UINT16': SHType.uint16,
    'SHTensorType.INT32': SHType.int32,
    'SHTensorType.UINT32': SHType.uint32,
    'SHTensorType.FLOAT': SHType.fp32,
    'SHTensorType.INT64': SHType.int64,
    'SHTensorType.UINT64': SHType.uint64,
    'SHTensorType.DOUBLE': SHType.fp64,
    'None': None
}
SHType2Type = {value: key for key, value in Type2SHType.items()}

Type2Str = {key: SHType2Str[value] for key, value in Type2SHType.items()}
Str2Type = {value: key for key, value in Type2Str.items()}

Str2Bytes = {
    'int4': 0.5,
    'int8': 1,
    'uint8': 1,
    'float8': 1,
    'bfloat16': 2,
    'float16': 2,
    'int16': 2,
    'uint16': 2,
    'int32': 4,
    'uint32': 4,
    'float32': 4,
    'int64': 8,
    'uint64': 8,
    'float64': 8,
    'int4': 8,
    'None': None
}


class GraphMode(enum.Enum):
    inference = enum.auto()
    forward = enum.auto()
    backward = enum.auto()


class OptimizerAttrs:

    def __init__(self, **kwargs):
        self.params = kwargs

    def __getattr__(self, item):
        return self.params.get(item, None)

    def __deepcopy__(self, memo):
        copied_params = {k: copy.deepcopy(v, memo) for k, v in self.params.items()}
        return type(self)(**copied_params)
