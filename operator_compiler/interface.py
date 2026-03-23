from AGOPS.operator_compiler.accl.d2d_op import *
from AGOPS.operator_compiler.accl.c2c_op import *
from AGOPS.utility.task.sh.sh_type import NodeType
from AGOPS.operator_compiler.task import *
from AGOPS.operator_compiler.accl import *

__map_of_op = {
    NodeType.RopeQ: RopeQTask,
    NodeType.RopeK: RopeKTask,
    NodeType.Embed: EmbedTask,
    NodeType.DyncEmbed: DyncEmbedTask,
    NodeType.Gather: GatherTask,
    NodeType.VROPE: VROPETask,
    NodeType.LlamaTrans: LlamaTransTask,
    NodeType.TransConcat: TransConcatTask,
    NodeType.Concat: ConcatTask,
    NodeType.BatchConcat: BatchConcatTask,
    NodeType.Slice: SliceTask,
    NodeType.BatchSlice: BatchSliceTask,
    NodeType.Transpose: TransposeTask,
    NodeType.FlipMatrix: TransposeTask,
    NodeType.DitTranspose: DitTransposeTask,
    NodeType.DitUnTranspose: DitUnTransposeTask,
    NodeType.Resize: ResizeTask,
    NodeType.Pad1TIle: Pad1TIleTask,
    NodeType.Depad1TIle: Depad1TIleTask,
    NodeType.OverWrite1Tile: OverWrite1TileTask,
    NodeType.Pad: PadTask,
    NodeType.Depad: DepadTask,
    NodeType.Gemm: GemmTask,
    NodeType.Attention: AttentionTask,
    NodeType.MLA: MLATask,
    NodeType.Add: AddTask,
    NodeType.Mul: MulTask,
    NodeType.Clip: ClipTask,
    NodeType.Adamw: AdamWTask,
    NodeType.DerivAdd: DerivAddTask,
    NodeType.SoftMax: SoftmaxTask,
    NodeType.TopK: TopKTask,
    NodeType.GlobalTopK: GlobalTopKTask,
    NodeType.TopKNew: TopKNewTask,
    NodeType.GlobalTopKM: GlobalTopKMTask,
    NodeType.GlobalOptimTop2048: GlobalOptimTop2048Task,
    NodeType.Top2048: Top2048Task,
    NodeType.OptimTop2048: OptimTop2048Task,
    NodeType.ArgMax: ArgMaxTask,
    NodeType.DitMod: DitModTask,
    NodeType.DitFusedGateAdd: DitFusedGateAdd,
    NodeType.DerivSoftmax: DerivSoftmaxTask,
    NodeType.DerivRMSNorm: DerivRMSNormTask,
    NodeType.DerivLayerNorm: DerivLayerNormTask,
    NodeType.RegInterrupt: RegInterruptTask,
    NodeType.dSwitch: dSwitchTask,
    NodeType.DerivMul: DerivMulTask,
    NodeType.DerivMulsadd: DerivMulsaddTask,
    NodeType.DerivSwish: DerivSwishTask,
    NodeType.Swish: SwishTask,
    NodeType.DerivGelu: DerivGeluTask,
    NodeType.RMSNorm: RMSNormTask,
    NodeType.L2Norm: L2NormTask,
    NodeType.RMSNormFusedAdd: RMSNormFusedAddTask,
    NodeType.RMSNormGated: RMSNormGatedTask,
    NodeType.RMSNormPowReduce: RMSNormPowReduceTask,
    NodeType.RMSMulsAddsRsqrt: RMSMulsAddsRsqrtTask,
    NodeType.MulsAdd: MulsAddTask,
    NodeType.Muls: MulsTask,
    NodeType.Subs: SubsTask,
    NodeType.Adds: AddsTask,
    NodeType.Cast: CastTask,
    NodeType.ReduceSum: ReduceSumTask,
    NodeType.ReduceMul: ReduceMulTask,
    NodeType.ReduceMax: ReduceMaxTask,
    NodeType.GroupNorm: GroupNormTask,
    NodeType.LayerNorm: LayerNormTask,
    NodeType.MLPFusedGemm: MLPFusedGemmTask,
    NodeType.Conv: ConvTask,
    NodeType.Conv3d: Conv3dTask,
    NodeType.CrossEntropy: CrossEntropyTask,
    NodeType.DerivCrossEntroLoss: DerivCrossEntropyTask,
    NodeType.BroadcastConv: BroadcastConvTask,
    NodeType.PerTileGemm: PerTileGemmTask,
    NodeType.DerivGemm: DGemmTask,
    NodeType.Mask: MaskTask,
    NodeType.AllToAllMerge: AllToAllMergeTask,
    NodeType.D2DAllReduce: D2DAllReduceTask,
    NodeType.D2DSendReceive: D2DSendReceiveTask,
    NodeType.D2DBase: D2DBaseTask,
    NodeType.C2CBase: C2CBaseTask,
    NodeType.C2CSendReceive: C2CSendReceiveTask,
    NodeType.C2CAllReduce: C2CAllReduceTask,
    NodeType.C2CAllGather: C2CAllGatherTask,
    NodeType.Lut: LutTask,
    NodeType.BroadcastGemm: BroadcastGemmTask,
    NodeType.MultiEngine: MultiEngineTask,
    NodeType.LoraFakeConcat: FakeTask,
    NodeType.Softmax: SoftmaxTask,
    NodeType.SoftMax3Pass: SoftmaxTask3Pass,
    NodeType.MulAdd: MulAddTask,
    NodeType.AddMul: AddMulTask,
    NodeType.SubExp: SubExpTask,
    NodeType.Exp: ExpTask,
    NodeType.UpdateGlobalMax: UpdateGlobalMaxTask,
    NodeType.Div: DivTask,
    NodeType.Divs: DivsTask,
    NodeType.Max: MaxTask,
    NodeType.Matmul: GemmTask,
    NodeType.BMM: PerTileGemmTask,
    NodeType.OnlineWeightGrad: PerTileGemmTask,
    NodeType.OnlineFeatureGrad: PerTileGemmTask,
    NodeType.D2DGemm: DieToDieGemmTask,
    NodeType.GradClipNorm: GradClipNormTask,
    NodeType.Dropout: DropoutTask,
    NodeType.Fill: FillTask,
    NodeType.EmbeddingMask: EmbeddingMaskTask,
    NodeType.BatchMatMul: BatchMatMulTask,
    NodeType.RdsDivMuls: ReduceDivMuls,
    NodeType.VVV: VVVTask,
    NodeType.VSV: VSVTask,
    NodeType.VarLenPageAttention: VarLenPageAttentionTask,
    NodeType.TransCache: TransCacheTask,
    NodeType.Rope: RopeTask,
    NodeType.RopeOnline: RopeOnlineTask,
    NodeType.RecurrentGateDeltaRule: RecurrentGateDeltaRuleTask,
    NodeType.TopKSampling: TopKSamplingTask,
    NodeType.TopPSampling: TopPSamplingTask,
    NodeType.TopKTopPSampling: TopKTopPSamplingTask,
    NodeType.MinPSampling: MinPSamplingTask,
    NodeType.LmSlice: LmSliceTask,
}


def get_operator(op_type: NodeType):
    op = None
    try:
        op = __map_of_op[op_type]
    except:
        raise AssertionError("[op lib] {} is unsupport op or unregistered in operator_compiler.".format(op_type))

    return op


__map_of_op_compute = {}


def get_operator_compute(op_type: NodeType):
    op = None
    try:
        op = __map_of_op_compute[op_type]
    except:
        op = get_operator(op_type)

    return op


def get_op_compute_list():
    return __map_of_op_compute.keys()
