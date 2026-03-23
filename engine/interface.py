from AGOPS.operator_compiler.task.tensor.gemm.mlp_fused_gemm_op import MLPFusedGemmTask
from AGOPS.utility import NodeType
from AGOPS.engine.wrapper.tensor_wrapper import *
from AGOPS.engine.wrapper.vector_wrapper import *
from AGOPS.engine.wrapper.dlt_wrapper import *

__map_of_op = {
    NodeType.BatchMatMul: bmm,
    NodeType.EmbeddingMask: embbeding_mask,
    NodeType.RdsDivMuls: reducesum_div_muls,
    NodeType.RopeQ: rope_q,
    NodeType.RopeK: rope_k,
    NodeType.TransConcat: trans_concat,
    NodeType.Gather: gather,
    NodeType.Concat: concat,
    NodeType.VVV: vvv,
    NodeType.MLA: mla,
    NodeType.VarLenPageAttention: pd_fused_mha,
    NodeType.VSV: vsv,
    NodeType.Add: add,
    NodeType.Cast: cast,
    NodeType.Mul: mul,
    NodeType.Div: div,
    NodeType.Exp: exp,
    NodeType.Attention: attention,
    NodeType.Gemm: gemm,
    NodeType.Conv3d: conv_3d,
    NodeType.SoftMax: softmax,
    NodeType.MLPFusedGemm:mlp_fused_gemm,
    NodeType.RMSNorm: RMSNorm,
    NodeType.RMSNormFusedAdd: RMSNormFusedAdd,
    NodeType.RMSNormGated: RMSNormGated,
    NodeType.RMSNormPowReduce: rms_pow_reduce,
    NodeType.RMSMulsAddsRsqrt: rms_muls_adds_rsqrt,
    NodeType.L2Norm: L2Norm,
    NodeType.DitMod: dit_mod,
    NodeType.Embed: embedding,
    NodeType.Lut: lut,
    NodeType.ReduceSum: reducesum,
    NodeType.LayerNorm: layernorm,
    NodeType.Divs: divs,
    NodeType.GroupNorm: group_norm,
    NodeType.TransCache: trans_cache,
    NodeType.Rope: rope,
    NodeType.RopeOnline: rope_online,
    NodeType.TopK: top_k,
    NodeType.GlobalTopK: global_top_k,
    NodeType.TopKNew: topk_new,
    NodeType.GlobalTopKM: global_topk_m,
    NodeType.GlobalOptimTop2048: global_optim_top2048,
    NodeType.Top2048: top2048,
    NodeType.OptimTop2048: optim_top2048,
    NodeType.ArgMax: argmax,
    NodeType.TopKSampling: top_k_sampling,
    NodeType.RecurrentGateDeltaRule: recurrent_gated_delta_rule,
    NodeType.LmSlice: lm_slice,
}


def get_operator(op_type: NodeType):
    func = None
    try:
        func = __map_of_op[op_type]
        # func = __map_of_cops[op_type]
    except:
        raise AssertionError("[engine] {} not support engine func or unregistered in engine.".format(op_type))

    return func
