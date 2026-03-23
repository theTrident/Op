from AGOPS.config import DEBUG_MODE

from .shape_norm import gen_shape, is_dynamic_shape, broadcast_canonicalization, check_broadcast_state, is_broadcast, trans_merge_same_state

if not DEBUG_MODE:
    # layout 模块依赖 torch，在调试模式下跳过
    from .layout import npu_feature_to_torch, torch_feature_to_npu, npu_batch_weight_trans

from .common import create_random_masked_array, gen_round_times, find_largest_divisor, ceil, floor
from .common import BatchTransformer, fp32_to_fp8, fp8_to_fp32, partition_integer, create_padding_masked_array
from .common import is_in_same_group, prod
