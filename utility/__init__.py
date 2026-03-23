from .data.common import fp8_to_fp32, gen_round_times, find_largest_divisor, ceil, floor, is_in_same_group
from .data.common import BatchTransformer, fp32_to_fp8, partition_integer, create_random_masked_array, create_padding_masked_array

from AGOPS.config import ENABLE_AGCONFIG

if ENABLE_AGCONFIG:
    from AGConfig_DB500 import ConfigRegister, ConfigRegs, DLTConfig, DMAConfig, RDMAConfig, WDMAConfig, TDMAConfig, CustomConfig, VectorConfig, TensorConfig
else:
    from AGOPS.utility._stubs import ConfigRegister, ConfigRegs, DLTConfig, DMAConfig, RDMAConfig, WDMAConfig, TDMAConfig, CustomConfig, VectorConfig, TensorConfig

from .helper import (
    RemapCell,
    ReshapeManager,
    ReshapeTools,
    Paser,
    KernelName,
    TensorName,
)

if ENABLE_AGCONFIG:
    # table 模块依赖 torch，在调试模式下跳过
    from .table import lut_compute, get_lut_table_info
else:
    # Stub for lut functions in debug mode
    def lut_compute(*args, **kwargs):
        import numpy as np
        return np.zeros(256, dtype=np.uint8), np.zeros(16, dtype=np.uint8)

    def get_lut_table_info(*args, **kwargs):
        import numpy as np
        return np.zeros(256, dtype=np.uint8), np.zeros(16, dtype=np.uint8)

from .task.sh.sh_type import (SHType, CType, NodeType, BufferType, NodeClassification, Str2SHType, SHType2Str, Type2SHType, SHType2Type, Type2Str,
                              Str2Type, Str2Bytes, map_of_bytes_width, map_of_hw_format, FIXED_TYPE, FLOAT_TYPE, VectorAttrs, SHType2CType,
                              CType2Regform, GraphMode)
from .task.sh.sh_array import SHArray, map_of_type
from .task.sh.sh_tensor import SHTensor, ParallelDataMap, VarTensor, ListTensor, SHTileTensor, SHBufferTensor
from .task.sh.shjob import (SHJob, JobType)
from .task import (Block, Var, Array, Expr, Stmt, InitStmt, BracketExpr, RegBracketExpr, TernaryOp, clear_op_vars, clear_shtensor_vars,
                   search_vars_list, search_ptr_list, match_vars_addr, bracket_expr, Condition, clear_tensor_addr_vars, clear_tensor_shape_vars,
                   replace_reg_from_expr, get_vars_info_base, Register_Inst_Info)

from .hardware_info import (L2, TPP, Weight, EngineName, Vector_L1, TCMRegion, TCMOffset, TCMName, TCMId, \
    TCMName_List, TCMOffset_List, TCMSysAddr, Region2Offset, Region2ScalarOffset, Region2Name, Region2Id)

from .log_sys import logger

from .addr_generator import AddrGenerator, TensorGenerator
