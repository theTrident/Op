# system module

# standard module
from typing import List, Dict, Union
from copy import deepcopy

# self-build module
from AGOPS.codegen.container import Container, CntrType, Tensor_Info
from AGOPS.codegen.container.param_container import ParamsCNTR
from AGOPS.codegen.base import GraphTensorType, GraphNodeCls, SHTensorType, KVcacheInfo, GraphTensorCls
from AGOPS.utility import SHJob, JobType, TCMRegion, Type2SHType, TCMOffset, TCMSysAddr, SHType2CType, \
    SHTensor, VarTensor, BufferType, ParallelDataMap, search_vars_list, NodeType, Expr


def gen_op_cntr(op_name, op_type, op_info, op_id=1):
    """
    receive common data and return op_container
    """
    # preprocessing
    input_tensors, output_tensors, attrs, vars_address = op_info
    input_tensors_copy = deepcopy(input_tensors)
    output_tensors_copy = deepcopy(output_tensors)
    attrs_copy = deepcopy(attrs)
    vars_address_copy = deepcopy(vars_address)

    def set_tcm_region(tensor):
        if hasattr(tensor, "_pointer") and tensor._pointer is not None:
            for ptr_tensor in tensor._pointer:
                set_tcm_region(ptr_tensor)
        if not hasattr(tensor, "tcm_region") or tensor.tcm_region == TCMRegion.Offline:
            tensor.tcm_region = TCMRegion.Online

    for tensor in input_tensors_copy + output_tensors_copy:
        set_tcm_region(tensor)
    vars_list = search_vars_list(op_info)
    for tensor in vars_list:
        set_tcm_region(tensor)
    # save data
    op_cntr = NormOpCNTR()
    op_cntr.op_id = op_id
    op_cntr.op_name = op_name
    op_cntr.op_type = op_type
    op_cntr.input_tensors = input_tensors_copy
    op_cntr.output_tensors = output_tensors_copy
    op_cntr.attrs = attrs_copy
    op_cntr.vars_address = vars_address_copy
    op_cntr.sbarrier = [15]
    op_cntr.wbarrier = []
    return op_cntr


class OpCNTR(Container):

    def __init__(self) -> None:
        super().__init__()
        # key info
        self.op_id: List[int] = None
        self.op_name: str = None
        self.op_type: NodeType = None
        self.input_tensors: List[SHTensor] = None
        self.output_tensors: List[SHTensor] = None
        self.attrs: Dict = None
        self.vars_address: List[int or Expr] = None
        self.sbarrier: List[int] = None
        self.wbarrier: List[int] = None
        # map_info
        self.op_map: Dict = {}
        self.tensor_map: Dict[str, SHTensorType] = {}
        self.static_map: Dict[int, OpCNTR] = {}

class NormOpCNTR(OpCNTR):

    def __init__(self) -> None:
        super().__init__()
        self.cntr_type = CntrType.NormOperator

