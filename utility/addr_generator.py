from typing import List, Union
from AGOPS.utility.task.expression import Expr
from AGOPS.utility.hardware_info import EngineName


class AddrGenerator(object):

    def __init__(self, engine_type: EngineName, id: int, base_add: Union[int, Expr], first_flag: int, length=None, stride=None):
        if stride is None:
            stride = []
        if length is None:
            length = []
        self.engine_type: EngineName = engine_type
        self.id = id  # dma engine range: 0 ~ 3, tensor engine range: 0 ~ 2(0 is weight, 1 is bias, 2 is cast param)
        self.base_addr: Union[int, Expr] = base_add
        self.length: List[Union[int, Expr]] = length
        self.stride: List[Union[int, Expr]] = stride
        self.is_first = first_flag

    def reset_first_flag(self, first_flag: int):
        self.is_first = first_flag

    def __str__(self):
        return 'Engine_type: ' + str(self.engine_type) + '; ' + 'ID: ' + str(self.id) + '; ' + 'Base_addr: ' + str(self.base_addr)

    def __repr__(self):
        return "{:} engine_type: {:}, id: {:}, base_addr: {:},\n length: {:}, stride: {:}, is_first: {:}".format(
            type(self).__name__, self.engine_type, self.id, self.base_addr, self.length, self.stride, self.is_first)


class TensorGenerator(object):

    def __init__(self, wt_stride=0, bias_stride=0, cast_stride=0):
        self.wt_stride: int = wt_stride
        self.bias_stride: int = bias_stride
        self.cast_stride: int = cast_stride
        self.gen_fist()

    def gen_fist(self):
        first_id = 0
        if self.cast_stride:
            first_id += (1 << 0)
        if self.bias_stride:
            first_id += (1 << 1)
        if self.wt_stride:
            first_id += (1 << 2)
        self.first_id = first_id

    def __str__(self):
        return 'wt_stride: ' + str(hex(self.wt_stride)) + '; first_id: ' + str(self.first_id)
