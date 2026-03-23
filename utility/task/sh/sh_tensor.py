import copy
import math
import numpy as np
from copy import deepcopy
from typing import Union, Tuple, Dict
from AGOPS.utility.hardware_info import L2
from AGOPS.utility.task.sh.sh_type import SHType, BufferType, map_of_bytes_width, SHType2Str
from AGOPS.utility.hardware_info import TCMRegion
from AGOPS.utility.task.sh.sh_array import SHArray
from AGOPS.utility.task.sh.sh_array import map_of_type
from AGOPS.utility.task.expression import Var, Expr
from AGOPS.utility.task.sh.layout import RemapPattern, RemapAnalysis, RemapPatternAnalyzer

class HintParser:
    """Parse tensor dimension hints from string format"""

    @staticmethod
    def parse_hints(hint_str: str) -> Dict[int, int]:
        """
        Parse hints from string format like "0->64,2->32"
        
        Args:
            hint_str: String in format "axis->hint_value,axis->hint_value"
            
        Returns:
            Dict mapping axis index to hint value
        """
        hints = {}
        if not hint_str:
            return hints

        try:
            # Split by comma for multiple hints
            parts = hint_str.split(',')
            for part in parts:
                part = part.strip()
                if '->' in part:
                    axis_str, hint_str = part.split('->', 1)
                    axis = int(axis_str.strip())
                    hint_value = int(hint_str.strip())
                    hints[axis] = hint_value
        except (ValueError, AttributeError):
            # Invalid format, return empty dict
            pass

        return hints

    @staticmethod
    def parse_l2_hints(hint_str: str) -> Dict[int, int]:
        """
        Legacy alias for parse_hints() to maintain backward compatibility
        
        Args:
            hint_str: String in format "axis->hint_value,axis->hint_value"
            
        Returns:
            Dict mapping axis index to hint value
        """
        return HintParser.parse_hints(hint_str)


class ParallelDataMap(object):

    def __init__(self, axis: int, tile_num: int, tile_id_list: list, die_id_list: list = []):
        self.axis: int = axis
        self.tile_num: int = tile_num
        self.tile_id_list: list = tile_id_list
        self.die_id_list: list = die_id_list

    @property
    def core_ids(self):
        """Alias for tile_id_list when used for core-level parallelism."""
        return self.tile_id_list

    def __eq__(self, other) -> bool:
        if isinstance(other, ParallelDataMap):
            return self.axis == other.axis and \
                   self.tile_num == other.tile_num and \
                   self.tile_id_list == other.tile_id_list
        return False

    def __str__(self) -> str:
        return f'axis: {self.axis} tile num: {self.tile_num} tile id: {self.tile_id_list} \n'

    def __deepcopy__(self, memo):
        """Custom deepcopy to avoid recursion issues.

        ParallelDataMap only contains simple types (ints and lists of ints),
        so we can safely create a shallow copy with copied lists.
        """
        return ParallelDataMap(
            axis=self.axis,
            tile_num=self.tile_num,
            tile_id_list=list(self.tile_id_list),
            die_id_list=list(self.die_id_list)
        )


class LocalInfo(object):

    def __init__(self) -> None:
        self.is_local = None
        self.global_name = None
        self.local_addr = None
        self.local_shape = None
        self.global_addr = None
        self.global_shape = None


class SHTensor(object):
    """Default is linner layerout."""

    def __init__(
            self,
            dtype,  # SHType,
            addr,
            location,  #: BufferType,
            shape,  #: tuple,
            strides,  #: Union[tuple, None],
            name='unname',
            scalar=None,
            tcm_region=TCMRegion.Offline,
            tile_map=None,  #: ParallelDataMap = None,
            core_map=None,  #: ParallelDataMap = None,
            addr_generator=None,  #: AddrGenerator = None,
            inter_addr_id=0,  #: int = 0
    ) -> None:
        self.name = name  #: str = name
        self.dtype = dtype  #: SHType = dtype
        # The addr which depend thensor's location.
        self.addr = addr
        # The location of tensor what on l1 buffer l2 buffer or ddr.
        self.loc = location  #: BufferType = location
        self.shape = shape  #: tuple = shape
        # The stride of this tensor, this value default is None, need set by user.
        # describe the data layout of remap func.
        # value : [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        self.strides = strides  #: Union[tuple, None] = strides
        self.addr_generator = addr_generator  #: AddrGenerator = addr_generator
        # The byte width of each element.
        self.ele_bytes = map_of_bytes_width[self.dtype]  #: int = map_of_bytes_width[self.dtype]
        # The actual data represented of tensor. save in SHArray.
        # The tensor is a scalar value when the tensor's shape is 1.
        self.value = None  #: SHArray = None
        self.scalar = scalar  #: int = scalar
        self.tcm_region = tcm_region
        # The size of type.
        self.num = self.get_tensor_num()  #: int = self.get_tensor_num()
        # The bit size of this tensor.
        self.size = self.get_tensor_size()  #: int = self.get_tensor_size()
        # Whether is a const value.
        self.is_const = None  #: bool = None
        # Whether is a scalar value.
        self.is_scalar = None  #: bool = None
        self.tile_map = copy.deepcopy(tile_map)  #: ParallelDataMap = copy.deepcopy(tile_map)
        self.core_map = copy.deepcopy(core_map)  #: ParallelDataMap = copy.deepcopy(core_map)
        # specify an relative tile id, 0 is current tile, -1 is pre-one tile, 1 is next one tile
        self.inter_addr_id = inter_addr_id  #: int = inter_addr_id
        self.local_info = None
        # The operator that created this SHTensor, if const or first tensor, the value will be None
        self.op_info = None
        self.is_placeholder = False
        # the auto gradient information
        self._pointer = None

        # parallel settings
        self.die_list = [0]

    def is_dynamic_shape(self):
        for i in self.shape:
            if isinstance(i, Var) or isinstance(i, Expr):
                return True

        return False

    def set_local_info(self, addr, shape):
        self.local_info = LocalInfo()
        self.local_info.is_local = False
        self.local_info.local_addr = addr
        self.local_info.local_shape = shape

    def get_local_shtensor(self, global_name):
        if self.local_info is not None and not self.local_info.is_local:
            shtensor = self.clone(self.name, self.dtype, self.local_info.local_addr, self.loc, self.local_info.local_shape, self.strides, self.scalar,
                                  self.tcm_region, self.tile_map, self.core_map, self.addr_generator, self.inter_addr_id)
            shtensor.local_info = LocalInfo()
            shtensor.local_info.is_local = True
            shtensor.local_info.global_name = global_name
            shtensor.local_info.global_addr = self.addr
            shtensor.local_info.global_shape = self.shape
            return shtensor
        else:
            return self

    def check_local_info(self):
        assert self.local_info.is_local
        if self.tile_map is None:
            assert len(self.local_info.global_shape) == len(self.shape) >= 1
            assert self.shape[0] < self.local_info.global_shape[0]
            if len(self.shape) > 1:
                assert self.shape[1:] == self.local_info.global_shape[1:]
                diff_bytes = (self.local_info.global_shape[0] - self.shape[0]) * np.prod(self.shape[1:])
            else:
                diff_bytes = self.local_info.global_shape[0] - self.shape[0]
        else:
            assert len(self.local_info.global_shape) == len(self.shape) >= 2
            assert self.shape[0] == self.local_info.global_shape[0] == self.tile_map.tile_num
            assert self.shape[1] < self.local_info.global_shape[1]
            if len(self.shape) > 2:
                assert self.shape[2:] == self.local_info.global_shape[2:]
                diff_bytes = (self.local_info.global_shape[1] - self.shape[1]) * np.prod(self.shape[2:])
            else:
                diff_bytes = self.local_info.global_shape[1] - self.shape[1]
        return diff_bytes

    def get_tensor_num(self):
        sum = 1
        for i in self.shape:
            if isinstance(i, Expr) or isinstance(i, Var):
                sum = i * sum
            else:
                sum *= i
        return sum

    def get_tensor_size(self):
        size = self.num * self.ele_bytes
        if isinstance(size, float):
            size = int(size)
        return size

    def mapping_tile(self, axis: int, tile_num: int, tile_id_list: list):
        self.tile_map = ParallelDataMap(axis, tile_num, tile_id_list)

    def mapping_core(self, axis: int, tile_num: int, tile_id_list: list):
        assert self.loc == BufferType.L2 or self.loc == BufferType.L1, 'mapping data to core must on L2 or L1.'
        self.core_map = ParallelDataMap(axis, tile_num, tile_id_list)

    def reduce_tile(self, inplace=True):
        assert isinstance(self.tile_map, ParallelDataMap), (
            "tile_map must be a ParallelDataMap instance"
        )
        if inplace:
            shape = list(self.shape)
            shape.pop(self.tile_map.axis)
            self.shape = tuple(shape)
            self.tile_map = None
            return self
        else:
            shape = list(self.shape)
            shape.pop(self.tile_map.axis)
            return SHTileTensor.from_shtensor(self.clone(name=self.name + "_single_tile", shape=tuple(shape), tile_map=None))

    # set die list for tensor parallel
    def set_die_list(self, die_id_list: list):
        self.die_list = die_id_list

    def set_name(self, name: str):
        self.name = name

    def reshape(self, new_shape):
        if self.value is not None and not self.is_dynamic_shape():
            self.value.reshape(new_shape)

        self.shape = new_shape
        self.num = self.get_tensor_num()
        self.size = self.get_tensor_size()

    def as_type(self, target_type: SHType, with_round: bool = False):
        assert self.value is not None, 'Before u as type, u need have a array first.'
        self.value.as_type(target_type, False)

    def remap(self, src_remap: list, dst_remap: list):
        ...

    def set_addr(self, addr: int, loc=BufferType.TCM):
        self.addr = addr
        self.loc = loc

    def from_pointer_bin(self, tensor):
        if tensor.tile_map is None:
            self.value = SHArray(tensor.shape, tensor.dtype)
            self.value.from_bin(tensor.name)
            self.value.reshape(tensor.shape)
        else:
            tmp_tensor_list = []
            for i in range(tensor.tile_map.tile_num):
                tmp = np.fromfile(tensor.name + f'_tile_{i}' + '.bin', dtype=map_of_type[tensor.dtype])
                tmp_tensor_list.append(tmp)
            self.value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, tensor.tile_map.axis), dtype=tensor.dtype)

    def from_bin(self):
        if self.local_info is None or not self.local_info.is_local:
            if self._pointer != None:
                self.from_pointer_bin(self._pointer)
            else:
                self.from_pointer_bin(self)
        else:
            diff_bytes = self.check_local_info()
            if self.tile_map is None:
                self.value = SHArray(self.shape, self.dtype)
                self.value.from_bin(self.local_info.global_name)[diff_bytes:]
                self.value.reshape(self.shape)
            else:
                tmp_tensor_list = []
                for i in range(self.tile_map.tile_num):
                    tmp = np.fromfile(self.local_info.global_name + f'_tile_{i}' + '.bin', dtype=map_of_type[self.dtype])[diff_bytes:]
                    tmp_tensor_list.append(tmp)
                self.value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, self.tile_map.axis), dtype=self.dtype)
        return self

    def from_bin_without_reshape(self):
        self.value = SHArray(self.shape, self.dtype)
        self.value.from_bin(self.name)
        return self

    def to_bin(self, suffix=None):
        file_name = self.name
        if suffix is not None:
            file_name += suffix
        if self.local_info is None or not self.local_info.is_local:
            if self.tile_map is None:
                self.value.to_bin(file_name)
            else:
                self.value.to_bin(file_name, self.tile_map.tile_num, self.tile_map.axis, self.tile_map.tile_id_list)
        else:
            diff_bytes = self.check_local_info()
            if self.tile_map is None:
                value = np.fromfile(self.local_info.global_name, dtype=map_of_type[self.dtype])
                value[diff_bytes:] = self.value._array.flatten()
                value = SHArray.from_ndarray(value.reshape(self.local_info.global_shape), dtype=self.dtype)
                value = value.to_bin(file_name)
            else:
                tmp_tensor_list = []
                for i in range(self.tile_map.tile_num):
                    tmp = np.fromfile(self.local_info.global_name + f'_tile_{i}' + '.bin', dtype=map_of_type[self.dtype])
                    tmp[diff_bytes:] = self.value._array[i].flatten()
                    tmp_tensor_list.append(tmp)
                value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, self.tile_map.axis).reshape(self.local_info.global_shape),
                                             dtype=self.dtype)
                value.to_bin(file_name, self.tile_map.tile_num, self.tile_map.axis)

    def make_random(self, low: int = None, high: int = None, quant_info: str = '', func=None, half=False):
        """Generate a ndarray instead _array in this instance. 
           The new array's data is random data, The low and high is the limit of random.
           default is None, if u need change u can pass a value.

           support:
                    dtype      default range
                    int8       (-128, 127)
                    int16      (-2^15, 2^15-1)
                    int32      (-2^31, 2^31-1)
                    fp32       (1e-38, 1e+38)
                    bf16       (1e-38, 1e+38)

        Args:
            low (int, optional): _description_. Defaults to None.
            high (int, optional): _description_. Defaults to None.
        """
        if self.value == None:
            self.value = SHArray(self.shape, self.dtype)
            self.value.make_random(low, high, quant_info, func, half=half)

    def linspace(self, begin, end):
        if self.value == None:
            self.value = SHArray(self.shape, self.dtype)
            self.value.linspace(begin, end)

    def make_one(self):
        if self.value == None:
            self.value = SHArray(self.shape, self.dtype)
            self.value.make_one()

    def make_zero(self):
        if self.value == None:
            self.value = SHArray(self.shape, self.dtype)
            self.value.make_zero()

    def get_value(self):
        return self.value

    def reset_value(self, ndarray: np.ndarray):
        self.value = SHArray(ndarray.shape, self.dtype).from_ndarray(ndarray, self.dtype)

    def get_value_as_ndarray(self):
        return self.value.as_ndarray()

    def __string_shape(self):
        shape = '('
        for i, s in enumerate(self.shape):
            shape = shape + str(s)
            if i != len(self.shape) - 1:
                shape += ','

        shape += ')'
        return shape

    def __string_addr(self):
        return str(self.addr)

    def __str__(self) -> str:
        s = f"name: {self.name} shape: {self.__string_shape()} dtype: {SHType2Str[self.dtype]} loc: {self.loc} addr: {self.__string_addr()} tcm_region: {self.tcm_region}"

        if self.strides:
            s += f" strides: [["
            for len in self.strides[0]:
                s += f"{len}, "
            s += '], ['
            for str in self.strides[1]:
                s += f"{str}, "
            s += "]]\n"
        if self.is_const:
            s += " is const"
        if self.addr_generator:
            s += f" addr_generator: {self.addr_generator}"
        s += '\n'
        return s

    def clone(
            self,
            name='unname',  # str = 'unname',
            dtype=None,  # SHType = None,
            addr=None,  #int = None,
            loc=None,  # str = None,
            shape=None,  # tuple = None,
            strides={},  # Union[tuple, None] = {},
            scalar=None,
            tcm_region=None,
            tile_map={},  # Union[ParallelDataMap, None] = {},
            core_map=None,  # ParallelDataMap = None,
            addr_generator={},  # Union[AddrGenerator, None] = {},
            inter_addr_id=None,  # int = None
    ):

        tmp = SHTensor(self.dtype if dtype is None else dtype,
                       self.addr if addr is None else addr,
                       self.loc if loc is None else loc,
                       self.shape if shape is None else shape,
                       self.strides if isinstance(strides, dict) else strides,
                       self.name if name is None else name,
                       scalar=self.scalar if scalar is None else scalar,
                       tcm_region=self.tcm_region if tcm_region is None else tcm_region,
                       tile_map=self.tile_map if isinstance(tile_map, dict) else tile_map,
                       core_map=self.core_map if core_map is None else core_map,
                       addr_generator=self.addr_generator if isinstance(addr_generator, dict) else addr_generator,
                       inter_addr_id=self.inter_addr_id if inter_addr_id is None else inter_addr_id)
        return tmp

    def clear(self):
        self.name = None
        self.dtype = None
        self.addr = None
        self.loc = None
        self.shape = None
        self.strides = None
        self.ele_bytes = None
        self.value = None
        self.num = None
        self.size = None


class VarTensor(SHTensor):

    def __init__(self, var: Var, tile_num=64):
        '''only stage flag use'''
        super().__init__(
            dtype=var.dtype,
            name=var.label,
            addr=0,
            location=BufferType.TCM,
            shape=(1,),  # (tile_num, 1),
            strides=None)
        super().mapping_tile(axis=0, tile_num=tile_num, tile_id_list=[i for i in range(tile_num)])
        self.var = var

    def from_bin(self):
        if self._pointer != None:
            tensor = self._pointer[0]
            tmp_tensor_list = []
            for i in range(tensor.tile_map.tile_num):
                tmp = np.fromfile(tensor.name + f'_tile_{i}' + '.bin', dtype=map_of_type[tensor.dtype])
                tmp_tensor_list.append(tmp)
            self.value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, tensor.tile_map.axis), dtype=tensor.dtype)
        else:
            tmp = np.fromfile(self.var.label + '.bin', dtype=map_of_type[self.dtype])
            self.value = SHArray.from_ndarray(tmp, dtype=self.dtype)
        return self


class ListTensor(SHTensor):

    def __init__(
        self,
        dtype,
        location,
        shape,
        name='uname',
        tcm_region=TCMRegion.Offline,
        axis=1,
        addr=None,
        dim_base_addr=None,
        var=None,
        tile_map: ParallelDataMap = None,
    ):
        '''only batch tensor use'''
        super().__init__(dtype=dtype, addr=addr, location=location, shape=shape, strides=None, name=name, tcm_region=tcm_region, tile_map=tile_map)
        self.axis = axis
        self.addr = addr
        self.dim_base_addr = dim_base_addr
        self.var = var
        self.value_list = []
        self.tensor_list = []
        self.flag = 0 if var == None else 1

    def clone(
            self,
            name='unname',  # str = 'unname',
            dtype=None,  # SHType = None,
            addr=None,  # int = None,
            loc=None,  #str = None,
            shape=None,  #tuple = None,
            strides={},  #Union[tuple, None] = {},
            tcm_region=None,
            tile_map={},  #Union[ParallelDataMap, None] = {},
            core_map=None,  # ParallelDataMap = None,
            addr_generator={},  # Union[AddrGenerator, None] = {},
            inter_addr_id=None,  #int = None
    ):

        tmp = SHTensor(self.dtype if dtype is None else dtype,
                       self.addr if addr is None else addr,
                       self.loc if loc is None else loc,
                       self.shape if shape is None else shape,
                       self.strides if isinstance(strides, dict) else strides,
                       self.name if name is None else name,
                       scalar=None,
                       tcm_region=self.tcm_region if tcm_region is None else tcm_region,
                       tile_map=self.tile_map if isinstance(tile_map, dict) else tile_map,
                       core_map=core_map,
                       addr_generator=self.addr_generator if isinstance(addr_generator, dict) else addr_generator,
                       inter_addr_id=None)

        return tmp

    def initial(self, batch_size: int, tile_num: int, var_list, addr_list):

        def reshape(shape, axis, dim):
            res = []
            for i in range(len(shape)):
                if i == axis:
                    res.append(dim)
                else:
                    res.append(shape[i])
            for i in range(len(shape)):
                if isinstance(res[i], Var):
                    res[i] = 1
            return res

        if self.flag:
            self.tensor_list = [VarTensor(var_list[i], tile_num) for i in range(len(var_list))]
        else:
            self.tensor_list = [
                SHTensor(dtype=self.dtype,
                         addr=addr_list[i],
                         location=BufferType.TCM,
                         shape=reshape(self.shape, self.axis, var_list[i]),
                         name=f'batch_{i}_' + self.name,
                         strides=None,
                         tcm_region=self.tcm_region) for i in range(batch_size)
            ]

        for ten in self.tensor_list:
            ten.tile_map = self.tile_map

    def from_pointer_bin(self, tensor):
        if self.tile_map is None:
            value = SHArray(tensor.shape, tensor.dtype)
            value.from_bin(tensor.name)
            value.reshape(tensor.shape)
        else:
            tmp_tensor_list = []
            for i in range(self.tile_map.tile_num):
                tmp = np.fromfile(tensor.name + f'_tile_{i}' + '.bin', dtype=map_of_type[tensor.dtype])
                tmp_tensor_list.append(tmp)
            value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, self.tile_map.axis), dtype=self.dtype)
        self.value_list.append(value)
        tensor.value = value

    def from_bin(self):
        if self.flag == 1:
            for i in range(len(self.tensor_list)):
                tmp = np.fromfile(self.tensor_list[i].label + '.bin', dtype=map_of_type[self.dtype])
                self.value_list.append(SHArray.from_ndarray(tmp, dtype=self.dtype))
        else:
            for i in range(len(self.tensor_list)):
                if self.local_info is None or not self.local_info.is_local:
                    self.from_pointer_bin(self.tensor_list[i])
                else:
                    diff_bytes = self.check_local_info()
                    if self.tile_map is None:
                        value = SHArray(self.tensor_list[i].shape, self.dtype)
                        value.from_bin(f'batch_{i}_' + self.local_info.global_name)[diff_bytes:]
                        value.reshape(self.tensor_list[i].shape)
                        self.value_list.append(value)
                    else:
                        tmp_tensor_list = []
                        for j in range(self.tile_map.tile_num):
                            tmp = np.fromfile(f'batch_{i}_' + self.local_info.global_name + f'_tile_{j}' + '.bin',
                                              dtype=map_of_type[self.dtype])[diff_bytes:]
                            tmp_tensor_list.append(tmp)
                        self.value_list.append(SHArray.from_ndarray(np.concatenate(tmp_tensor_list, self.tile_map.axis), dtype=self.dtype))
        return self

    def to_bin(self, suffix=None):
        file_name = self.name
        if suffix is not None:
            file_name += suffix
        for i in range(len(self.tensor_list)):
            if self.local_info is None or not self.local_info.is_local:
                if self.tile_map is None:
                    self.value_list[i].to_bin(f'batch_{i}_' + file_name)
                else:
                    self.value_list[i].to_bin(f'batch_{i}_' + file_name, self.tile_map.tile_num, self.tile_map.axis)
            else:
                diff_bytes = self.check_local_info()
                if self.tile_map is None:
                    value = np.fromfile(f'batch_{i}_' + self.local_info.global_name, dtype=map_of_type[self.dtype])
                    value[diff_bytes:] = self.value_list[i].value._array.flatten()
                    value = SHArray.from_ndarray(value.reshape(self.local_info.global_shape), dtype=self.dtype)
                    value = value.to_bin(file_name)
                else:
                    tmp_tensor_list = []
                    for j in range(self.tile_map.tile_num):
                        tmp = np.fromfile(f'batch_{i}_' + self.local_info.global_name + f'_tile_{j}' + '.bin', dtype=map_of_type[self.dtype])
                        tmp[diff_bytes:] = self.value_list[i]._array[j].flatten()
                        tmp_tensor_list.append(tmp)
                    value = SHArray.from_ndarray(np.concatenate(tmp_tensor_list, self.tile_map.axis).reshape(self.local_info.global_shape),
                                                 dtype=self.dtype)
                    value.to_bin(file_name, self.tile_map.tile_num, self.tile_map.axis)

    def make_random(self, low: int = None, high: int = None, quant_info: str = ''):
        for ten in self.tensor_list:
            ten.value = SHArray(ten.shape, self.dtype)
            ten.value.make_random(low, high, quant_info)
            self.value_list.append(ten.value)

    def make_one(self):
        for ten in self.tensor_list:
            ten.value = SHArray(ten.shape, self.dtype)
            ten.value.make_one()
            self.value_list.append(ten.value)

    def make_zero(self):
        for ten in self.tensor_list:
            ten.value = SHArray(ten.shape, self.dtype)
            ten.value.make_one()
            self.value_list.append(ten.value)

    def get_value(self):
        return self.value_list

    def get_value_as_ndarray(self):
        res = []
        for ten in self.tensor_list:
            res.append(ten.value.as_ndarray())
        return res

    def __getitem__(self, index):
        return self.tensor_list[index]

    def __setitem__(self, index, value):
        self.tensor_list[index] = value

    def __str__(self) -> str:
        res = ''
        for ten in self.tensor_list:
            res += str(ten)
            res += '\n'
        return res

    def __len__(self):
        return len(self.tensor_list)

    def mapping_tile(self, axis: int, tile_num: int, tile_id_list: list):
        self.tile_map = ParallelDataMap(axis, tile_num, tile_id_list)

class AGICTensor:

    def __new__(cls, data: Union['AGICTensor', Tuple]):
        """
        Use __new__ method to support two initialization methods
        
        Args:
            data: Can be:
                - AGICTensor object (copy constructor)
                - tuple shape like (3, 128) (create zero tensor with specified shape)
        """
        # Create instance
        instance = super().__new__(cls)

        if isinstance(data, AGICTensor):
            # Copy constructor: create from another AGICTensor
            instance.shape = data.shape
            instance.dtype = data.dtype
            instance.loc = data.loc

        elif isinstance(data, tuple):
            # Create from shape tuple: AGICTensor((3, 128))
            instance.shape = data
            instance.dtype = SHType.fp16
            instance.loc = None  # Default value

        else:
            raise TypeError(f"AGICTensor only supports creation from tuple shape or AGICTensor object, got: {type(data)}")

        return instance

    def __init__(self, data):
        """
        __init__ is called after __new__, nothing to do here
        because dtype and loc are already set in __new__
        """
        self.tile_map = None
        self.core_map = None
        self.remap_fn = None
        self.strides = None
        self.tiling_axis = None
        self.tiling_unit = None
        self.addr = 0
        self.reshaped_shape = None
        self.user_l2_hints = None  # Store user-specified L2 dimension hints
        self.tcm_hints = None  # Store user-specified TCM dimension hints
        self.offset = 0
        self.remap_granu = map_of_bytes_width[self.dtype]
        self.ele_bytes = map_of_bytes_width[self.dtype]
        pass

    def __string_shape(self):
        shape = '('
        for i, s in enumerate(self.shape):
            shape = shape + str(s)
            if i != len(self.shape) - 1:
                shape += ','

        shape += ')'
        return shape

    def __string_addr(self):
        return str(self.addr)

    def __str__(self) -> str:
        s = f"shape: {self.__string_shape()} dtype: {SHType2Str[self.dtype]} loc: {self.loc} addr: {self.__string_addr()}"

        if self.strides:
            s += f" strides: [["
            for len in self.strides[0]:
                s += f"{len}, "
            s += '], ['
            for str in self.strides[1]:
                s += f"{str}, "
            s += "]]\n"
        s += '\n'
        return s

    def __deepcopy__(self, memo):
        """Support for copy.deepcopy()"""
        # Create new instance using the same data source
        if hasattr(self, 'shape'):
            # If we have shape info, create from current instance
            new_obj = AGICTensor(self)
        else:
            # Fallback: create empty and copy attributes
            new_obj = object.__new__(self.__class__)

        # Deep copy all attributes
        for key, value in self.__dict__.items():
            if key not in memo:  # Avoid infinite recursion
                setattr(new_obj, key, deepcopy(value, memo))

        return new_obj

    def __copy__(self):
        """Support for copy.copy()"""
        return AGICTensor(self)

    def get_tensor_num(self):
        sum = 1
        for i in self.shape:
            if isinstance(i, Var) or isinstance(i, Expr):
                sum = i * sum
            else:
                sum *= i
        return sum

    def get_tensor_size(self):
        size = self.get_tensor_num() * map_of_bytes_width[self.dtype]
        if isinstance(size, float):
            assert False, "ensor occupied space must be integer bytes"
        return size

    def to(self, location: str, addr=0):
        assert isinstance(location, str), "loc must be string"
        location_map = {
            "L2": BufferType.L2,
            "NOC_L2": BufferType.NOC_L2,
            "L1": BufferType.L1,
            "TCM": BufferType.TCM,
            "NOC_TCM": BufferType.NOC_TCM,
            "WT": BufferType.Weight,
            "LUT": BufferType.LUT,
            "BIAS": BufferType.Bias
        }
        loc_upper = location.upper()
        if loc_upper in location_map:
            self.loc = location_map[loc_upper]
        else:
            assert False, "invalid location"
        self.addr = addr
        return self

    def astype(self, dtype: str):
        assert isinstance(dtype, str), "dtype must be string"
        # Define data type mapping dictionary
        dtype_map = {
            # Floating point types
            "BF16": SHType.bf16,
            "BFLOAT16": SHType.bf16,
            "FP4": SHType.fp4,
            "FLOAT4": SHType.fp4,
            "FLOAT4E2M1": SHType.fp4_E2M1,
            "FP4E2M1": SHType.fp4_E2M1,
            "FP8": SHType.fp8,
            "FLOAT8": SHType.fp8,
            "FP8E4M3": SHType.fp8_E4M3,
            "FLOAT8E4M3": SHType.fp8_E4M3,
            "FP8E5M2": SHType.fp8_E5M2,
            "FLOAT8E5M2": SHType.fp8_E5M2,
            "FP16": SHType.fp16,
            "FLOAT16": SHType.fp16,
            "FP32": SHType.fp32,
            "FLOAT32": SHType.fp32,

            # Signed integer types
            "INT4": SHType.int4,
            "INT8": SHType.int8,
            "INT16": SHType.int16,
            "INT32": SHType.int32,

            # Unsigned integer types
            "UINT8": SHType.uint8,
            "UINT16": SHType.uint16,
            "UINT32": SHType.uint32
        }

        # Use dictionary for type conversion
        dtype_upper = dtype.upper()
        if dtype_upper in dtype_map:
            self.dtype = dtype_map[dtype_upper]
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
        self.ele_bytes = map_of_bytes_width[self.dtype]
        self.remap_granu = self.ele_bytes
        return self

    def split(self, axis: int, indices_range):
        indices = list(indices_range)
        if self.loc == BufferType.TCM or self.loc == BufferType.NOC_TCM:
            self.tile_map = ParallelDataMap(axis, len(indices), indices)
        elif self.loc == BufferType.L2 or self.loc == BufferType.NOC_L2:
            self.core_map = ParallelDataMap(axis, len(indices), indices)
        return self

    def permute(self, *dims):
        """
        Permute tensor dimensions
        
        Args:
            *dims: dimension indices to permute to
            
        Returns:
            AGICTensor: permuted tensor
        """
        # Handle parameter format
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = dims[0]

        # Convert to remap pattern
        pattern = self._permute_to_remap_pattern(dims)
        self.remap_fn = pattern
        return self

    def _permute_to_remap_pattern(self, dims):
        """
        Convert permute indices to remap pattern
        (0, 2, 1) -> "abc->acb"
        """
        ndim = len(self.shape)
        left = ''.join(chr(ord('a') + i) for i in range(ndim))
        right = ''.join(chr(ord('a') + dims[i]) for i in range(ndim))
        return f"{left}->{right}"

    def remap(self, remap_descrition):
        self.remap_fn = remap_descrition
        return self

    def hints(self, hint_str: str):
        """
        Add dimension hints using unified string format
        
        Args:
            hint_str: String in format "axis->hint_value,axis->hint_value" (e.g., "1->16,3->8")
            
        Returns:
            self: for method chaining
        """
        assert isinstance(hint_str, str), "hint_str must be string"

        # Import here to avoid circular imports

        # Parse hints using unified parser
        parsed_hints = HintParser.parse_hints(hint_str)

        # Store hints based on tensor location
        if self.loc == BufferType.TCM or self.loc == BufferType.NOC_TCM:
            self.tcm_hints = parsed_hints
        elif self.loc == BufferType.L2 or self.loc == BufferType.NOC_L2:
            self.user_l2_hints = parsed_hints
        else:
            # For tensors without location, store in both for future use
            self.tcm_hints = parsed_hints
            self.user_l2_hints = parsed_hints

        return self

    def reshape(self, *target_shape, hint=None):
        """
        Reshape tensor to new shape with optional L2 dimension hints
        
        Args:
            *target_shape: New tensor shape dimensions
            hint: Optional string specifying L2 dimension hints in format "2->16,3->8"
                 meaning L2[2] hint=16, L2[3] hint=8
        """
        orig_size = 1
        for s in self.shape:
            orig_size *= s

        target = list(target_shape)
        auto_pos = None
        for i, s in enumerate(target):
            if s == -1:
                if auto_pos is not None:  # already found -1
                    raise ValueError("Multiple -1 not allowed")
                auto_pos = i

        # calculate -1 dimension
        if auto_pos is not None:
            known = 1
            for i, s in enumerate(target):
                if i != auto_pos:
                    known *= s
            target[auto_pos] = orig_size // known

        self.reshaped_shape = tuple(target)
        self.shape = self.reshaped_shape

        # Store user-specified L2 hints
        if hint:
            self.user_l2_hints = HintParser.parse_l2_hints(hint)

        return self

    def _parse_remap_pattern(self):
        """
        Parse remap pattern to extract original and target sequences
        
        Returns:
            tuple: (original_sequence, target_sequence) or (None, None) if no remap
        """
        if not self.remap_fn or '->' not in self.remap_fn:
            return None, None

        parts = self.remap_fn.split('->', 1)
        if len(parts) != 2:
            return None, None

        original = parts[0].strip()
        target = parts[1].strip()

        if len(original) != len(target):
            raise ValueError(f"Remap pattern length mismatch: {original} vs {target}")

        return original, target

    def get_remap_index_mapping(self):
        """
        Generate forward index mapping for remap operations
        Maps original indices to target indices
        
        Returns:
            dict: Mapping from original index to target index
                 e.g., for "abc->acb" returns {0: 0, 1: 2, 2: 1}
        
        Raises:
            ValueError: If remap pattern is invalid or not a pure permutation
        """
        original, target = self._parse_remap_pattern()

        if original is None:
            # No remap pattern, return identity mapping
            return {i: i for i in range(len(self.shape))}

        # Validate pattern using RemapPatternAnalyzer
        analyzer = RemapPatternAnalyzer()
        analysis = analyzer.analyze(self.remap_fn)

        if analysis.pattern != RemapPattern.PURE_PERMUTE:
            raise ValueError(f"Only pure permutation patterns supported, got: {analysis.pattern}")

        # Use the existing permutation logic from RemapPatternAnalyzer
        permutation = analysis.permutation
        if not permutation:
            raise ValueError("Failed to extract permutation from remap pattern")

        # The permutation array gives us target_pos -> original_pos mapping
        # We need to create original_pos -> target_pos mapping
        forward_mapping = {}
        for target_pos, orig_pos in enumerate(permutation):
            if orig_pos >= 0:  # Valid position
                forward_mapping[orig_pos] = target_pos

        return forward_mapping

    def get_reverse_remap_mapping(self):
        """
        Generate reverse index mapping for remap operations  
        Maps target indices to original indices
        
        Returns:
            dict: Mapping from target index to original index
                 e.g., for "abc->acb" returns {0: 0, 2: 1, 1: 2}
        """
        forward_mapping = self.get_remap_index_mapping()

        # Reverse the mapping: target_index -> original_index
        reverse_mapping = {target_idx: orig_idx for orig_idx, target_idx in forward_mapping.items()}

        return reverse_mapping

    def is_dynamic_shape(self):
        for i in self.shape:
            if isinstance(i, Var) or isinstance(i, Expr):
                return True

        return False

    def force_remap(self, mod_granu_en: bool = False):
        len0 = self.get_tensor_num() if mod_granu_en else self.get_tensor_size()
        if mod_granu_en:
            self.strides = [[len0, 1, 1, 1], [self.ele_bytes, 0, 0, 0]]
        else:
            self.strides = [[len0, 1, 1, 1], [self.ele_bytes, 0, 0, 0]]

    def clone(
        self,
        dtype=None,  # SHType = None,
        addr=None,  #int = None,
        loc=None,  # str = None,
        shape=None,  # tuple = None,
        remap_fn=None,
        offset=None,
        strides=None,
        tile_map=None,
        core_map=None,
        tiling_axis=None,
        tiling_unit=None,
    ):
        shape = self.shape if shape is None else shape
        tmp = AGICTensor(shape)
        tmp.dtype = self.dtype if dtype is None else dtype
        tmp.loc = self.loc if loc is None else loc
        tmp.shape = self.shape if shape is None else shape
        tmp.addr = self.addr if addr is None else addr
        tmp.tile_map = self.tile_map if tile_map is None else tile_map
        tmp.core_map = self.core_map if core_map is None else core_map
        tmp.remap_fn = self.remap_fn if remap_fn is None else remap_fn
        tmp.offset = self.offset if offset is None else offset
        tmp.strides = self.strides if strides is None else strides
        tmp.ele_bytes = map_of_bytes_width[tmp.dtype]
        tmp.tiling_axis = tiling_axis
        tmp.tiling_unit = tiling_unit
        return tmp


class FakeTensor(SHTensor):

    def __init__(self, dtype, addr, location, shape, strides, name='unname', tile_map=None, core_map=None) -> None:
        super().__init__(dtype, addr, location, shape, strides, name, tile_map, core_map)

    def to_bin(self, suffix=None):
        raise AttributeError("Fake Tensor can't to bin")

    def from_bin(self):
        raise AttributeError("Fake Tensor can't from bin")


class SHTileTensor(SHTensor):
    def __init__(
        self,
        dtype,
        addr,
        location,
        shape,
        strides,
        name="unname",
        tile_map=None,
        core_map=None,
    ) -> None:
        super().__init__(
            dtype, addr, location, shape, strides, name, tile_map, core_map
        )

    @classmethod
    def from_shtensor(cls, tensor: SHTensor) -> "SHTileTensor":
        """
        从 SHTensor 实例构建 SHTileTensor

        Args:
            tensor: SHTensor 实例

        Returns:
            SHTileTensor: 新的 SHTileTensor 实例
        """
        instance = cls(
            dtype=tensor.dtype,
            addr=tensor.addr,
            location=tensor.loc,
            shape=tensor.shape,
            strides=tensor.strides,
            name=tensor.name,
            tile_map=tensor.tile_map,
            core_map=tensor.core_map,
        )
        # 复制其他属性
        instance.scalar = tensor.scalar
        instance.tcm_region = tensor.tcm_region
        instance.addr_generator = tensor.addr_generator
        instance.inter_addr_id = tensor.inter_addr_id
        instance.value = tensor.value
        instance.is_const = tensor.is_const
        instance.is_scalar = tensor.is_scalar
        instance.local_info = tensor.local_info
        instance.op_info = tensor.op_info
        instance.is_placeholder = tensor.is_placeholder
        instance._pointer = tensor._pointer
        instance.die_list = tensor.die_list
        return instance

    def clone(self, **kwargs) -> "SHTileTensor":
        base = super().clone(**kwargs)
        return SHTileTensor.from_shtensor(base)

    def clip(self, axis: int, start: int, end: int, inplace=False):
        if inplace:
            assert False, "TODO: support inplace clip"
        else:
            new_shape = list(self.shape)

            if self.strides == None and len(new_shape) > 1:
                strides = [
                    [a for a in new_shape],
                    [math.prod(new_shape[i + 1 :]) for i in range(len(new_shape))],
                ]
            else:
                strides = self.strides
            new_shape[axis] = end - start
            if strides is not None:
                strides[0][axis] = new_shape[axis]
            new_tensor = self.clone(
                name=self.name + f"_clip_{axis}_{start}_{end}",
                shape=tuple(new_shape),
                strides=strides,
            )
            return new_tensor

    def reduce(self, axis: list, inplace=False):
        if inplace:
            assert False, "TODO: support inplace reduce"
        else:
            if self.strides != None:
                assert False, (
                    "reduce currently only support strides is None, if not none , you can diy for loop to calculate reduce strides by yourself"
                )

            new_shape = list(self.shape)
            for a in axis:
                new_shape[a] = 1

            new_tensor = self.clone(
                name=self.name + f"_reduce_{'_'.join(str(a) for a in axis)}",
                shape=tuple(new_shape),
            )
            return new_tensor

    def expend(self, axis: int, times: int, inplace=False):
        if inplace:
            assert False, "TODO: support inplace expend"
        else:
            new_shape = list(self.shape)
            assert new_shape[axis] == 1, "expend only support expend on axis with dim 1"

            if self.strides == None:
                strides = [
                    [a for a in new_shape],
                    [math.prod(new_shape[i + 1 :]) for i in range(len(new_shape))],
                ]
            else:
                strides = copy.deepcopy(self.strides)
            new_shape[axis] = new_shape[axis] * times
            strides[0][axis] = new_shape[axis]
            strides[1][axis] = 0
            new_tensor = self.clone(
                name=self.name + f"_expend_{axis}_{times}",
                shape=tuple(new_shape),
                strides=strides,
            )
            return new_tensor

    def transpose(self, dim0: int, dim1: int, inplace=False) -> "SHTileTensor":
        """
        交换两个维度的位置

        Args:
            dim0: 第一个维度索引
            dim1: 第二个维度索引
            inplace: 是否原地修改

        Returns:
            SHTileTensor: 转置后的张量
        """
        ndim = len(self.shape)
        assert 0 <= dim0 < ndim, f"dim0 {dim0} out of range for tensor with {ndim} dims"
        assert 0 <= dim1 < ndim, f"dim1 {dim1} out of range for tensor with {ndim} dims"

        new_shape = list(self.shape)

        # 如果 strides 为 None，先生成默认 strides
        if self.strides is None:
            strides = [
                [a for a in new_shape],
                [math.prod(new_shape[i + 1 :]) for i in range(len(new_shape))],
            ]
        else:
            strides = copy.deepcopy(self.strides)

        # 交换 shape
        new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]

        # 交换 strides
        strides[0][dim0], strides[0][dim1] = strides[0][dim1], strides[0][dim0]
        strides[1][dim0], strides[1][dim1] = strides[1][dim1], strides[1][dim0]

        if inplace:
            self.shape = tuple(new_shape)
            self.strides = strides
            return self
        else:
            new_tensor = self.clone(
                name=self.name + f"_transpose_{dim0}_{dim1}",
                shape=tuple(new_shape),
                strides=strides,
            )
            return new_tensor

    def to_engine_strides(self, utils: int):
        """
        将 SHTileTensor 的 strides 转换为 Engine 需要的格式
        """

        def merge_continuous_strides(strides):
            """
            合并连续的 strides 对
            当 strides[0][i] == strides[1][i+1] 时，表示连续，将其合并
            合并后: strides[0][i] *= strides[0][i+1], 删除 i+1 位置的元素
            """
            lengths, steps = strides[0], strides[1]
            i = 0
            while i < len(lengths) - 1:
                if isinstance(lengths[i], int) and isinstance(steps[i+1], int) and lengths[i] == steps[i + 1]:
                    lengths[i] *= lengths[i + 1]
                    lengths.pop(i + 1)
                    steps.pop(i + 1)
                else:
                    i += 1
            return [lengths, steps]

        if self.strides is None:
            return
        ## 反转strides 适配engine配置
        ori_strides = [self.strides[0][::-1], self.strides[1][::-1]]
        strides = merge_continuous_strides(ori_strides)
        assert strides[0][0] * self.ele_bytes % utils == 0, (
            "tile tensor strides to dma length_0 need align"
        )
        assert strides[1][0] == 1, "tile tensor strides to dma stride_0 need == 1"
        for i, val in enumerate(strides[1][1:]):
            assert val * self.ele_bytes % utils == 0, (
                f"tile tensor strides to dma stride_{i} need align"
            )
        strides[0][0] = strides[0][0] * self.ele_bytes // utils
        for i, val in enumerate(strides[1][1:]):
            strides[1][i + 1] = val * self.ele_bytes // utils
        assert len(strides[0]) <= 4, "tile tensor to dma max support 4d"
        while len(strides[0]) < 4:
            strides[0].append(1)
            strides[1].append(0)

        self.strides = strides


class SHBufferTensor(SHTileTensor):
    def __init__(
        self,
        dtype,
        addr,
        location,
        shape,
        strides,
        name="unname",
        tile_map=None,
        core_map=None,
    ) -> None:
        super().__init__(
            dtype, addr, location, shape, strides, name, tile_map, core_map
        )

    def clone(self, **kwargs) -> "SHBufferTensor":
        base = super().clone(**kwargs)
        return SHBufferTensor(
            dtype=base.dtype,
            addr=base.addr,
            location=base.loc,
            shape=base.shape,
            strides=base.strides,
            name=base.name,
            tile_map=base.tile_map,
            core_map=base.core_map,
        )

    @classmethod
    def from_shtensor(
        cls, tensor: SHTensor, loc: BufferType = BufferType.L2
    ) -> "SHBufferTensor":
        instance = cls(
            dtype=tensor.dtype,
            addr=tensor.addr,
            location=loc,
            shape=tensor.shape,
            strides=tensor.strides,
            name=tensor.name,
            tile_map=tensor.tile_map,
            core_map=tensor.core_map,
        )
        # 复制其他属性
        instance.scalar = tensor.scalar
        instance.tcm_region = tensor.tcm_region
        instance.addr_generator = tensor.addr_generator
        instance.inter_addr_id = tensor.inter_addr_id
        instance.value = tensor.value
        instance.is_const = tensor.is_const
        instance.is_scalar = tensor.is_scalar
        instance.local_info = tensor.local_info
        instance.op_info = tensor.op_info
        instance.is_placeholder = tensor.is_placeholder
        instance._pointer = tensor._pointer
        instance.die_list = tensor.die_list
        return instance

    def to_core_strides(
        self, axis: int, core_num: int = L2.CORE_NUM, utils: int = L2.DMA_UNITS
    ):
        assert self.loc == BufferType.L2 or self.loc == BufferType.NOC_L2, (
            "split_to_core only support L2 tensor"
        )
        assert self.strides is None, (
            "split_to_core require strides is None, if not none , you can diy for loop to calculate core strides by yourself"
        )
        assert self.shape[-1] * self.ele_bytes % utils == 0, (
            "split_to_core require last dim size * ele_bytes need % 16 == 0, if not you can pad the shape to meet this requirement"
        )

        # Create tile map for core splitting
        self.core_map = ParallelDataMap(axis, core_num, [i for i in range(core_num)])

        strides = [
            [a for a in self.shape],
            [math.prod(list(self.shape[i + 1 :])) for i in range(len(self.shape))],
        ]
        strides[0][axis] = strides[0][axis] // core_num
        for i in range(axis + 1, len(self.shape)):
            strides[1][i] = strides[1][i] // core_num
        strides[0].insert(axis + 1, core_num)
        strides[1].insert(axis + 1, L2.CORE_STRIDE)

        self.strides = strides
        # self.to_dma_strides()


if __name__ == "__main__":
    t0 = AGICTensor((2, 32, 16)).permute(0, 2, 1)
    t1 = AGICTensor((2, 32, 16)).astype("bf16").to("l2")
    t2 = AGICTensor(t1)

    t3 = AGICTensor((4, 33, 16)).to("tcm").remap("aBc->abc")
    t4 = AGICTensor((4, 33, 16)).to("l2").split(0, range(2))
