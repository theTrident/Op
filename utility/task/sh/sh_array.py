from typing import Union

import numpy as np

from AGOPS.lib import bf16skl
from AGOPS.utility.task.sh.sh_type import SHType
from AGOPS.utility.data.common import fp32_to_fp8

map_of_type = {
    SHType.fp32: np.float32,
    SHType.bf16: np.uint16,
    SHType.fp16: np.float16,
    SHType.int8: np.int8,
    SHType.uint8: np.uint8,
    SHType.int16: np.int16,
    SHType.uint16: np.uint16,
    SHType.int32: np.int32,
    SHType.uint32: np.uint32,
    SHType.int64: np.int64,
    SHType.fp64: np.float32,
    SHType.int4: np.int8,
    SHType.fp8: np.int8,
    SHType.fp16: np.float16
}


class SHArray(object):

    def __init__(self, shape: tuple, dtype: SHType = SHType.fp32) -> None:
        self._shape = shape
        self._sh_type: SHType = dtype
        self._array = np.ndarray(shape, dtype=map_of_type[dtype])
        if dtype == SHType.int4:
            int4_shape = list(shape)
            assert int4_shape[-1] % 2 == 0
            int4_shape[-1] = int4_shape[-1] // 2
            self._array = np.ndarray(int4_shape, dtype=map_of_type[dtype])
        # self._array = None

    @classmethod
    def from_ndarray(cls, ndarray: np.ndarray, dtype: SHType):
        """Create a SHArray from ndarray.

        Args:
            ndarray (np.ndarray): the data what u want use to create.

        Returns:
            SHArray: the new SHArray that create according to the data u given.
        """
        temp = cls(ndarray.shape, dtype)
        temp._array = ndarray
        return temp

    @classmethod
    def from_list(cls, list: list, dtype: SHType):
        temp = np.array(list, dtype=map_of_type[dtype])
        return cls.from_ndarray(temp, dtype)

    def from_bin(self, file_name: str, path: str = './'):
        self._array = np.fromfile(path + file_name + '.bin', dtype=map_of_type[self._sh_type])

    def to_bin(self, file_name: str, tile_num=None, tile_axis=None, tile_id_list=[0]):
        if tile_num is None:
            self._array.tofile(file_name + '.bin')
        else:  # split tile_axis to
            tmp_array_list = np.split(self._array, tile_num, tile_axis)
            for i, array in enumerate(tmp_array_list):
                array.tofile(file_name + f'_tile_{tile_id_list[i]}' + '.bin')
            # for i in range(tile_num):
            #     breakpoint()

            #     tmp_array_shpae = self._array.shape
            #     tmp_array = self._array.flatten()
            #     tmp_array = self._array[i]

            #     tmp_array.tofile(file_name + f'_tile_{i}' + '.bin')

    def as_ndarray(self):
        """ convert sh_array to numpy nd_array."""
        return self._array

    def as_torch_array(self):
        """convert sh_array to torch array."""
        ...

    def as_type(self, dst_type: SHType, with_round: bool = False):
        if self._sh_type == SHType.bf16:
            if dst_type == SHType.fp32:
                self._array = bf16skl.bf16tofp32(self._array)
            else:
                assert False, 'Support after a few time.'
        elif self._sh_type == SHType.fp32 and dst_type == SHType.bf16:
            if with_round:
                self._array = bf16skl.fp32tobf16(self._array, 1)
            else:
                self._array = bf16skl.fp32tobf16(self._array)
        else:
            self._array = self._array.astype(map_of_type[self._sh_type])

        # update type.
        self._sh_type = dst_type

    def reshape(self, shape: tuple):
        self._array = self._array.reshape(shape)

    def linspace(self, start, stop):
        orient_shape = self._array.shape
        last_axis_len = self._array.shape[-1]
        length = np.prod(self._array.shape) // last_axis_len
        array = np.empty((length, last_axis_len), np.float32)
        for i in range(length):
            array[i] = np.linspace(start, stop, last_axis_len)

        self._array = array
        self._array = bf16skl.fp32tobf16(self._array).reshape(self._array.shape)

    def make_random(self, low: Union[int, float] = None, high: Union[int, float] = None, quant_info: str = '', func=None, half=False):
        """Generate a ndarray instead _array in this instance. 
           The new array's data is random data, The low and high is the limit of random.
           default is None, if u need change u can pass a value.

           support:
                    dtype      default range
                    int8       (-128, 127)
                    int16      (-2^15, 2^15-1)
                    uint16     (0, 2^16-1)
                    int32      (-2^31, 2^31-1)
                    fp32       (1e-38, 1e+38)
                    bf16       (1e-38, 1e+38)

        Args:
            low (int, optional): _description_. Defaults to None.
            high (int, optional): _description_. Defaults to None.
        """
        if func is not None:
            self._array = func()
            return

        if self._sh_type == SHType.int8:
            low_limit = -128 if low == None else low
            high_limit = 128 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, dtype=np.int8)
        elif self._sh_type == SHType.uint8:
            low_limit = 0 if low == None else low
            high_limit = 255 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, dtype=np.uint8)
        elif self._sh_type == SHType.fp32:
            low_limit = -100 if low == None else low
            high_limit = 100 if high == None else high
            self._array = np.random.uniform(low_limit, high_limit, self._array.shape).astype(np.float32)
        elif self._sh_type == SHType.bf16:
            low_limit = -100 if low == None else low
            high_limit = 100 if high == None else high
            self._array = np.random.uniform(low_limit, high_limit, self._array.shape).astype(np.float32)
            if half:
                # triu_indices(n, k, m) returns indices for (n, m) matrix: row in [0,n-1], col in [0,m-1]
                # We index array[..., row, col] with shape (..., shape[-2], shape[-1]), so n=shape[-2], m=shape[-1]
                self._array = np.random.uniform(0, 0, self._array.shape).astype(np.float32)
                triu_idx = np.triu_indices(n=self._array.shape[-2], k=1, m=self._array.shape[-1])
                self._array[..., triu_idx[0], triu_idx[1]] = -np.inf
                
            self._array = bf16skl.fp32tobf16(self._array).reshape(self._array.shape)
        elif self._sh_type == SHType.fp16:
            low_limit = -100 if low == None else low
            high_limit = 100 if high == None else high
            self._array = np.random.uniform(low_limit, high_limit, self._array.shape).astype(np.float16)
        elif self._sh_type == SHType.uint16:
            low_limit = 0 if low == None else low
            high_limit = 2**16 - 1 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape).astype(np.uint16)
        elif self._sh_type == SHType.int32:
            low_limit = -2**31 if low == None else low
            high_limit = 2**31 - 1 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
        elif self._sh_type == SHType.uint32:
            low_limit = 0 if low == None else low
            high_limit = 2**31 - 1 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
        elif self._sh_type == SHType.int64:
            low_limit = -2**63 if low == None else low
            high_limit = 2**63 - 1 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
        elif self._sh_type == SHType.int16:
            low_limit = -2**15 if low == None else low
            high_limit = 2**15 - 1 if high == None else high
            self._array = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
        elif self._sh_type == SHType.fp16:
            low_limit = -100 if low == None else low
            high_limit = 100 if high == None else high
            self._array = np.random.uniform(low_limit, high_limit, self._array.shape).astype(np.float16)
        elif self._sh_type == SHType.int4:
            low_limit = -8 if low == None else low
            high_limit = 7 if high == None else high
            tmp1 = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
            tmp2 = np.random.randint(low_limit, high_limit, self._array.shape, self._array.dtype)
            self._array = tmp1 << 4 | tmp2
        elif self._sh_type == SHType.fp8:
            low_limit = -8 if low == None else low
            high_limit = 8 if high == None else high
            fp8_e_bias = (1 << (int(quant_info[3]) - 1)) - 1
            fp8_e_len = int(quant_info[3])
            fp8_m_len = int(quant_info[5])
            tmp1 = np.random.uniform(low_limit, high_limit, self._array.shape).astype(np.float32)
            tmp2 = fp32_to_fp8(tmp1, fp8_e_bias=fp8_e_bias, fp_e_len=8, fp_m_len=23, fp8_e_len=fp8_e_len, fp8_m_len=fp8_m_len)
            self._array = tmp2
        else:
            assert False, "[utility][sharray] nonsupport please dingding zhang chi."

    def make_one(self):
        self._array = np.ones(self._array.shape, self._array.dtype)

    def make_zero(self):
        self._array = np.zeros(self._array.shape, self._array.dtype)
