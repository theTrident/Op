from typing import Union
from AGOPS.utility import Expr
from enum import Enum
from dataclasses import dataclass


class DataOperation(Enum):
    LOAD = 0
    STROE = 1


class LayoutKind(object):
    BKMK16 = 'BKMK16'
    ELEMENT_WISE = 'ELEMENT_WISE'
    NKN16K16 = 'NKN16K16'
    KNK16N16 = 'KNK16N16'
    BNKN16K16 = 'BNKN16K16'
    KMK16 = 'KMK16'
    MK = 'MK'
    M1 = 'M1'
    M = 'M'
    KMM16K16 = 'KMM16K16'


@dataclass
class TensorInfo:
    data_operation: DataOperation
    src_layout: LayoutKind
    dst_layout: LayoutKind
    addr: Union[int, Expr]
    ele_bytes: int
    shape: tuple
    batch: int = 1
    tiling_unit: int = 0
    remain_unit: int = 0
    tiling_axis: int = -1


class OpInfo:

    def __init__(self, name, i_list=None, o_list=None, **kwargs):
        # Basic attributes
        self.name = name
        self.i_list = i_list
        self.o_list = o_list
        # Store extra attributes
        self._extra_attrs = {}

        # Add all extra keyword arguments as attributes
        for key, value in kwargs.items():
            setattr(self, key, value)
            self._extra_attrs[key] = value

    def add_attribute(self, name, value):
        """Add a new attribute"""
        setattr(self, name, value)
        self._extra_attrs[name] = value
        return self

    def get_attribute(self, name, default=None):
        """Get attribute value, return default if not exists"""
        return getattr(self, name, default)

    def has_attribute(self, name):
        """Check if attribute exists"""
        return hasattr(self, name)

    def get_all_attributes(self):
        """Get all extra attributes"""
        return self._extra_attrs.copy()

    def __str__(self):
        base_info = f"OpInfo(name={self.name}, inputs={self.input_types}, outputs={self.output_types}, shapes={self.shapes})"
        if self._extra_attrs:
            attrs_str = ", ".join(f"{k}={v}" for k, v in self._extra_attrs.items())
            return f"{base_info}, Extra Attributes: {attrs_str}"
        return base_info


if __name__ == '__main__':
    # Create basic OpInfo
    conv_op = OpInfo(name="Conv2D",
                     input_types=["float32", "float32"],
                     output_types=["float32"],
                     shapes=[(None, 28, 28, 3), (3, 3, 3, 16), (None, 26, 26, 16)])

    # Add Conv2D specific attributes
    conv_op.add_attribute("strides", [1, 1])
    conv_op.add_attribute("padding", "VALID")
    conv_op.add_attribute("dilation_rate", [1, 1])

    # Create time directly add extra attributes
    pool_op = OpInfo(name="MaxPool", input_types=["float32"], output_types=["float32"], pool_size=[2, 2], strides=[2, 2], padding="SAME")

    print(conv_op)
    print(pool_op)
    print(f"Conv2D padding: {conv_op.padding}")
    print(f"MaxPool has dilation_rate: {pool_op.has_attribute('dilation_rate')}")
