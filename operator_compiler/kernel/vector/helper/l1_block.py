from typing import Union
from AGOPS.utility import Vector_L1 as L1


class L1Block(object):

    def __init__(self, bank_index, shape=None, l2_ele_width=None):
        self.bank_index: list = bank_index
        self.bank_num: int = len(self.bank_index)
        self.addr: int = self.bank_index[0] * L1.L1_BANK_SZ // L1.L1_UNITS
        self.layout: Union[int, tuple] = None
        self.length: int = None
        self.shape: tuple = shape
        self.strides: list = []
        self.l2_ele_width: int = l2_ele_width

    def enbale_mn(self, tensor):
        ...

    def __repr__(self) -> str:
        return f"bank_index : {self.bank_index}, addr: {self.addr}, layout: {self.layout}"

    ...
