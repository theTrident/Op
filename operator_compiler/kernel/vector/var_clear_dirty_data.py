from abc import ABC
from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, MulsInst, SubInst, InNumTraits, ParSel
from AGOPS.utility import SHTensor


class KVarClearDirtyData(VecKernel, ABC):
    """specific pattern for the variance that clear dirty data."""

    def __init__(self, name):
        super().__init__(name, InNumTraits.two)
        self.dirty_num: int = 0
        self.tensors = []

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        """ normalize shape to kernel can deal.

        Args:
            tensor_in_list (List[SHTensor]): List[0]: sum of (x - mean)^2 that with dirty data.
                                             List[1]: mean.
            tensor_out_list (List[SHTensor]): output shape like input[0].
            attrs (dict, optional): key: dirty_num: dirty data num.
        """
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.dirty_num = self.attrs['dirty_num']
        self.set_core_id()
        self.split_core_axis_new()
        self.__alloc__()
        self.cfg.set_reg_table(self.reg_table)

    def __alloc__(self):
        self.tensors = self.get_all_tensor(1)
        i_block = L1Block([i for i in range(7)])
        o_block = L1Block([i + 7 for i in range(7)])
        mean_block = L1Block([14])
        b_2 = L1Block([15])

        i_shape = self.tensor_in_list[0].shape
        i_block.layout = min(self.prod(i_shape[-2:]), 7 * 256)
        i_block.length = self.prod(i_shape[-2:])
        o_block.layout = i_block.layout
        o_block.length = i_block.length
        mean_block.layout = i_block.layout
        mean_block.length = i_block.length
        b_2.layout = mean_block.layout
        b_2.length = mean_block.length

        self.reg_table[self.tensors[0]] = i_block
        self.reg_table[self.tensors[1]] = mean_block
        self.reg_table[self.tensors[2]] = b_2
        self.reg_table[self.tensors[-1]] = o_block

    def ck_len_sync(self):
        return 0

    def lowering(self) -> list:
        self.cfg.set_run_mode()
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])
        # mean ^ 2
        pow_inst = MulInst(self.reg_table[self.tensors[1]], self.reg_table[self.tensors[1]], self.reg_table[self.tensors[2]])
        # n*mean^2
        factor = self.build_param(self.dirty_num, ParSel.mul_par)
        mul_factor = MulsInst(self.reg_table[self.tensors[2]], self.reg_table[self.tensors[1]])
        # sum(x-mean) - n*mean^2
        sub_inst = SubInst(self.reg_table[self.tensors[0]], self.reg_table[self.tensors[1]], self.reg_table[self.tensors[-1]])
        self.cfg.set_parameter(factor)
        _exec = [pow_inst, mul_factor, sub_inst]
        for i in _exec:
            i.build()
            last_en = True if i == _exec[-1] else False
            self.cfg.compute(i, last_en)

        self.cfg.store(self.tensor_out_list[0])
        return [self.cfg.cfg]
