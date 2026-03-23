import struct
from typing import Dict, List, Union
from AGOPS.operator_compiler.base import SHKernel
from AGOPS.utility import SHTensor, BufferType, TernaryOp, Expr
from AGOPS.utility import Vector_L1 as L1

from AGOPS.operator_compiler.kernel.vector.helper import VectorConfigPro, L1Block, Parameter, ParSel, InNumTraits


class VecKernel(SHKernel):

    def __init__(self, name, in_num_traits: Union[None, str] = None):
        super().__init__(name)
        self.cfg = VectorConfigPro(f'{name}_kernel')
        self.reg_table: Dict[SHTensor, L1Block] = {}
        self.len_sync = None
        self.in_num_traits: Union[None, str] = in_num_traits

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs={}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.len_sync = self.ck_len_sync()
        self.cfg.set_len_sync(self.len_sync)

    def ck_len_sync(self):
        """ default enable. if need close len_sync need overload this func."""
        return 1

    def set_core_id(self, ids: Union[List[int], None] = None):
        if ids is None:
            input_core_id = self.tensor_in_list[0].core_map
            _ids = input_core_id.tile_id_list if input_core_id else [i for i in range(4)]
            super().set_core_id(_ids)
        else:
            super().set_core_id(ids)

    def split_core_axis_new(self):
        if self.in_num_traits == InNumTraits.two:
            tensors = [self.tensor_in_list[0], self.tensor_in_list[1], self.tensor_out_list[0]]
            for i, t in enumerate(tensors):
                c_map = t.core_map
                if c_map:
                    _s = list(t.shape)
                    _s[c_map.axis] = _s[c_map.axis] // c_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_s)

                self.tensor_in_list[0] = tensors[0]
                self.tensor_in_list[1] = tensors[1]
                self.tensor_out_list[0] = tensors[2]
        else:
            assert False, 'nonsupport.'

    def gen_placeholder(self, num: int):
        inter_tensor = []
        for i in range(num):
            t = self.tensor_in_list[0].clone(name=f'%{i}', loc=BufferType.L1, addr=-1)
            t.is_placeholder = True
            inter_tensor.append(t)
        return inter_tensor

    def get_all_tensor(self, placeholder_num: int = 0) -> List[SHTensor]:
        temp_tensors = []
        if placeholder_num:
            temp_tensors = self.gen_placeholder(placeholder_num)

        tensor_list = []
        tensor_list.extend(self.tensor_in_list)
        tensor_list.extend(temp_tensors)
        tensor_list.extend(self.tensor_out_list)
        return tensor_list

    def build_param(self, value, par_sel: ParSel, from_l1=False, l1_addr=0, l1_sel=0, is_float=True):
        """set paramter.

        Args:
            value (_type_): The value, u want set, fp32.
            par_sel (ParSel): Parameter act on which inst mode.
            from_l1 (bool, optional): get parameter from l1, not value. Defaults to False.
            l1_addr (int, optional): the value addr on l1. Defaults to 0.
            l1_sel (int, optional): select which value, 1 of 16. Defaults to 0.
            is_float (bool, optional): value is or not float.
        """
        if from_l1:
            param = Parameter()
            param.par_sel = par_sel
            param.from_l1 = True
            param.l1_addr = l1_addr
            param.l1_sel = l1_sel
            param.value = 0
        else:
            param = Parameter()
            if is_float and not isinstance(value, Expr):
                param.value = struct.unpack('I', struct.pack('f', value))[0]
            else:
                param.value = value
            param.par_sel = par_sel
        return param

    def set_block_len(self, block: L1Block, tensor: SHTensor, bank_num: int):
        if tensor.is_dynamic_shape():
            block.layout = TernaryOp(tensor.num, bank_num * 256, '<')
        else:
            block.layout = min(block.bank_num * L1.L1_BANK_SZ // 4, block.length)

    def split_core_axis(self, tensor: SHTensor):
        if tensor.core_map is None:
            return tensor
        if not tensor.is_dynamic_shape():
            core_map = self.tensor_in_list[0].core_map
            _shape = list(tensor.shape)
            _shape[core_map.axis] = _shape[core_map.axis] // core_map.tile_num
            return tensor.clone(tensor.name, shape=tuple(_shape))
        else:
            core_map = self.tensor_in_list[0].core_map
            _shape = list(tensor.shape)
            _shape[core_map.axis] = _shape[core_map.axis] // core_map.tile_num
            return tensor.clone(tensor.name, shape=tuple(_shape))

    def get_max_m(self, bank_num: int, n_len):
        return bank_num * 256 // (((n_len) + 31) // 32 * 32)

    def prod(self, shape):
        res = 1
        for t in shape:
            res = res * t

        return res
