from abc import abstractclassmethod
from typing import List
from AGOPS.utility import SHTensor


class AttentionStrategy:

    def __init__(self, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, qkv_tile_head=None):
        self.tensor_in_list: List[SHTensor] = tensor_in_list
        self.tensor_out_list: List[SHTensor] = tensor_out_list
        self.attrs = attrs
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier
        self.var_list = []
        self.head_dim_list = []
        self.in_ele_bytes = []
        self.out_ele_bytes = []
        self.qkv_tile_head = qkv_tile_head

    """Get each tensor's element size
    Parameters
    ----------
    
    Returns
    ------- 
    """

    def preprocess(self):

        for in_ten in self.tensor_in_list:
            self.in_ele_bytes.append(in_ten.ele_bytes)

        for out_ten in self.tensor_out_list:
            self.out_ele_bytes.append(out_ten.ele_bytes)

    @abstractclassmethod
    def compute():
        ...

    @abstractclassmethod
    def prefill_lower():
        ...

    @abstractclassmethod
    def decode_lower():
        ...

    def gen_round_list(self, qkv_heads, is_stand):
        qkv_round = [isinstance(head, float) for head in qkv_heads]
        if is_stand and qkv_round[2] == True:
            qkv_round[2] = False
        qkv_round_times = [int(1 // head) for head in qkv_heads]
        return qkv_round, qkv_round_times