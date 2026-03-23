from typing import List
from xmlrpc.client import boolean
from AGOPS.utility import SHTensor, SHArray
import copy


class Context(object):

    def __init__(self, name: str, sbarrier, wbarrier) -> None:
        self.name = name
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier

        self.op_type = None
        self.kernel_list = []

        self.table: SHArray = None


class DLTContext(Context):

    def __init__(self, name: str, sbarrier: List[int], wbarrier: List[int]) -> None:
        super().__init__(name, sbarrier, wbarrier)

        self.in_list: List[SHTensor] = None
        self.out_list: List[SHTensor] = None
        self.attrs: dict = {}

        self.prefetch: boolean = True
        self.addr_gens: List = []

    def init_context(self, node_type, tensor_in_list, tensor_out_list, attrs):
        self.node_type = node_type
        self.in_list = copy.deepcopy(tensor_in_list)
        self.out_list = copy.deepcopy(tensor_out_list)
        self.attrs = copy.deepcopy(attrs)
