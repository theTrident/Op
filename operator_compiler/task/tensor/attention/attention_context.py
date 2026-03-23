from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.task.tensor.attention.gqa_round import GQARoundStratgy
from AGOPS.operator_compiler.task.tensor.attention.sd_attention import StableDifusionStratgy
from AGOPS.operator_compiler.task.tensor.attention.stand_round import StandRoundStrategy
from AGOPS.operator_compiler.task.tensor.attention.gqa import GQAStratgy
from AGOPS.operator_compiler.task.tensor.attention.gqa_all_round import GQAAllRoundStratgy
from AGOPS.operator_compiler.task.tensor.attention.mha_stand import MultiHeadStandStratgy
from AGOPS.operator_compiler.task.tensor.attention.schemes import Scheme


class AttentionContext:

    def __init__(self, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier):
        self.i_list: List[SHTensor] = tensor_in_list
        self.o_list: List[SHTensor] = tensor_out_list
        self.attrs = attrs
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier

    def choose_strategy(self):
        if 'tile_num' in self.attrs:
            TILE_NUM = self.attrs['tile_num']
        else:
            TILE_NUM = 64
        if 'kv_trans' in self.attrs and self.attrs['kv_trans'] == False:
            return StableDifusionStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier)
        qkv_pertile_heads = [1] * 3
        scheme = Scheme(TILE_NUM, self.attrs['head_dim'], self.attrs['num_heads'], self.attrs['num_key_value_heads'])
        qkv_pertile_heads = scheme.get_per_tile_heads()
        if 'no_kv_cache' in self.attrs:
            if self.attrs['num_heads'] == self.attrs['num_key_value_heads']:
                return StandRoundStrategy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)
            elif isinstance(qkv_pertile_heads[0], int):
                return GQARoundStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)

        if qkv_pertile_heads[0] != qkv_pertile_heads[1]:
            if isinstance(qkv_pertile_heads[1], int):
                return GQAStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)
            elif isinstance(qkv_pertile_heads[0], int):
                return GQARoundStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)
            else:
                return GQAAllRoundStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)
        elif isinstance(qkv_pertile_heads[0], float):
            return StandRoundStrategy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)
        else:
            return MultiHeadStandStratgy(self.i_list, self.o_list, self.attrs, self.sbarrier, self.wbarrier, qkv_pertile_heads)

    def implement(self):
        strategy = self.choose_strategy()
        strategy.preprocess()
        jobs = strategy.compute()
        return jobs
