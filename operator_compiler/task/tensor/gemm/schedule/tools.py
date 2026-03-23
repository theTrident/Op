from AGOPS.utility import L2, bracket_expr
from AGOPS.operator_compiler.task.tensor.tensor_base import MultiL2BufferManager


class GemmL2BufferManager(MultiL2BufferManager):

    def __init__(self, k_group) -> None:
        super().__init__(k_group)

    def gen_core_stride(self, tensor, group=1):
        if tensor.core_map.tile_num == L2.CORE_NUM:
            assert tensor.core_map.axis == -2
            stride = [[L2.CORE_NUM, tensor.size * group // L2.DMA_UNITS // L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]]
        elif tensor.core_map.tile_num == 1:
            assert tensor.core_map.axis == -2
            assert tensor.core_map.tile_id_list[0] == 0
            stride = None
        else:
            assert False
        return stride

    def gen_per_k_l2_addr_offset(self, tensor, round):
        return round * bracket_expr(tensor.size // tensor.core_map.tile_num)


# class L2BufferManager():

#     def __init__(self, k_group) -> None:
#         self.tensor_read_groups = [0, 1, 2, 3]
#         self.tensor_write_groups = [4, 5]
#         self.vector_write_groups = [6, 7]
#         self.k_group = k_group

#     def gen_per_k_noc_tensor(self, tensor:SHTensor, idx: int, round: int):
#         stride = self.__gen_core_stride(tensor)
#         addr = BracketExpr(self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE + round * BracketExpr(tensor.size // tensor.core_map.tile_num))
#         return tensor.clone(addr=addr, loc=BufferType.NOC_L2, strides=stride, inter_addr_id=-1, addr_generator=None)

#     def gen_per_k_ten_in_tensor(self, tensor:SHTensor, idx: int, round: int):
#         stride = self.__gen_core_stride(tensor)
#         addr = BracketExpr(self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE + round * BracketExpr(tensor.size // tensor.core_map.tile_num))
#         return tensor.clone(addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

#     def gen_noc_tensor(self, tensor:SHTensor, idx: int):
#         stride = self.__gen_core_stride(tensor, self.k_group)
#         addr = self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE
#         shape = list(tensor.shape)
#         shape[0] *= self.k_group
#         return tensor.clone(shape=shape, addr=addr, loc=BufferType.NOC_L2, strides=stride, inter_addr_id=-self.k_group, addr_generator=None)

#     def gen_ten_in_tensor(self, tensor:SHTensor, idx: int):
#         stride = self.__gen_core_stride(tensor, self.k_group)
#         addr = self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE
#         shape = list(tensor.shape)
#         shape[0] *= self.k_group
#         return tensor.clone(shape=shape, addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

#     # TODO checkout tensor size < buffer size
#     def gen_ten_out_tensor(self, tensor:SHTensor, idx: int):
#         addr = self.tensor_write_groups[idx] * L2.L2_GROUP_SIZE
#         return tensor.clone(addr=addr, loc=BufferType.L2, strides=None, dtype=SHType.fp32, addr_generator=None)

#     def gen_vec_out_tensor(self, tensor:SHTensor, idx: int):
#         addr = self.vector_write_groups[idx] * L2.L2_GROUP_SIZE
#         return tensor.clone(addr=addr, loc=BufferType.L2, strides=None, dtype=SHType.fp32, addr_generator=None)

#     def gen_last_vec_out_tensor(self, tensor:SHTensor):
#         addr = self.vector_write_groups[-1] * L2.L2_GROUP_SIZE
#         stride = self.__gen_core_stride(tensor, self.k_group)
#         return tensor.clone(addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

#     def __gen_core_stride(self, tensor, group = 1):
#         if tensor.core_map.tile_num == L2.CORE_NUM:
#             assert tensor.core_map.axis == -2
#             stride = [[L2.CORE_NUM, tensor.size*group//L2.DMA_UNITS//L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE//L2.DMA_UNITS, 1, 0 ,0]]
#         elif tensor.core_map.tile_num == 1:
#             assert tensor.core_map.axis == -2
#             assert tensor.core_map.tile_id_list[0] == 0
#             stride = None
#         else:
#             assert False
#         return stride

# class BarrierManager():

#     def __init__(self, registered_barriers = []) -> None:
#         self.available_inter_barriers: list = [i for i in range(16)]
#         self.available_inside_barriers: list = [i for i in range(16)]
#         for b in registered_barriers:
#             if b in self.available_inside_barriers:
#                 self.available_inside_barriers.remove(b)
#         self.inter_barriers: dict = {}
#         self.inside_barriers: dict = {}

#     def aloc_inter_barrier(self, user):
#         assert user not in self.inter_barriers.keys()
#         b = self.available_inter_barriers.pop(-1)
#         self.inter_barriers[user] = [b]
#         return [b]

#     def aloc_inside_barrier(self, user):
#         assert user not in self.inside_barriers.keys()
#         b = self.available_inside_barriers.pop(0)
#         self.inside_barriers[user] = [b]
#         return [b]

#     def inquire_inter_barrier(self, user):
#         assert user in self.inter_barriers.keys()
#         return self.inter_barriers[user]

#     def inquire_inside_barrier(self, user):
#         assert user in self.inside_barriers.keys()
#         return self.inside_barriers[user]
