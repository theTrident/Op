from abc import abstractmethod
from AGOPS.utility import L2, SHTensor, BufferType, SHType, bracket_expr


class MultiL2BufferManager():

    def __init__(self, k_group) -> None:
        self.tensor_read_groups = [0, 1, 2, 3]
        self.tensor_write_groups = [4, 5]
        self.vector_write_groups = [6, 7]
        self.k_group = k_group

    def gen_per_k_noc_tensor(self, tensor: SHTensor, idx: int, round: int):
        stride = self.gen_core_stride(tensor)
        addr_offset = self.gen_per_k_l2_addr_offset(tensor, round)
        addr = bracket_expr(self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE + addr_offset)
        return tensor.clone(addr=addr, loc=BufferType.NOC_L2, strides=stride, inter_addr_id=-1, addr_generator=None)

    def gen_per_k_ten_in_tensor(self, tensor: SHTensor, idx: int, round: int):
        stride = self.gen_core_stride(tensor)
        addr_offset = self.gen_per_k_l2_addr_offset(tensor, round)
        addr = bracket_expr(self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE + addr_offset)
        return tensor.clone(addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

    def gen_noc_tensor(self, tensor: SHTensor, idx: int):
        stride = self.gen_core_stride(tensor, self.k_group)
        addr = self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE
        shape = list(tensor.shape)
        shape[0] *= self.k_group
        return tensor.clone(shape=shape, addr=addr, loc=BufferType.NOC_L2, strides=stride, inter_addr_id=-self.k_group, addr_generator=None)

    def gen_ten_in_tensor(self, tensor: SHTensor, idx: int):
        stride = self.gen_core_stride(tensor, self.k_group)
        addr = self.tensor_read_groups[idx] * L2.L2_GROUP_SIZE
        shape = list(tensor.shape)
        shape[0] *= self.k_group
        return tensor.clone(shape=shape, addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

    # TODO checkout tensor size < buffer size
    def gen_ten_out_tensor(self, tensor: SHTensor, idx: int):
        addr = self.tensor_write_groups[idx] * L2.L2_GROUP_SIZE
        return tensor.clone(addr=addr, loc=BufferType.L2, strides=None, dtype=SHType.fp32, addr_generator=None)

    def gen_vec_out_tensor(self, tensor: SHTensor, idx: int):
        addr = self.vector_write_groups[idx] * L2.L2_GROUP_SIZE
        return tensor.clone(addr=addr, loc=BufferType.L2, strides=None, dtype=SHType.fp32, addr_generator=None)

    def gen_last_vec_out_tensor(self, tensor: SHTensor):
        addr = self.vector_write_groups[-1] * L2.L2_GROUP_SIZE
        return tensor.clone(addr=addr, loc=BufferType.L2, strides=None, addr_generator=None)

    def gen_store_buffer_tensor(self, tensor: SHTensor):
        addr = self.vector_write_groups[-1] * L2.L2_GROUP_SIZE
        stride = self.gen_core_stride(tensor, self.k_group)
        return tensor.clone(addr=addr, loc=BufferType.L2, strides=stride, addr_generator=None)

    @abstractmethod
    def gen_core_stride(self, tensor, group):
        pass

    @abstractmethod
    def gen_per_k_l2_addr_offset(self, tensor, round):
        pass


class BarrierManager():

    def __init__(self, registered_barriers=[]) -> None:
        self.available_inter_barriers: list = [i for i in range(13)]
        self.available_inside_barriers: list = [i for i in range(16)]
        for b in registered_barriers:
            if b in self.available_inside_barriers:
                self.available_inside_barriers.remove(b)
        self.inter_barriers: dict = {}
        self.inside_barriers: dict = {}

    def aloc_inter_barrier(self, user):
        assert user not in self.inter_barriers.keys()
        b = self.available_inter_barriers.pop(-1)
        self.inter_barriers[user] = [b]
        return [b]

    def aloc_inside_barrier(self, user):
        assert user not in self.inside_barriers.keys()
        b = self.available_inside_barriers.pop(0)
        self.inside_barriers[user] = [b]
        return [b]

    def inquire_inter_barrier(self, user):
        assert user in self.inter_barriers.keys(), f"user:{user}"
        return self.inter_barriers[user]

    def inquire_inside_barrier(self, user):
        assert user in self.inside_barriers.keys()
        return self.inside_barriers[user]

    def get_inside_barrier(self, user):
        if user not in self.inside_barriers.keys():
            return self.aloc_inside_barrier(user)
        else:
            return self.inquire_inside_barrier(user)

    def get_inter_barrier(self, user):
        if user not in self.inter_barriers.keys():
            return self.aloc_inter_barrier(user)
        else:
            return self.inquire_inter_barrier(user)

    def free_inter_barrier(self, barriers):
        assert barriers in self.inter_barriers.values()
        for k, v in self.inter_barriers.items():
            if v == barriers:
                del self.inter_barriers[k]
                break
        self.available_inter_barriers = barriers + self.available_inter_barriers
