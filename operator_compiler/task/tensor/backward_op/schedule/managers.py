from AGOPS.utility import L2


class L2BufferManager():

    def __init__(self, const_group_num=4) -> None:
        self.const_start_id = 0
        self.const_group_num = const_group_num
        self.tensor_in_start_id = const_group_num
        self.tensor_in_group_num = (L2.L2_GROUP_NUM - const_group_num) // 2
        self.tensor_out_start_id = const_group_num + self.tensor_in_group_num
        self.tensor_out_group_num = self.tensor_in_group_num

    def const_buffer_size(self):
        return self.const_group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM

    def tensor_buffer_size(self):
        return self.tensor_in_group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM

    def const_buffer_addr(self):
        return L2.L2_ADDR + self.const_start_id * L2.L2_GROUP_SIZE

    def tensor_in_buffer_addr(self):
        return L2.L2_ADDR + self.tensor_in_start_id * L2.L2_GROUP_SIZE

    def tensor_out_buffer_addr(self):
        return L2.L2_ADDR + self.tensor_out_start_id * L2.L2_GROUP_SIZE
