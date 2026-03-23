from typing import List
import numpy as np

from AGOPS.utility import Var, SHTensor, EngineName, ParallelDataMap, BufferType

from AGOPS.operator_compiler.task.vector.vector_task import VecTask


class VVVTaskOld(VecTask):

    def schedule(self):
        self.shape_simplify()
        self.lower()

    def clone_tensor_to_l2(self, tensor: SHTensor):
        return tensor.clone()

    def shape_simplify(self):
        ...
        l_shape = self.context.operands[0].shape
        r_shape = self.context.operands[1].shape

        l_shape, r_shape = self.shape_align(l_shape, r_shape)
        if self.is_broadcast(l_shape, r_shape):
            l_shape, r_shape = self.vertical_merger(l_shape, r_shape)
            l_shape, r_shape = self.horizontal_merger(l_shape, r_shape)
            r_shape, l_shape = self.horizontal_merger(r_shape, l_shape)
            if len(l_shape) == len(r_shape) == 1:
                l_shape = [1, l_shape[0]]
                r_shape = [1, 1]

            self.context.operands[0].shape = l_shape
            self.context.operands[1].shape = r_shape
            self.context.result[0].shape = [max(l_shape[i], r_shape[i]) for i in range(len(l_shape))]
        else:
            runtime_shape = (np.prod(l_shape[:-1]), l_shape[-1])
            self.context.operands[0].shape = runtime_shape
            self.context.operands[1].shape = runtime_shape
            self.context.result[0].shape = runtime_shape

    def lower(self):
        ...

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                assert t.shape[t.tile_map.axis] == t.tile_map.tile_num, '[Task][add]-nonsupport tile num != axis.'
                new_shape = t.shape
                new_shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num
                t.reshape(tuple(new_shape))
                # t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def get_global_var_list(self) -> List[Var]:
        return [self.tensor_in_list[0].shape[2], self.tensor_in_list[0].addr, self.tensor_in_list[1].addr, self.tensor_out_list[0].addr]

    def load_global_var(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)

    def set_addr_generator(self, len_0, str_0):
        gen_1 = self._set_addr_generator(EngineName.rdma, 0, self.tensor_in_list[0].addr, len_0, str_0)
        gen_2 = self._set_addr_generator(EngineName.rdma, 1, self.tensor_in_list[1].addr, len_0, str_0)
        gen_3 = self._set_addr_generator(EngineName.wdma, 0, self.tensor_out_list[0].addr, len_0, str_0)

        return gen_1, gen_2, gen_3

    def alloc_l2(self, name, alloc_num, l2_size, tensor: SHTensor, addr, core_num=4):
        core_map = ParallelDataMap(-1, 4, [i for i in range(4)])
        return tensor.clone(name,
                            shape=(1, alloc_num * core_num),
                            addr=addr,
                            loc=BufferType.L2,
                            core_map=core_map,
                            strides=self.get_stride_4_core(l2_size))

    @staticmethod
    def is_broadcast(shape_1, shape_2):
        return shape_1 == shape_2

    @staticmethod
    def shape_align(l_shape, r_shape):
        """
            Make both shapes the same length
        """
        if not isinstance(l_shape, list):
            l_shape = list(l_shape)

        if not isinstance(r_shape, list):
            r_shape = list(r_shape)

        l_len = len(l_shape)
        r_len = len(r_shape)
        # Make both shapes the same length.
        if l_len != r_len:
            small_shape = l_shape if l_len < r_len else r_shape
            placeholder_shape = [1 for i in range(max(l_len, r_len) - len(small_shape))]
            small_shape = placeholder_shape + small_shape
            if l_len < r_len:
                l_shape = small_shape
            else:
                r_shape = small_shape
        return l_shape, r_shape

    @staticmethod
    def vertical_merger(l_shape, r_shape):
        # vertical merger
        # [4, 16, 16, 256, 16]  ---> [4, 16, 4096, 16]
        # [1, 1,  16, 256, 1 ]       [1, 1,  4096, 1 ]
        cursor_a = 0
        cursor_b = 0
        merge_l_shape = []
        merge_r_shape = []
        while cursor_a != len(l_shape):
            if l_shape[cursor_a] != r_shape[cursor_a]:
                merge_l_shape.append(l_shape[cursor_a])
                merge_r_shape.append(r_shape[cursor_a])
                cursor_a += 1
                cursor_b = cursor_a
                continue

            while cursor_b != len(l_shape):
                cursor_b += 1
                if cursor_b == len(l_shape):
                    merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                    merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                    cursor_a = cursor_b
                    break

                if l_shape[cursor_b] == r_shape[cursor_b]:
                    continue

                if l_shape[cursor_b] != r_shape[cursor_b]:
                    merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                    merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                    cursor_a = cursor_b
                    break

        return merge_l_shape, merge_r_shape

    @staticmethod
    def horizontal_merger(l_shape, r_shape):
        """
            merge the consecutive 1 in shape.
            eg:
                horizontal merger
                [4, 16, 4096, 16]  ---> [64, 4096, 16]
                [1, 1,  4096, 1 ]       [1,  4096,  1]
        """

        if len(l_shape) == 1:
            return l_shape, r_shape

        cursor_a = 0
        cursor_b = 0
        l_shape.append(-1)
        r_shape.append(-1)
        merge_l_shape = []
        merge_r_shape = []

        while l_shape[cursor_a] != -1:
            if l_shape[cursor_a] == 1:
                while l_shape[cursor_b] != -1:
                    cursor_b += 1
                    if [cursor_b] == -1:
                        break

                    if l_shape[cursor_b] == 1:
                        continue
                    else:
                        merge_l_shape.append(np.prod(l_shape[cursor_a:cursor_b]))
                        merge_r_shape.append(np.prod(r_shape[cursor_a:cursor_b]))
                        cursor_a = cursor_b
                        break

                continue
            merge_l_shape.append(l_shape[cursor_a])
            merge_r_shape.append(r_shape[cursor_a])
            cursor_a += 1
            cursor_b = cursor_a
