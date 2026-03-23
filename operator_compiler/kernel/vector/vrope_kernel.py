from typing import List
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, MulInst, SubInst, AddInst
from AGOPS.utility import SHTensor


class VROPEKernel(VecKernel):

    def __init__(self, name):
        super().__init__(name)
        self.k_ = 8
        self.split_n = False

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        self.k_ = self.tensor_in_list[0].shape[-2]
        self.split_n = attrs['split_n'] if 'split_n' in attrs else False
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_shape)

            self.tensor_in_list[0] = tensors[0].clone(shape=(tensors[0].shape[1], self.prod(tensors[0].shape[2:])))
            self.tensor_in_list[1] = tensors[1].clone(shape=(tensors[1].shape[1], self.prod(tensors[1].shape[2:])))
            self.tensor_in_list[2] = tensors[2].clone(shape=(tensors[2].shape[1], self.prod(tensors[2].shape[2:])))
            self.tensor_out_list[0] = tensors[-1].clone(shape=(tensors[-1].shape[1], self.prod(tensors[-1].shape[2:])))

            self.core_id = self.tensor_in_list[0].core_map.tile_id_list
        else:
            self.core_id = [i for i in range(4)]
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            self.tensor_in_list[0] = tensors[0].clone(shape=(tensors[0].shape[1], self.prod(tensors[0].shape[2:])))
            self.tensor_in_list[1] = tensors[1].clone(shape=(tensors[1].shape[1], self.prod(tensors[1].shape[2:])))
            self.tensor_in_list[2] = tensors[2].clone(shape=(tensors[2].shape[1], self.prod(tensors[2].shape[2:])))
            self.tensor_out_list[0] = tensors[-1].clone(shape=(tensors[-1].shape[1], self.prod(tensors[-1].shape[2:])))

    def ck_len_sync(self):
        return 0

    def alloc(self):
        in1 = self.tensor_in_list[0]
        in2 = self.tensor_in_list[1]
        in3 = self.tensor_in_list[2]

        m = in1.shape[-2]
        n = in1.shape[-1]
        # the tile len of n.
        if self.k_ >= 8 or self.split_n:
            tile_n = 256
        elif self.k_ == 2:
            tile_n = 64
        else:
            tile_n = 32

        width = in1.ele_bytes
        o = self.tensor_out_list[0]
        strides = [[tile_n * width // 32, 2, n // tile_n, 1], [1, n * width // 32, tile_n * width // 32, 0]]
        # in1.strides = strides

        self.tensor_in_list[0].strides = strides
        self.tensor_out_list[0].strides = strides

        b_in1 = L1Block([0, 1], (2, tile_n), strides)
        b_in1.layout = (2, tile_n // 16)
        b_in1.length = n // tile_n * 2

        b_in2 = L1Block([2], (1, n))
        b_in2.layout = (1, tile_n // 16)
        b_in2.length = n // tile_n

        b_in3 = L1Block([3], (1, n))
        b_in3.length = b_in2.length
        b_in3.layout = b_in2.layout

        self.b_m1 = L1Block([4, 5], (2, tile_n))
        self.b_m1.layout = (2, tile_n // 16)
        self.b_m2 = L1Block([6, 7], (2, tile_n))
        self.b_m2.layout = self.b_m1.layout

        self.b_m1_a = L1Block([4], (1, tile_n))
        self.b_m1_a.layout = (1, tile_n // 16)
        self.b_m1_b = L1Block([5], (1, tile_n))
        self.b_m1_b.layout = self.b_m1_a.layout
        self.b_m2_a = L1Block([6], (1, tile_n))
        self.b_m2_a.layout = self.b_m1_a.layout
        self.b_m2_b = L1Block([7], (1, tile_n))
        self.b_m2_b.layout = self.b_m1_a.layout
        b_o = L1Block([8, 9], (2, tile_n), strides)
        b_o.length = b_in1.length
        b_o.layout = b_in1.layout

        self.b_o_a = L1Block([8], (1, tile_n))
        self.b_o_b = L1Block([9], (1, tile_n))

        self.reg_table[self.tensor_in_list[0]] = b_in1
        self.reg_table[self.tensor_in_list[1]] = b_in2
        self.reg_table[self.tensor_in_list[2]] = b_in3
        self.reg_table[self.tensor_out_list[0]] = b_o

    def lowering(self, backward=False) -> list:
        self.alloc()
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mn=1, mdf_en=0)
        in1 = self.tensor_in_list[0]
        in2 = self.tensor_in_list[1]
        in3 = self.tensor_in_list[2]

        self.cfg.load(0, in1)
        self.cfg.load(1, in2)
        self.cfg.load(2, in3)

        m1 = MulInst(self.reg_table[in1], self.reg_table[in2], self.b_m1)
        m1.n = True
        m2 = MulInst(self.reg_table[in1], self.reg_table[in3], self.b_m2)
        m2.n = True

        if self.k_ >= 8 or self.split_n:
            tile_n = 256
        elif self.k_ == 2:
            tile_n = 64
        else:
            tile_n = 32

        data_offset = tile_n * 4 // 64
        self.b_o_b.addr = self.b_o_a.addr + data_offset
        self.b_m1_b.addr = self.b_m1_a.addr + data_offset
        self.b_m2_b.addr = self.b_m2_a.addr + data_offset
        if backward:
            add = SubInst(self.b_m1_b, self.b_m2_a, self.b_o_b)
            sub = AddInst(self.b_m1_a, self.b_m2_b, self.b_o_a)
        else:
            add = AddInst(self.b_m1_b, self.b_m2_a, self.b_o_b)
            sub = SubInst(self.b_m1_a, self.b_m2_b, self.b_o_a)
        for id, inst in enumerate([m1, m2, add, sub]):
            inst.build()
            if inst == sub:
                self.cfg.compute(inst, True)
            else:
                self.cfg.compute(inst, False)

        self.cfg.store(self.tensor_out_list[0])
        self.modify_info = self.cfg.modify_map

        return [self.cfg.cfg]


class VROPEBackKernel(VROPEKernel):

    def lowering(self) -> list:
        return super().lowering(backward=True)
