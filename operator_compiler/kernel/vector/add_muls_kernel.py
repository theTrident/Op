from typing import List
from AGOPS.utility import SHTensor, VectorAttrs, TernaryOp
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ParSel, MulsInst, AddInst


class AddMulsKernel(VecKernel):

    def __init__(self, name: str):
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            tensors = [*self.tensor_in_list, *self.tensor_out_list]
            for i, t in enumerate(tensors):
                core_map = t.core_map
                if core_map:
                    _shape = list(t.shape)
                    _shape[t.core_map.axis] = _shape[t.core_map.axis] // core_map.tile_num
                    tensors[i] = t.clone(t.name, shape=_shape)
            self.tensor_in_list[0] = tensors[0]
            self.tensor_in_list[1] = tensors[1]
            self.tensor_out_list[0] = tensors[-1]
            self.core_id  = self.tensor_in_list[0].core_map.tile_id_list
        else:
            self.core_id = [i for i in range(4)]

    def ck_len_sync(self):
        return 0
    
    def alloc(self, tensors):
        bank_num = 4
        in0_block = L1Block([i for i in range(bank_num)])
        in1_block = L1Block([i + bank_num for i in range(bank_num)])
        add_block = L1Block([i + 2 * bank_num for i in range(bank_num)])
        muls_block = L1Block([i + 3 * bank_num for i in range(bank_num)])

        self.reg_table[tensors[0]] = in0_block
        self.reg_table[tensors[1]] = in1_block
        self.reg_table[tensors[3]] = add_block
        self.reg_table[tensors[-1]] = muls_block

        if self.tensor_in_list[0].is_dynamic_shape():
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.get_tensor_num()
                    self.reg_table[t].layout = TernaryOp(t.get_tensor_num(), bank_num * 256, '<')
        else:
            for t in tensors:
                if t.scalar is None:
                    self.reg_table[t].length = t.num
                    self.reg_table[t].layout = min(bank_num * 256, t.num)

    def lowering(self) -> list:
        tensor_list = self.get_all_tensor(1)
        self.alloc(tensor_list)
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode(mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])

        add_inst = AddInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[3]])
        add_inst.build()
        self.cfg.compute(add_inst, False)

        param = self.build_param(tensor_list[2].scalar, ParSel.mul_par)
        self.cfg.set_parameter(param)
        muls_inst = MulsInst(self.reg_table[tensor_list[3]], self.reg_table[tensor_list[-1]])
        muls_inst.build()
        self.cfg.compute(muls_inst, True)

        self.cfg.store(tensor_list[-1])

        if tensor_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]
        return [self.cfg.cfg]
   
 


    # def alloc(self, tensors: List[SHTensor]):
    #     '''op0, op1, op2, res'''
    #     bank_addr_per_block = [0, 4, 8, 12]
    #     bank_num_per_block = [4, 4, 4, 4]
    #     m, n = tensors[0].shape
    #     if 16 * n >= 4 * 256:
    #         n_ = 64
    #         m_ = 16
    #         m_times = (m + (m_ - 1)) // m_
    #         blocks = []
    #         for i, t in enumerate(tensors):
    #             block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
    #             self.reg_table[t] = block
    #             block.layout = (m_, n_ // 16)
    #             block.length = (int(np.ceil(m / 16)) * 16) * ((n + (n_ - 1)) // n_)
    #             blocks.append(block)
    #         # set input and output strides.
    #         _width = self.tensor_in_list[0].ele_bytes
    #         _o_width = self.tensor_out_list[0].ele_bytes
    #         input_strides = [[n_ * _width // 32, m_, (n + (n_ - 1)) // n_, m_times], [1, n * _width // 32, n_ * _width // 32, m_ * n * _width // 32]]
    #         output_strides = [[n_ * _o_width // 32, m_, (n + (n_ - 1)) // n_, m_times],
    #                           [1, n * _o_width // 32, n_ * _o_width // 32, m_ * n * _o_width // 32]]
    #         tensors[0] = tensors[0].clone(strides=input_strides)
    #         tensors[1] = tensors[1].clone(strides=input_strides)
    #         tensors[-1] = tensors[-1].clone(strides=output_strides)
    #         self.reg_table[tensors[0]] = blocks[0]
    #         self.reg_table[tensors[1]] = blocks[1]
    #         self.reg_table[tensors[-1]] = blocks[-1]
    #     else:
    #         for i, t in enumerate(tensors):
    #             block = L1Block([j + bank_addr_per_block[i] for j in range(bank_num_per_block[i])])
    #             self.reg_table[t] = block
    #             m, n = t.shape
    #             if n == 1:
    #                 block.layout = (1, 1)
    #                 block.length = int(np.ceil(m / 16))
    #             else:
    #                 block.layout = (16, t.shape[-1] // 16)
    #                 if m < 16:
    #                     block.length = 16
    #                 else:
    #                     block.length = m



    # def lowering(self) -> list:
    #     tensor_list = self.get_all_tensor(1)
    #     self.alloc(tensor_list)
    #     self.cfg.set_reg_table(self.reg_table)
    #     self.cfg.set_run_mode(mn=1, mdf_en=1 if self.tensor_in_list[0].is_dynamic_shape() else 0)
    #     self.cfg.load(0, tensor_list[0])
    #     self.cfg.load(1, tensor_list[1])

    #     add_inst = AddInst(self.reg_table[tensor_list[0]], self.reg_table[tensor_list[1]], self.reg_table[tensor_list[2]])
    #     add_inst.build()
    #     add_inst.wait_return = 1

    #     param = self.build_param(self.tensor_in_list[2].scalar, ParSel.mul_par)
    #     self.cfg.set_parameter(param)
    #     muls_inst = MulsInst(self.reg_table[tensor_list[2]], self.reg_table[tensor_list[3]])
    #     muls_inst.build()
    #     muls_inst.wait_return = 1

    #     for inst in [add_inst, muls_inst]:
    #         last_en = True if inst == muls_inst else False
    #         self.cfg.compute(inst, last_en)

    #     self.cfg.store(tensor_list[3])

    #     self.modify_info = self.cfg.modify_map

    #     if self.cfg.dynamic_inst_idx:
    #         op0_expr = self.cfg.change_layout_to_length(self.reg_table[tensor_list[2]].layout)

    #         self.cfg.modify_map[VectorAttrs.inst_op0] = [self.cfg.dynamic_inst_idx, op0_expr]

    #     return [self.cfg.cfg]
