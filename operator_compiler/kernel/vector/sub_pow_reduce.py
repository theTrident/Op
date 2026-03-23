from typing import List
from AGOPS.utility import SHTensor
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, SubsInst, MulInst, ReduceSumInst, Parameter, ParSel
from AGOPS.operator_compiler.kernel.vector.vector_kernel import VecKernel


class SubPowReduce(VecKernel):

    def __init__(self, name) -> None:
        super().__init__(name)

    def construct(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict = {}):
        super().construct(tensor_in_list, tensor_out_list, attrs)
        if self.tensor_in_list[0].core_map:
            self.tensor_in_list[0] = self.split_core_axis(self.tensor_in_list[0])
            self.tensor_out_list[0] = self.split_core_axis(self.tensor_out_list[0])
            self.set_core_id()
        else:
            self.set_core_id()

    def ck_len_sync(self):
        return 0

    # TODO: support dynamic shape
    def alloc(self, tensors: List[SHTensor]):
        input_shape = self.tensor_in_list[0].shape
        lop_block = L1Block([i for i in range(7)])
        rop_block = L1Block([i + 7 for i in range(7)])
        scalar_block = L1Block([14])
        res_block = L1Block([15])

        lop_block.length = input_shape[-1]
        lop_block.layout = min(7 * 256, input_shape[-1])

        rop_block.length = lop_block.length
        rop_block.layout = lop_block.layout

        scalar_block.length = 1
        scalar_block.layout = 1

        res_block.length = 1
        res_block.layout = 1

        self.reg_table[tensors[0]] = lop_block
        self.reg_table[tensors[1]] = scalar_block
        self.reg_table[tensors[2]] = rop_block
        self.reg_table[tensors[3]] = res_block

    def lowering(self) -> list:
        self.cfg.set_reg_table(self.reg_table)
        self.cfg.set_run_mode()
        tensors = self.get_all_tensor(1)
        self.alloc(tensors)
        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.load(1, self.tensor_in_list[1])

        _param = Parameter()
        _param.from_l1 = True
        _param.par_sel = ParSel.add_par
        _param.l1_addr = self.reg_table[tensors[1]].addr
        _param.value = 0
        self.cfg.set_parameter(_param)

        sub_inst = SubsInst(self.reg_table[tensors[0]], self.reg_table[tensors[2]])
        sub_inst.build()
        self.cfg.compute(sub_inst)

        _param = Parameter()
        _param.par_sel = ParSel.reduce_length
        _param.value = (1 << 16) + (self.tensor_in_list[0].shape[-1] + 31) // 32
        self.cfg.set_parameter(_param)

        mul_inst = MulInst(self.reg_table[tensors[2]], self.reg_table[tensors[2]], self.reg_table[tensors[3]])
        reduce_inst = ReduceSumInst(self.reg_table[tensors[1]], self.reg_table[tensors[-1]])
        mul_reduce_inst = mul_inst + reduce_inst
        mul_reduce_inst.build()

        self.cfg.compute(mul_reduce_inst, True)
        self.cfg.store(self.tensor_out_list[0], store_at_last_tilling=1)
        self.modify_info = self.cfg.modify_map

        return [self.cfg.cfg]
