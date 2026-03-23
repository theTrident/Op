from typing import List
from AGOPS.utility import SHTensor, VectorAttrs, TernaryOp
from AGOPS.operator_compiler.kernel.vector.vv_kernel import VvKernel
from AGOPS.operator_compiler.kernel.vector.helper import L1Block, ConditionBypassInst, ParSel


class CastKernel(VvKernel):
    """
    Cast kernel for bf16/fp16 → fp32 type conversion.

    Uses condition bypass hardware path for efficient type-only conversion:
    - L1 Read → Condition(passthrough) → Math(bypass) → L1 Write
    - Skips ADD/MUL/COMP stages
    - Inherits VvKernel.alloc() for 4+4 bank allocation with ping-pong mode

    Supports dynamic shape through VvKernel infrastructure.
    """

    def __init__(self, name):
        super().__init__(name)
        self.pp_stride = 0

    def alloc(self):
        """
        Override alloc() to support configurable ping-pong mode.

        pp_mode = 8: Ping-pong mode with 4+4 bank allocation (layout=1024)
        pp_mode = 0 (default): Non-ping-pong mode with 8+8 bank allocation (layout=2048)

        For Cast operation (lightweight ConditionBypass), non-ping-pong mode may
        outperform ping-pong due to fewer iterations despite lack of Load/Store overlap.
        """
        pp_mode = self.attrs.get('pp_mode', 0)
        self.pp_stride = pp_mode

        if pp_mode == 0:
            # Non-ping-pong: 8+8 bank allocation, full 16 banks
            bank_num = 8
            lop_block = L1Block([i for i in range(bank_num)])
            res_block = L1Block([i + bank_num for i in range(bank_num)])

            t_in = self.tensor_in_list[0]
            if t_in.is_dynamic_shape():
                lop_block.length = t_in.get_tensor_num()
                lop_block.layout = TernaryOp(t_in.get_tensor_num(), bank_num * 256, "<")
            else:
                lop_block.length = t_in.num
                lop_block.layout = min(bank_num * 256, t_in.num)

            res_block.layout = lop_block.layout
            res_block.length = lop_block.length

            self.reg_table[self.tensor_in_list[0]] = lop_block
            self.reg_table[self.tensor_out_list[0]] = res_block
        else:
            # Ping-pong: 4+4 bank allocation (VvKernel default)
            super().alloc()

    def lowering(self, inst=None) -> list:
        """
        Complete lowering override to set condition_mode parameter.

        VvKernel.lowering() doesn't call cfg.set_parameter(), but Bypass requires
        ParSel.condition_mode parameter. Therefore we must fully override this method.

        Steps:
        1. Allocate L1 blocks
        2. Create ConditionBypassInst
        3. Set parameter (scalar=0.0, par_sel=condition_mode)
        4. Configure cfg pipeline: reg_table → run_mode → load → parameter → compute → store
        5. Handle dynamic shape (if needed)
        """
        # Step 1: Allocate L1 blocks
        self.alloc()

        # Step 2: Create instruction
        lop_block = self.reg_table[self.tensor_in_list[0]]
        res_block = self.reg_table[self.tensor_out_list[0]]
        bypass_inst = ConditionBypassInst(lop_block, res_block)
        bypass_inst.build()

        # Step 3: Build parameter (scalar=0.0, condition_mode)
        param = self.build_param(0.0, par_sel=ParSel.condition_mode)

        # Step 4: Configure cfg pipeline
        self.cfg.set_reg_table(self.reg_table)

        is_dynamic = 1 if self.tensor_in_list[0].is_dynamic_shape() else 0
        self.cfg.set_run_mode(pp=self.pp_stride, mdf_en=is_dynamic)

        self.cfg.load(0, self.tensor_in_list[0])
        self.cfg.set_parameter(param)
        self.cfg.compute(bypass_inst, True)
        self.cfg.store(self.tensor_out_list[0])

        # Step 5: Dynamic shape support
        if self.tensor_in_list[0].is_dynamic_shape():
            self.modify_info = self.cfg.modify_map
            if self.cfg.dynamic_inst_idx:
                op0_expr = self.cfg.change_layout_to_length(
                    self.reg_table[self.tensor_in_list[0]].layout)
                self.cfg.modify_map[VectorAttrs.inst_op0] = [
                    self.cfg.dynamic_inst_idx, op0_expr]

        return [self.cfg.cfg]
