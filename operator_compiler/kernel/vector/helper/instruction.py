from AGOPS.utility import BracketExpr, Expr


class AddMode(object):
    bypass = 0
    add = 1
    sub = 2
    rev_add = 3  # -A + b
    adds = 4
    subs = 5
    reduce_m = 6
    reduce = 7


class MulMode(object):
    bypass = 0
    mul = 1
    muls = 2
    reduce_m = 3


class CompMode(object):
    bypass = 0
    max = 1
    min = 2
    maxs = 3
    mins = 4
    reduce_max = 5
    veq = 6
    vne = 7
    vlt = 8
    vle = 9
    vgt = 10
    vge = 11
    reduce_min = 13


class MathMode(object):
    bypass = 0
    inv = 1
    abs = 2
    exp = 3
    ln = 4
    rec = 5
    rsqrt = 6
    top = 7


class OpMode(object):
    parameter = 0
    add_mul_compare = 1
    compare_mul_add = 2
    condition = 3


class OpLength(object):
    no_op1 = 0
    mn = 1
    n = 2
    m1 = 3
    scalar = 4
    no_op1_op0_m1 = 5
    m1_close_packed = 6
    op0_1n_op1_m1_close_packed = 7


class ParSel(object):
    add_par = 0
    mul_par = 1
    comp_par = 2
    condition_y = 3
    reduce_times = 4
    reduce_length = 5
    top_k = 6
    mn_tail = 7
    condition_mode = 8


class Parameter(object):

    def __init__(self):
        self.value = 0
        self.from_l1 = 0
        self.l1_addr = 0
        self.par_sel = 0
        self.l1_sel = 0
        self.not_nop = 1


class Instruction(object):

    def __init__(self):
        self.last_en = 0
        self.wait_return = 1
        self.op0_rely_load = 0
        self.reduce_combine = False
        self.math_mode = MathMode.bypass
        self.ret_addr = 0
        self.op0_length = 0
        self.op0_addr = 0
        self.op1_addr = 0
        self.opsel_addr = 0
        self.mul_mode = MulMode.bypass
        self.comp_mode = CompMode.bypass
        self.opsel_length = OpLength.no_op1
        self.add_mode = AddMode.bypass
        self.op1_length_sel = OpLength.no_op1
        self.op_code = OpMode.add_mul_compare
        self.softmax_pipe = 0

    def convert_op0_length(self, op0_length):
        if isinstance(op0_length, tuple):
            if isinstance(op0_length[0], int) and isinstance(op0_length[1], int):
                return op0_length[0] * 2**8 + op0_length[1]
            else:  # dynamic
                return (op0_length[0] << 8) + op0_length[1]
        else:
            return op0_length


class VVVInst(Instruction):

    def __init__(self, lop, rop, res):
        super().__init__()
        self.lop = lop
        self.rop = rop
        self.res = res
        self.m1_closed = False
        self.n = False

    def build(self):
        self.op0_addr = self.lop.addr
        self.op1_addr = self.rop.addr
        self.ret_addr = self.res.addr

        self.op0_length = self.lop.layout
        if isinstance(self.op0_length, tuple):
            if not isinstance(self.op0_length[0], Expr) and not isinstance(self.op0_length[1], Expr):  # static
                self.op0_length = self.op0_length[0] * 2**8 + self.op0_length[1]
            else:  # dynamic
                self.op0_length = BracketExpr(BracketExpr(BracketExpr(self.op0_length[0]) << 8) + self.op0_length[1])
        # TODO support broadcast.
        if isinstance(self.lop.layout, tuple):
            if self.m1_closed:
                self.op1_length_sel = OpLength.m1_close_packed
            elif self.n:
                self.op1_length_sel = OpLength.n
            else:
                self.op1_length_sel = OpLength.mn

        else:
            if self.m1_closed:
                self.op1_length_sel = OpLength.m1_close_packed
            elif self.n:
                self.op1_length_sel = OpLength.n
            else:
                self.op1_length_sel = OpLength.mn

        # self.op1_length_sel = OpLength.mn

    def __add__(self, other):
        if isinstance(other, ExpInst):
            other.build()
            self.math_mode = other.math_mode
            self.res = other.res
            return self
        elif isinstance(other, ReduceSumInst):
            other.build()
            self.op_code = OpMode.compare_mul_add
            self.add_mode = other.add_mode
            self.res = other.res
            return self
        elif isinstance(other, MulInst):
            other.build()
            self.op_code = OpMode.add_mul_compare
            self.mul_mode = other.mul_mode
            self.res = other.res
        elif isinstance(other, AddInst):
            other.build()
            self.op_code = OpMode.compare_mul_add
            self.add_mode = other.add_mode
            self.res = other.res
            return self
        else:
            raise NotImplemented


class VSInst(Instruction):

    def __init__(self, lop, res):
        super().__init__()
        self.lop = lop
        self.rop = None
        self.res = res

    def __add__(self, other):
        if isinstance(other, VVVInst):
            if isinstance(self, MulsInst):
                assert isinstance(other, AddInst), 'Muls only fuse vvv inst with add inst '
                other.build()
                self.add_mode = other.add_mode
                self.res = other.res
                self.rop = other.rop
                self.op1_length_sel = OpLength.mn
                self.op_code = OpMode.compare_mul_add
            elif isinstance(other, MulInst):
                other.build()
                self.mul_mode = other.mul_mode
                self.op_code = OpMode.add_mul_compare
                self.rop = other.rop
                self.res = other.res
                self.op1_length_sel = other.op1_length_sel
            else:
                raise NotImplementedError
            return self
        elif isinstance(other, VSInst):
            if isinstance(other, MulsInst):
                other.build()
                self.mul_mode = other.mul_mode
                self.op_code = OpMode.add_mul_compare
                self.res = other.res
            elif isinstance(other, AddsInst):
                other.build()
                self.add_mode = other.add_mode
                self.op_code = OpMode.compare_mul_add
                self.res = other.res
            return self
        elif isinstance(other, VVInst):
            other.build()
            self.math_mode = other.math_mode
            self.res = other.res
            return self
        else:
            raise NotImplementedError

    def build(self):
        self.op0_addr = self.lop.addr
        if self.rop is not None:
            self.op1_addr = self.rop.addr
        self.ret_addr = self.res.addr

        self.op0_length = self.lop.layout
        if isinstance(self.op0_length, tuple):
            if isinstance(self.op0_length[0], int) and isinstance(self.op0_length[1], int):  # static
                self.op0_length = self.op0_length[0] * 2**8 + self.op0_length[1]
            else:
                self.op0_length = self.convert_op0_length(self.op0_length)


class VVInst(Instruction):

    def __init__(self, lop, res):
        super().__init__()
        self.lop = lop
        self.res = res

    def build(self):
        self.op0_addr = self.lop.addr
        self.ret_addr = self.res.addr
        self.op0_length = self.convert_op0_length(self.lop.layout)


class ReduceInst(Instruction):

    def __init__(self, lop, res):
        super().__init__()
        self.lop = lop
        self.res = res
        self.reduce_m = False

    def build(self, reduce_combine=1):
        self.op0_addr = self.lop.addr
        self.op0_length = self.lop.layout
        # mn mode need change mn value to op0_length when dynamic.
        if isinstance(self.op0_length, tuple):
            if isinstance(self.op0_length[0], int) and isinstance(self.op0_length[1], int):  # static
                self.op0_length = self.op0_length[0] * 2**8 + self.op0_length[1]
            else:  # dynamic
                self.op0_length = (self.op0_length[0] << 8) + self.op0_length[1]

        self.ret_addr = self.res.addr
        self.reduce_combine = reduce_combine


class AddInst(VVVInst):

    def build(self):
        super().build()
        self.add_mode = AddMode.add


class SubInst(VVVInst):

    def build(self):
        super().build()
        self.add_mode = AddMode.sub


class MulInst(VVVInst):

    def build(self):
        super().build()
        self.mul_mode = MulMode.mul


class DivInst(VVVInst):

    def build(self):
        super().build()
        self.add_mode = AddMode.add


class MulsInst(VSInst):

    def build(self):
        super().build()
        self.mul_mode = MulMode.muls


class AddsInst(VSInst):

    def build(self):
        super().build()
        self.add_mode = AddMode.adds


class MaxsInst(VSInst):

    def build(self):
        super().build()
        self.comp_mode = CompMode.maxs


class MinsInst(VSInst):

    def build(self):
        super().build()
        self.comp_mode = CompMode.mins


class SubsInst(VSInst):

    def build(self):
        super().build()
        self.add_mode = AddMode.subs


class ConditionBypassInst(VSInst):
    """
    Condition bypass instruction for Cast operation (fp32 -> fp32).
    Uses op_code=OpMode.condition with par_sel=ParSel.condition_mode (value 8).

    Hardware behavior:
    - Activates shorter data path: L1 Read -> Condition(passthrough) -> Math(bypass) -> L1 Write
    - Skips ADD/MUL/COMP stages for optimal performance
    - condition_mode=0 (scalar=0.0) disables all condition-specific logic (pure passthrough)

    Note: This instruction should not be fused with other instructions.
    """

    def build(self):
        super().build()
        # Set op_code to condition mode (value 3) for shorter hardware path
        self.op_code = OpMode.condition
        # All stages in bypass mode
        self.add_mode = AddMode.bypass
        self.mul_mode = MulMode.bypass
        self.comp_mode = CompMode.bypass
        self.math_mode = MathMode.bypass


class MaxInst(VVVInst):

    def build(self):
        super().build()
        self.comp_mode = CompMode.max


class ExpInst(VVInst):

    def build(self):
        super().build()
        self.math_mode = MathMode.exp


class TopInst(VVInst):

    def build(self):
        super().build()
        self.math_mode = MathMode.top


class RsqrtInst(VVInst):

    def build(self):
        super().build()
        self.math_mode = MathMode.rsqrt


class LnInst(VVInst):

    def build(self):
        super().build()
        self.math_mode = MathMode.ln


class RecInst(VVInst):

    def build(self):
        super().build()
        self.math_mode = MathMode.rec


class ReduceSumInst(ReduceInst):

    def build(self, reduce_combine=1):
        super().build(reduce_combine)
        if self.reduce_m:
            self.add_mode = AddMode.reduce_m
        else:
            self.add_mode = AddMode.reduce

    def enable_reduce_m(self):
        self.reduce_m = True

    def __add__(self, other):
        if isinstance(other, MulInst):
            self.mul_mode = other.mul_mode
            self.op_code = OpMode.add_mul_compare
            self.res = other.res
            return self
        elif isinstance(other, RecInst):
            other.build()
            self.math_mode = other.math_mode
            self.res = other.res
            return self
        else:
            raise NotImplementedError


class ReduceMulInst(ReduceInst):

    def build(self, reduce_combine=1):
        super().build(reduce_combine)
        if self.reduce_m:
            self.mul_mode = MulMode.reduce_m
        else:
            assert "ReduceMulInst not supported !!!"

    def enable_reduce_m(self):
        self.reduce_m = True


class ReduceMaxInst(ReduceInst):

    def build(self, reduce_combine=1):
        super().build(reduce_combine)
        self.comp_mode = CompMode.reduce_max


class VgtInst(VSInst):
    """Vector greater-than compare with scalar: comp_mode=vgt.
    Produces a boolean mask where op0 > scalar_parameter.
    """

    def build(self):
        super().build()
        self.comp_mode = CompMode.vgt


class ConditionSelectInst(Instruction):
    """Condition/Where select instruction (OpMode.condition).
    Selects op0 where opsel mask is true, else condition_y parameter value.
    opsel: L1 address of boolean mask (from compare instruction).
    op0: L1 address of true-branch values.
    ret: L1 address of output.
    """

    def __init__(self, opsel_block, op0_block, res_block):
        super().__init__()
        self.opsel_block = opsel_block
        self.op0_block = op0_block
        self.res_block = res_block
        self.op_code = OpMode.condition

    def build(self):
        self.opsel_addr = self.opsel_block.addr
        self.op0_addr = self.op0_block.addr
        self.ret_addr = self.res_block.addr
        self.op0_length = self.op0_block.layout
        if isinstance(self.op0_length, tuple):
            if isinstance(self.op0_length[0], int) and isinstance(self.op0_length[1], int):
                self.op0_length = self.op0_length[0] * 2**8 + self.op0_length[1]
            else:
                self.op0_length = BracketExpr(BracketExpr(BracketExpr(self.op0_length[0]) << 8) + self.op0_length[1])
        self.opsel_length = OpLength.mn
