from AGOPS.utility.hardware_info import Region2ScalarOffset
import math, os, re


class Stmt(object):

    def __init__(self, var, value):
        self.var = var
        self.value = value

    def __str__(self):
        return str(self.var) + ' = ' + str(self.value)


class InitStmt(Stmt):

    def __init__(self, var, value):
        super().__init__(var, value)

    def __str__(self):
        return str(self.var.dtype) + ' ' + str(self.var) + ' ' + str(self.value)


class Expr(object):

    def __init__(self, lop, rop, op):
        self.lop = lop
        self.rop = rop
        self.op = op

    def __pos__(self):
        return self

    def __add__(self, other):
        return BracketExpr(Expr(self, other, '+'))

    def __radd__(self, other):
        return BracketExpr(Expr(other, self, '+'))

    def __sub__(self, other):
        return BracketExpr(Expr(self, other, '-'))

    def __rsub__(self, other):
        return BracketExpr(Expr(other, self, '-'))

    def __mul__(self, other):
        return BracketExpr(Expr(self, other, '*'))

    def __rmul__(self, other):
        return BracketExpr(Expr(other, self, '*'))

    def __imul__(self, other):
        return BracketExpr(Expr(self, other, '*'))

    def __truediv__(self, other):
        return BracketExpr(Expr(self, other, '/'))

    def __rtruediv__(self, other):
        return BracketExpr(Expr(other, self, '/'))

    def __floordiv__(self, other):
        return BracketExpr(Expr(self, other, '/'))

    def __rfloordiv__(self, other):
        return BracketExpr(Expr(other, self, '/'))

    def __mod__(self, other):
        return BracketExpr(Expr(self, other, '%'))

    def __rmod__(self, other):
        return BracketExpr(Expr(other, self, '%'))

    def __pow__(self, other):
        return BracketExpr(Expr(self, other, '**'))

    def __rpow__(self, other):
        return BracketExpr(Expr(other, self, '**'))

    def __lshift__(self, other):
        return BracketExpr(Expr(self, other, '<<'))

    def __rshift__(self, other):
        return BracketExpr(Expr(self, other, '>>'))

    def __eq__(self, other):
        return BracketExpr(Expr(self, other, '=='))

    def __ne__(self, other):
        return BracketExpr(Expr(self, other, '!='))

    def __lt__(self, other):
        return BracketExpr(Expr(self, other, '<'))

    def __le__(self, other):
        return BracketExpr(Expr(self, other, '<='))

    def __gt__(self, other):
        return BracketExpr(Expr(self, other, '>'))

    def __ge__(self, other):
        return BracketExpr(Expr(self, other, '>='))

    def __is__(self, other):
        return BracketExpr(Expr(self, other, '=='))

    def __is_not__(self, other):
        return BracketExpr(Expr(self, other, '!='))

    def __and__(self, other):
        return BracketExpr(Expr(self, other, '&'))

    def __rand__(self, other):
        return BracketExpr(Expr(other, self, '&'))

    def __xor__(self, other):
        return BracketExpr(Expr(self, other, '^'))

    def __rxor__(self, other):
        return BracketExpr(Expr(other, self, '^'))

    def __or__(self, other):
        return BracketExpr(Expr(self, other, '|'))

    def __ror__(self, other):
        return BracketExpr(Expr(other, self, '|'))

    def __neg__(self):
        return BracketExpr(Expr('', self, "-"))

    def __str__(self):
        return str(self.lop) + ' ' + self.op + ' ' + str(self.rop)

    def __contains__(self, other):
        if isinstance(other, Array) or isinstance(other, Var):
            return self.label == other.label
        else:
            return super().__eq__(other)

    def evaluate(self, var_dict):
        string_expr = str(self)
        string_expr = re.sub(r'\[.*?\]', '', string_expr)
        string_expr = string_expr.replace("/", "//")
        var_dict = dict(sorted(var_dict.items(), key=lambda x: len(x[0]), reverse=True))
        for var_label in var_dict.keys():
            if var_label in string_expr:
                string_expr = string_expr.replace(var_label, str(var_dict[var_label]))
        final_res = eval(string_expr)
        return int(final_res)


class BracketExpr(Expr):

    def __init__(self, expr: Expr):
        if type(expr) is BracketExpr:
            self.expr_list = expr.expr_list
        else:
            self.expr_list = expr

    def __str__(self):
        return '( ' + str(self.expr_list) + ' )'

    def __repr__(self):
        return "{:}({:})".format(type(self).__name__, self.expr_list)


class RegBracketExpr(Expr):

    def __init__(self, expr: Expr, reg_region="l2", reg_type='reg32'):
        self.expr_list = expr
        self.reg_region = reg_region
        self.reg_type = reg_type

    def __str__(self):
        if self.reg_region in Region2ScalarOffset:
            if isinstance(self.expr_list, int):
                return f'{self.reg_type}(' + hex(self.expr_list) + f' + {Region2ScalarOffset[self.reg_region]})'
            else:
                return f'{self.reg_type}(' + str(self.expr_list) + f' + {Region2ScalarOffset[self.reg_region]})'
        elif self.reg_region == "l2":
            if isinstance(self.expr_list, int):
                return f'{self.reg_type}(' + hex(self.expr_list + 0xf0400000) + ')'
            else:
                return f'{self.reg_type}(' + str(self.expr_list) + ' + 0xf0400000)'
        else:
            assert False, print(self.reg_region)

    def __repr__(self):
        return "{:}({:})".format(type(self).__name__, self.expr_list)


class Array(Expr):

    def __init__(self, label, dtype=None, size=None, addr_index=None, addr_region="offline", iter=None):
        super().__init__(self, None, '')
        self.label = label
        self.dtype = dtype
        self.size = size
        self.addr_index = addr_index
        self.addr_region = addr_region
        self.iter = iter

    def __getitem__(self, iter):
        self.iter = iter
        return self

    def __str__(self):
        return self.label + '[' + str(self.iter) + ']'\

    def __repr__(self):
        return "{:}({:})".format(type(self).__name__, self.label)

    def __hash__(self) -> int:
        return hash((self.label, self.dtype))


def bracket_expr(arg):
    if isinstance(arg, Expr):
        return BracketExpr(arg)
    else:
        return arg


class Var(Expr):

    def __init__(self, label: str, dtype=None, slot_id=None, region=None, offset=None):
        """Create a variable in host or devise.

            Args:
                label: the tag of this variable.
        """
        super().__init__(self, None, '')
        self.label = label
        self.dtype = dtype
        self.slot_id = slot_id
        self.region = region
        self.offset = offset

    def __pos__(self):
        return self.label

    def load(self):
        # label = reg32(addr)
        return self

    def __str__(self):
        return str(self.label)

    def __repr__(self):
        return "{:}({:})".format(type(self).__name__, self.label)

    def __hash__(self) -> int:
        return hash((self.label, self.dtype))


class Condition(Expr):

    def __init__(self, stmt) -> None:
        self.stmt = (stmt)

    def __str__(self):
        return str(self.stmt)

    def __and__(self, other):
        return BracketExpr(Expr(self, other, '&&'))

    def __rand__(self, other):
        return BracketExpr(Expr(other, self, '&&'))

    def __or__(self, other):
        return BracketExpr(Expr(self, other, '||'))

    def __ror__(self, other):
        return BracketExpr(Expr(other, self, '||'))


class TernaryOp(Expr):

    def __init__(self, lop, rop, op='>', if_expr=None, else_expr=None):
        self.lop = lop
        self.rop = rop
        self.op = op
        self.if_expr = if_expr
        self.else_expr = else_expr

    def __str__(self):
        # Use 'is not None' to correctly handle 0 as a valid value
        if_val = self.if_expr if self.if_expr is not None else self.lop
        else_val = self.else_expr if self.else_expr is not None else self.rop
        return '(' + str(self.lop) + f' {self.op} ' + str(
            self.rop) + ' ? ' + str(if_val) + ' : ' + str(else_val) + ')'


def trim_bracket(value):
    '''
    remove all BracketExpr
    '''
    if type(value) is BracketExpr:
        return trim_bracket(value.expr_list)
    elif type(value) is TernaryOp:
        return TernaryOp(trim_bracket(value.lop), trim_bracket(value.rop), value.op, trim_bracket(value.if_expr), trim_bracket(value.else_expr))
    elif type(value) is Var:
        return value
    elif type(value) is Expr:
        left = trim_bracket(value.lop)
        right = trim_bracket(value.rop)

        ## num*expr -> expr*num
        if isinstance(left, int) and value.op in [
                '*',
                '+',
        ]:
            return Expr(right, left, value.op)
        return Expr(left, right, value.op)
    return value


def add_bracket(value):
    '''
    for each Expr add BracketExpr
    '''
    if isinstance(value, int) or type(value) is Var:
        return value
    elif type(value) is TernaryOp:
        return BracketExpr(
            TernaryOp(add_bracket(value.lop), add_bracket(value.rop), value.op,
                      add_bracket(value.if_expr) if value.if_expr else value.if_expr,
                      add_bracket(value.else_expr) if value.else_expr else value.else_expr))
    elif type(value) is Expr:
        return BracketExpr(Expr(add_bracket(value.lop), add_bracket(value.rop), value.op))
    return BracketExpr(value)


def simplify(value):
    def single_simplify(value):
        '''
        single expression simplify
        '''
        if type(value) is TernaryOp:
            lop = single_simplify(value.lop)
            rop = single_simplify(value.rop)
            # Use 'is not None' to correctly handle 0 as a valid value
            if_expr = single_simplify(value.if_expr) if value.if_expr is not None else lop
            else_expr = single_simplify(value.else_expr) if value.else_expr is not None else rop
            if isinstance(lop, int) and isinstance(rop, int):
                if lop < rop:
                    return if_expr
                else:
                    return else_expr

            return TernaryOp(lop=lop, rop=rop, op=value.op, if_expr=if_expr, else_expr=else_expr)
        elif type(value) is Var:
            return value
        elif type(value) is Expr:

            if value.op == '/':
                if str(value.lop) == str(value.rop):
                    return 1

                # 0/expr -> 0
                if isinstance(value.lop, int) and value.lop == 0:
                    return 0

                # expr/1 -> expr
                if isinstance(value.rop, int) and value.rop == 1:
                    return single_simplify(value.lop)

                if isinstance(value.rop, int):

                    if isinstance(value.lop, int):
                        if value.rop == 0:
                            # Error: zero divide
                            raise 'zero divide during expression simplify'
                        return value.lop // value.rop

                    elif type(value.lop) is TernaryOp:
                        return Expr(single_simplify(value.lop), value.rop, value.op)

                    elif type(value.lop) is Var:
                        return value

                    elif type(value.lop) is Expr:
                        if isinstance(value.lop.rop, int):
                            # fuse Expr(Expr(lop, int, op), int, op)
                            if value.lop.op == '*':
                                # expr*0/A -> 0
                                if value.lop.rop == 0:
                                    return 0

                                # expr*6/2 -> expr*3
                                elif value.lop.rop % value.rop == 0:
                                    return single_simplify(Expr(single_simplify(value.lop.lop), value.lop.rop // value.rop, '*'))

                                else:
                                    gcd_ = math.gcd(value.lop.rop, value.rop)
                                    if gcd_ != 1:
                                        return single_simplify(
                                            Expr(Expr(single_simplify(value.lop.lop), value.lop.rop // gcd_, '*'), value.rop // gcd_, '/'))

                            elif value.lop.op == '<<':
                                # expr<<2/2 -> expr*4/4
                                return single_simplify(Expr(single_simplify(Expr(value.lop.lop, (2 << value.lop.rop), '*')), value.rop, '/'))

                            elif value.lop.op == '>>':
                                # expr>>2/2 -> expr/8
                                return single_simplify(Expr(single_simplify(value.lop.lop), value.rop * (2 >> value.lop.rop), '/'))

                            elif value.lop.op == '%':
                                # expr%4/4 -> 0
                                if value.lop.rop <= value.rop:
                                    return 0

            elif value.op == '*':
                if isinstance(value.rop, int):
                    # expr*1 -> expr
                    if value.rop == 1:
                        return single_simplify(value.lop)
                    # expr*0 -> 0
                    if value.rop == 0:
                        return 0

                    if isinstance(value.lop, int):
                        return value.lop * value.rop
                    elif type(value.lop) is TernaryOp:
                        return Expr(single_simplify(value.lop), value.rop, value.op)
                    elif type(value.lop) is Var:
                        return value
                    elif type(value.lop) is Expr:
                        if isinstance(value.lop.rop, int):
                            # fuse Expr(Expr(lop, int, op), int, op)
                            if value.lop.op == '*':
                                return single_simplify(Expr(single_simplify(value.lop.lop), value.rop * value.lop.rop, value.lop.op))

                            elif value.lop.op == '<<':
                                # expr<<2*2 -> expr*8
                                return single_simplify(Expr(single_simplify(value.lop.lop), value.rop * (2 << value.lop.rop), '*'))

            elif value.op == '+':
                if str(value.lop) == str(value.rop):
                    return Expr(value.lop, 2, '*')

                elif isinstance(value.lop, int) and isinstance(value.rop, int):
                    return value.lop + value.rop

                if isinstance(value.rop, int):
                    if value.rop == 0:
                        return single_simplify(value.lop)
                    elif type(value.lop) is TernaryOp:
                        return Expr(single_simplify(value.lop), value.rop, value.op)
                    elif type(value.lop) is Var:
                        return value
                    elif type(value.lop) is Expr:
                        if isinstance(value.lop.rop, int):
                            # (a+1)+2 -> a+3
                            if value.lop.op == '+':
                                return single_simplify(Expr(value.lop.lop, value.rop + value.lop.rop, value.lop.op))

                            # (a+1)-2 -> a-1
                            # (a+3)-2 -> a+1
                            elif value.lop.op == '-':
                                if value.rop >= value.lop.rop:
                                    return single_simplify(Expr(value.lop.lop, value.rop - value.lop.rop, '+'))
                                else:
                                    return single_simplify(Expr(value.lop.lop, value.lop.rop - value.rop, '-'))

                            # (a*2)+4 -> (a+2)*2
                            elif value.lop.op == '*' and isinstance(value.lop.rop, int):

                                if value.lop.rop == 0:  # math.gcd(0,10) = 10
                                    return value.rop
                                gcd_ = math.gcd(value.lop.rop, value.rop)

                                # try to rebuild add
                                if gcd_ != 1:
                                    left = single_simplify(value.lop.lop)
                                    if gcd_ == value.lop.rop:
                                        return Expr(Expr(left, value.rop // gcd_, '+'), gcd_, '*')
                                    return Expr(Expr(Expr(left, value.lop.rop // gcd_, '*'), value.rop // gcd_, '+'), gcd_, '*')

            elif value.op == '-':
                # a-a -> 0
                if str(value.lop) == str(value.rop):
                    return 0

                elif isinstance(value.lop, int) and isinstance(value.rop, int):
                    return value.lop - value.rop

                elif type(value.lop) is Expr and type(value.rop) is Expr:
                    pass

            elif value.op == '%':
                # 24%16 -> 8
                left = single_simplify(value.lop)
                right = single_simplify(value.rop)

                if isinstance(left, int) and isinstance(right, int):
                    return value.lop % value.rop

                elif (isinstance(right, int) and type(left) is Expr and left.op == '*' and isinstance(left.rop, int) and left.rop >= right):

                    # (M*4)%2 -> 0 (when left.rop % right == 0)
                    if left.rop % right == 0:
                        return 0

                    # (M*6)%4 -> (M*2)%4
                    return Expr(Expr(left.lop, left.rop % right, left.op), right, '%')

                return Expr(left, right, '%')

            elif value.op == '<<':
                # 1<<8 -> 256
                left = single_simplify(value.lop)
                right = single_simplify(value.rop)

                if isinstance(left, int) and isinstance(right, int):
                    return value.lop << value.rop
                elif isinstance(right, int):
                    # (A*2) << 2 -> (A*2)*4
                    return single_simplify(Expr(left, 2**right, '*'))

                return Expr(left, right, '<<')

            left = single_simplify(value.lop)
            right = single_simplify(value.rop)
            # fuse two Expr
            # (a*64) * (b*2) -> (a*b)*128
            # (a-5) - (b+2) -> (a-b)-7
            if type(left) is Expr and type(right) is Expr:
                if (isinstance(left.rop, int) and isinstance(right.rop, int) and not isinstance(left.lop, int) and not isinstance(right.lop, int)):

                    ops = {left.op, right.op, value.op}
                    plus_minu = {'+': '-', '-': '+'}

                    if ops.issubset(plus_minu.keys()):
                        return single_simplify(
                            Expr(Expr(Expr(left.lop, right.lop, value.op), left.rop, left.op), right.rop,
                                 right.op if value.op == '+' else plus_minu[value.op]))

                    elif ops == {'*'}:
                        return single_simplify(Expr(Expr(Expr(left.lop, right.lop, value.op), left.rop, left.op), right.rop, '*'))

            if str(left) == str(value.lop) and str(right) == str(value.rop):
                if value.op in ['+', '*', '&', '|', '^']:
                    if str(left) > str(right):
                        left, right = right, left

                    ## t * 2 * x * y
                    ## t * x * y * 2
                    if type(left) is Expr and isinstance(left.rop, int) and left.op == value.op:
                        left.rop, right = right, left.rop

                    ## t * x * y * 2
                    ## t * 2 * y * x
                    if type(left) is Expr and type(left.lop) is Expr and type(left.rop) is Var and left.lop.op == left.op and left.op in [
                            '+', '*', '&', '|', '^'
                    ]:
                        if str(left.lop.rop) > str(left.rop):
                            left.lop.rop, left.rop = left.rop, left.lop.rop

                    ## a * b * c
                    ## a * (b * c)
                    if (type(left) is Var or type(left) is int) and type(right) is Expr:
                        left, right = right, left
                    if type(left) is Expr and left.op == value.op:
                        if type(left.lop) is Var:
                            if str(left.lop) > str(right):
                                tmp_val = right
                                right = left.rop
                                left.rop = left.lop
                                left.lop = tmp_val
                            elif str(left.lop) <= str(right) and str(left.rop) > str(right):
                                left.rop, right = right, left.rop
                        elif type(left.lop) is Expr and left.lop.op == value.op:
                            if str(left.lop.lop) > str(right):
                                tmp_val = right
                                right = left.rop
                                left.rop = left.lop.rop
                                left.lop.rop = left.lop.lop
                                left.lop.lop = tmp_val
                            elif str(left.lop.lop) <= str(right) and str(left.lop.rop) > str(right):
                                tmp_val = right
                                right = left.rop
                                left.rop = left.lop.rop
                                left.lop.rop = tmp_val
                            elif str(left.lop.rop) <= str(right) and str(left.rop) > str(right):
                                left.rop, right = right, left.rop

                return Expr(left, right, value.op)

            # put the interge on the right op
            if value.op in ['*', '+'] and isinstance(left, int):
                left, right = right, left

            return single_simplify(Expr(left, right, value.op))

        return value

    def strength_reduction(value):
        '''
        bit wise operation
        '''
        if type(value) is TernaryOp:
            lop = strength_reduction(value.lop)
            rop = strength_reduction(value.rop)
            # Use 'is not None' to correctly handle 0 as a valid value
            return TernaryOp(lop, rop, value.op,
                             strength_reduction(value.if_expr) if value.if_expr is not None else lop,
                             strength_reduction(value.else_expr) if value.else_expr is not None else rop)
        elif type(value) is Expr:
            if value.op == '*' and isinstance(value.rop, int):

                if type(value.lop) is Expr and isinstance(value.lop.rop, int) and value.lop.op in ['+', '-']:
                    # add rebuild: (A*2+2)*4 -> A*8+8
                    return Expr(strength_reduction(single_simplify(Expr(value.lop.lop, value.rop, value.op))),
                                strength_reduction(single_simplify(Expr(value.lop.rop, value.rop, value.op))), value.lop.op)

                # elif value.rop == 2 and len(str(value.lop))<16:
                #     # M*2 -> M+M
                #     def to_add_expr(expr, num):
                #         if num==1:
                #             return expr
                #         return Expr(to_add_expr(expr, num-1), expr, '+')

                #     return to_add_expr(strength_reduction(value.lop), value.rop)

                # elif (value.rop & (value.rop - 1))==0 and value.rop != 0:
                #     # A*4 -> A<<2
                #     return Expr(strength_reduction(value.lop), int(math.log2(value.rop)), '<<')

            elif value.op == '/' and isinstance(value.rop, int) and (value.rop & (value.rop - 1)) == 0:
                # A/4 -> A>>2
                return Expr(strength_reduction(value.lop), int(math.log2(value.rop)), '>>')

            elif value.op == '%' and isinstance(value.rop, int) and (value.rop & (value.rop - 1)) == 0:
                # x % 2^n -> x & (2^n-1)
                return Expr(strength_reduction(value.lop), value.rop - 1, '&')
            return Expr(strength_reduction(value.lop), strength_reduction(value.rop), value.op)

        return value

    simplify_strategy = os.getenv('EXPR_SIMPLIFY_STRATEGY', '').replace(" ", "").split(':')
    simplify_strategy = [s for s in simplify_strategy if s != '']
    if len(simplify_strategy) == 0:
        return value

    if isinstance(value, list):
        value_ = []
        for v in value:
            if isinstance(v, Expr):
                value_.append(simplify(v))
            else:
                value_.append(v)
        return value_

    value_ = trim_bracket(value)
    if 'basic' in simplify_strategy:
        value_ = single_simplify(value_)
    if 'strength_reduction' in simplify_strategy:
        value_ = strength_reduction(value_)
    return add_bracket(value_)


class ExprProxy(object):

    def __init__(self, expr) -> None:
        self.expr = expr

    def __eq__(self, other) -> bool:
        # check type
        if not isinstance(other, ExprProxy):
            raise TypeError('Not the same class')

        # Simple case: if the expression objects are the same, return True directly
        if self.expr is other.expr:
            return True

        # Try to simplify both expressions
        expr1 = simplify(self.expr)
        expr2 = simplify(other.expr)

        # Handle the BracketExpr case
        if isinstance(expr1, BracketExpr):
            expr1 = expr1.expr_list
        if isinstance(expr2, BracketExpr):
            expr2 = expr2.expr_list

        # Special handling for operations that satisfy commutative property, such as addition and multiplication
        # if (isinstance(expr1, Expr) and isinstance(expr2, Expr) and
        #     expr1.op == expr2.op and expr1.op in ['+', '*', '&', '|', '^']):
        #     # If operands are the same but in different order, they should be considered equal
        #     if ((str(expr1.lop) == str(expr2.rop) and str(expr1.rop) == str(expr2.lop)) or
        #         (str(expr1.lop) == str(expr2.lop) and str(expr1.rop) == str(expr2.rop))):
        #         return True

        # Compare the string representation of simplified expressions
        return str(expr1) == str(expr2)


if __name__ == "__main__":
    a = Var('a')
    b = Var('b')
    c = Var('c')
    d = Var('d')
    x = Var('x')
    y = Var('y')
    i = Var('i')
    t = TernaryOp(a, 5, '<', b, c)
    expr0 = (a << 2) << 4
    expr1 = (a * 4) * 16
    expr2 = a * 1
    # tmp0 = simplify(expr0)
    # tmp1 = simplify(expr1)
    # tmp2 = simplify(expr2)
    # expr1 = simplify(expr1)
    # breakpoint()
    expr0_proxy = ExprProxy(expr0)
    expr1_proxy = ExprProxy(expr1)
    expr2_proxy = ExprProxy(expr2)
    
    print(expr0_proxy == expr1_proxy)
    print(expr0_proxy == expr2_proxy)
