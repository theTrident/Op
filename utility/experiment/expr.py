import re
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional, Union


class DataType(Enum):
    """Data type enumeration.
    
    Defines the supported data types for symbolic expressions.
    """
    UINTEGER = 'uint'
    INTEGER = "int"
    FLOAT = "float"
    COMPLEX = "complex"
    BOOLEAN = "bool"
    SYMBOLIC = "symbolic"


class Expression(ABC):
    """Abstract base class for all symbolic expressions.
    
    Provides common functionality for expression manipulation, comparison,
    and arithmetic operations.
    """

    def __init__(self):
        self._hash = None
        self._canonical_hash = None

    @abstractmethod
    def __str__(self) -> str:
        """Return string representation of the expression."""
        pass

    @abstractmethod
    def __repr__(self) -> str:
        """Return debug string representation of the expression."""
        pass

    @abstractmethod
    def _get_canonical_form(self) -> tuple:
        """Return canonical form for comparison purposes."""
        pass

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        """Normalize expression by applying commutative and associative laws.
        
        Args:
            depth: Current recursion depth.
            max_depth: Maximum recursion depth to prevent infinite loops.
            
        Returns:
            Normalized expression.
        """
        if depth > max_depth:
            return self
        return self

    def __eq__(self, other) -> bool:
        """Check equality between expressions.
        
        Args:
            other: Expression to compare with.
            
        Returns:
            True if expressions are equal, False otherwise.
        """
        if not isinstance(other, Expression):
            return False
        return (self._normalize(max_depth=200)._get_canonical_form() == other._normalize(max_depth=200)._get_canonical_form())

    def __hash__(self) -> int:
        """Calculate hash value for the expression.
        
        Returns:
            Hash value based on canonical form.
        """
        if self._canonical_hash is None:
            self._canonical_hash = hash(self._normalize(max_depth=200)._get_canonical_form())
        return self._canonical_hash

    # Arithmetic operator overloading
    def __add__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Add(self, other)

    def __sub__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Sub(self, other)

    def __mul__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Mul(self, other)

    def __truediv__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Div(self, other)

    def __mod__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Mod(self, other)

    def __pow__(self, other):
        if not isinstance(other, Expression):
            other = Constant(other)
        return Pow(self, other)

    def __floordiv__(self, other):
        """Floor division //"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return FloorDiv(self, other)

    def __radd__(self, other):
        return Constant(other) + self

    def __rsub__(self, other):
        return Constant(other) - self

    def __rmul__(self, other):
        return Constant(other) * self

    def __rtruediv__(self, other):
        return Constant(other) / self

    def __rmod__(self, other):
        return Constant(other) % self

    def __rpow__(self, other):
        return Constant(other)**self

    def __rfloordiv__(self, other):
        """Right floor division //"""
        return Constant(other) // self

    # Comparison operator overloading
    def __ne__(self, other):
        """Not equal !="""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Ne(self, other)

    def __lt__(self, other):
        """Less than <"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Lt(self, other)

    def __le__(self, other):
        """Less than or equal <="""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Le(self, other)

    def __gt__(self, other):
        """Greater than >"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Gt(self, other)

    def __ge__(self, other):
        """Greater than or equal >="""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Ge(self, other)

    def __is__(self, other):
        """Identity comparison is"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return Is(self, other)

    def __is_not__(self, other):
        """Identity comparison is not"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return IsNot(self, other)

    def __neg__(self):
        """Unary negation -"""
        return Neg(self)

    # Bitwise operator overloading
    def __and__(self, other):
        """Bitwise AND &"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return BitAnd(self, other)

    def __or__(self, other):
        """Bitwise OR |"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return BitOr(self, other)

    def __xor__(self, other):
        """Bitwise XOR ^"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return BitXor(self, other)

    def __lshift__(self, other):
        """Left shift <<"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return LeftShift(self, other)

    def __rshift__(self, other):
        """Right shift >>"""
        if not isinstance(other, Expression):
            other = Constant(other)
        return RightShift(self, other)

    def __invert__(self):
        """Bitwise NOT ~"""
        return BitNot(self)

    def __rand__(self, other):
        """Right bitwise AND &"""
        return Constant(other) & self

    def __ror__(self, other):
        """Right bitwise OR |"""
        return Constant(other) | self

    def __rxor__(self, other):
        """Right bitwise XOR ^"""
        return Constant(other) ^ self


class Variable(Expression):
    """Represents a symbolic variable.
    
    A variable is a placeholder for a value in symbolic expressions.
    """

    def __init__(self, name: str, dtype: DataType = DataType.SYMBOLIC):
        """Initialize a variable.
        
        Args:
            name: Variable name.
            dtype: Data type of the variable.
        """
        super().__init__()
        self.name = name
        self.dtype = dtype

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return str(self)

    def _get_canonical_form(self) -> tuple:
        return ("Variable", self.name, self.dtype)


class Constant(Expression):
    """Represents a constant value in symbolic expressions.
    
    Constants can be integers, floats, complex numbers, or other literal values.
    """

    def __init__(self, value: Union[int, float, complex], dtype: Optional[DataType] = None):
        """Initialize a constant.
        
        Args:
            value: The constant value.
            dtype: Data type override. If None, type is inferred from value.
        """
        super().__init__()
        self.value = value
        if dtype is None:
            if isinstance(value, int):
                self.dtype = DataType.INTEGER
            elif isinstance(value, float):
                self.dtype = DataType.FLOAT
            elif isinstance(value, complex):
                self.dtype = DataType.COMPLEX
            else:
                self.dtype = DataType.SYMBOLIC
        else:
            self.dtype = dtype

    def __str__(self) -> str:
        return str(self.value)

    def __repr__(self) -> str:
        return str(self.value)

    def _get_canonical_form(self) -> tuple:
        return ("Constant", self.value, self.dtype)


class BinaryOp(Expression):
    """Abstract base class for binary operations.
    
    Represents operations that take two operands (left and right expressions).
    """

    def __init__(self, left: Expression, right: Expression, op_symbol: str):
        """Initialize a binary operation.
        
        Args:
            left: Left operand expression.
            right: Right operand expression.
            op_symbol: String representation of the operator.
        """
        super().__init__()
        self.left = left
        self.right = right
        self.op_symbol = op_symbol

    def __str__(self) -> str:
        return f"({self.left} {self.op_symbol} {self.right})"

    def __repr__(self) -> str:
        return str(self)


# ===== Commutative and Associative Operation Base Class =====
class CommutativeAssociativeOp(BinaryOp):
    """Base class for commutative and associative operations (e.g. addition, multiplication, XOR, AND, OR)"""

    def _flatten_operands(self, max_depth=500) -> List[Expression]:
        """Flatten operands: expand nested operations of the same type into a list of operands"""
        operands = []
        stack = [(self, 0)]  # (expr, depth)

        while stack:
            expr, depth = stack.pop()
            if isinstance(expr, self.__class__) and depth < max_depth:
                # Add children to stack in reverse order to maintain left-to-right order
                stack.append((expr.right, depth + 1))
                stack.append((expr.left, depth + 1))
            else:
                # Don't normalize if depth is too high to avoid further recursion
                if depth < max_depth:
                    operands.append(expr._normalize(depth + 1, max_depth))
                else:
                    operands.append(expr)

        return operands

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        """Normalize: flatten and sort by canonical form"""
        if depth > max_depth:
            return self

        operands = self._flatten_operands(max_depth - depth)

        # Sort by canonical form
        operands.sort(key=lambda op: op._get_canonical_form())

        # Rebuild expression
        if len(operands) == 1:
            return operands[0]

        result = operands[0]
        for operand in operands[1:]:
            result = self.__class__(result, operand)

        return result

    def _get_canonical_form(self) -> tuple:
        """Get canonical form: use flattened operand list"""
        operands = self._flatten_operands()
        operand_forms = tuple(sorted(op._get_canonical_form() for op in operands))
        return (self.__class__.__name__, operand_forms)


# ===== Arithmetic Operations =====
class Add(CommutativeAssociativeOp):
    """Addition expression"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "+")


class Mul(CommutativeAssociativeOp):
    """Multiplication expression"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "*")


class Sub(BinaryOp):
    """Subtraction expression"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "-")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Sub(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Sub", self.left._get_canonical_form(), self.right._get_canonical_form())


class Div(BinaryOp):
    """Division expression"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "/")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Div(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Div", self.left._get_canonical_form(), self.right._get_canonical_form())


class Pow(BinaryOp):
    """Power operation expression"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "**")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Pow(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Pow", self.left._get_canonical_form(), self.right._get_canonical_form())


class Mod(BinaryOp):

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "%")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Mod(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Mod", self.left._get_canonical_form(), self.right._get_canonical_form())


class FloorDiv(BinaryOp):
    """Floor division expression //"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "//")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return FloorDiv(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("FloorDiv", self.left._get_canonical_form(), self.right._get_canonical_form())


# ===== Bitwise Operations =====
class BitAnd(CommutativeAssociativeOp):
    """Bitwise AND operation &"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "&")


class BitOr(CommutativeAssociativeOp):
    """Bitwise OR operation |"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "|")


class BitXor(CommutativeAssociativeOp):
    """Bitwise XOR operation ^"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "^")


class LeftShift(BinaryOp):
    """Left shift operation <<"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "<<")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return LeftShift(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("LeftShift", self.left._get_canonical_form(), self.right._get_canonical_form())


class RightShift(BinaryOp):
    """Right shift operation >>"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, ">>")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return RightShift(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("RightShift", self.left._get_canonical_form(), self.right._get_canonical_form())


class UnaryOp(Expression):
    """Abstract base class for unary operations"""

    def __init__(self, operand: Expression, op_symbol: str):
        super().__init__()
        self.operand = operand
        self.op_symbol = op_symbol

    def __str__(self) -> str:
        return f"{self.op_symbol}({self.operand})"

    def __repr__(self) -> str:
        return str(self)

    def _get_canonical_form(self) -> tuple:
        return (self.__class__.__name__, self.operand._get_canonical_form())

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return self.__class__(self.operand._normalize(depth + 1, max_depth))


class Neg(UnaryOp):
    """Negation expression"""

    def __init__(self, operand: Expression):
        super().__init__(operand, "-")

    def __str__(self) -> str:
        return f"-{self.operand}"


class BitNot(UnaryOp):
    """Bitwise NOT operation ~"""

    def __init__(self, operand: Expression):
        super().__init__(operand, "~")

    def __str__(self) -> str:
        return f"~{self.operand}"


class BracketExpr(Expression):
    """Bracket expression"""

    def __init__(self, expr: Expression):
        super().__init__()
        self.expr = expr

    def __str__(self) -> str:
        return f"({self.expr})"

    def __repr__(self) -> str:
        return str(self)

    def _get_canonical_form(self) -> tuple:
        return ("BracketExpr", self.expr._get_canonical_form())

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        """Normalize brackets: usually can remove brackets"""
        if depth > max_depth:
            return self
        return self.expr._normalize(depth + 1, max_depth)


class Function(Expression):
    """Function call expression"""

    def __init__(self, name: str, args: List[Expression]):
        super().__init__()
        self.name = name
        self.args = args

    def __str__(self) -> str:
        args_str = ", ".join(str(arg) for arg in self.args)
        return f"{self.name}({args_str})"

    def __repr__(self) -> str:
        return str(self)

    def _get_canonical_form(self) -> tuple:
        return ("Function", self.name, tuple(arg._get_canonical_form() for arg in self.args))

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        normalized_args = [arg._normalize(depth + 1, max_depth) for arg in self.args]
        return Function(self.name, normalized_args)


# Common mathematical functions
def sin(expr: Expression) -> Function:
    return Function("sin", [expr])


def cos(expr: Expression) -> Function:
    return Function("cos", [expr])


def exp(expr: Expression) -> Function:
    return Function("exp", [expr])


def log(expr: Expression) -> Function:
    return Function("log", [expr])


def sqrt(expr: Expression) -> Function:
    return Function("sqrt", [expr])


# ===== Comparison Operations =====
class Eq(BinaryOp):
    """Equal expression =="""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "==")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Eq(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Eq", self.left._get_canonical_form(), self.right._get_canonical_form())


class Ne(BinaryOp):
    """Not equal expression !="""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "!=")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Ne(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Ne", self.left._get_canonical_form(), self.right._get_canonical_form())


class Lt(BinaryOp):
    """Less than expression <"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "<")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Lt(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Lt", self.left._get_canonical_form(), self.right._get_canonical_form())


class Le(BinaryOp):
    """Less than or equal expression <="""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "<=")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Le(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Le", self.left._get_canonical_form(), self.right._get_canonical_form())


class Gt(BinaryOp):
    """Greater than expression >"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, ">")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Gt(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Gt", self.left._get_canonical_form(), self.right._get_canonical_form())


class Ge(BinaryOp):
    """Greater than or equal expression >="""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, ">=")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Ge(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Ge", self.left._get_canonical_form(), self.right._get_canonical_form())


class Is(BinaryOp):
    """Identity comparison expression is"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "is")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return Is(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("Is", self.left._get_canonical_form(), self.right._get_canonical_form())


class IsNot(BinaryOp):
    """Identity comparison expression is not"""

    def __init__(self, left: Expression, right: Expression):
        super().__init__(left, right, "is not")

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self
        return IsNot(self.left._normalize(depth + 1, max_depth), self.right._normalize(depth + 1, max_depth))

    def _get_canonical_form(self) -> tuple:
        return ("IsNot", self.left._get_canonical_form(), self.right._get_canonical_form())


class ConditionalExpr(Expression):
    """Ternary conditional expression: condition ? true_expr : false_expr"""

    def __init__(self, condition: Expression, true_expr: Expression, false_expr: Expression):
        super().__init__()
        self.condition = condition
        self.true_expr = true_expr
        self.false_expr = false_expr

    def __str__(self) -> str:
        return f"({self.condition} ? {self.true_expr} : {self.false_expr})"

    def __repr__(self) -> str:
        return str(self)

    def _get_canonical_form(self) -> tuple:
        # Handle cases where condition may have been simplified to boolean value
        if isinstance(self.condition, bool):
            condition_form = ("Bool", self.condition)
        elif hasattr(self.condition, '_get_canonical_form'):
            condition_form = self.condition._get_canonical_form()
        else:
            condition_form = ("Unknown", str(self.condition))

        return (
            "ConditionalExpr",
            condition_form,
            self.true_expr._get_canonical_form(),
            self.false_expr._get_canonical_form(),
        )

    def _normalize(self, depth=0, max_depth=500) -> "Expression":
        if depth > max_depth:
            return self

        # Handle cases where condition may have been simplified to boolean value
        if isinstance(self.condition, bool):
            normalized_condition = self.condition
        elif hasattr(self.condition, '_normalize'):
            normalized_condition = self.condition._normalize(depth + 1, max_depth)
        else:
            normalized_condition = self.condition

        return ConditionalExpr(
            normalized_condition,
            self.true_expr._normalize(depth + 1, max_depth),
            self.false_expr._normalize(depth + 1, max_depth),
        )


class Token:
    """Token class for lexical analysis"""

    def __init__(self, type_: str, value: str, pos: int):
        self.type = type_
        self.value = value
        self.pos = pos

    def __repr__(self):
        return f"Token({self.type}, {self.value}, {self.pos})"


class Lexer:
    """Lexical analyzer for expression parsing"""

    TOKEN_PATTERNS = [
        ("NUMBER", r"0[xX][0-9a-fA-F]+|\d+(\.\d*)?([eE][+-]?\d+)?"),
        ("IDENTIFIER", r"[a-zA-Z_][a-zA-Z0-9_]*"),
        ("POWER", r"\*\*"),
        ("FLOOR_DIV", r"//"),
        ("LEFT_SHIFT", r"<<"),
        ("RIGHT_SHIFT", r">>"),
        ("LE", r"<="),
        ("GE", r">="),
        ("EQ", r"=="),
        ("NE", r"!="),
        ("IS_NOT", r"is\s+not"),
        ("IS", r"is"),
        ("PLUS", r"\+"),
        ("MINUS", r"-"),
        ("MULTIPLY", r"\*"),
        ("DIVIDE", r"/"),
        ("MODULO", r"%"),
        ("BITWISE_AND", r"&"),
        ("BITWISE_OR", r"\|"),
        ("BITWISE_XOR", r"\^"),
        ("BITWISE_NOT", r"~"),
        ("LT", r"<"),
        ("GT", r">"),
        ("QUESTION", r"\?"),
        ("COLON", r":"),
        ("LPAREN", r"\("),
        ("RPAREN", r"\)"),
        ("COMMA", r","),
        ("WHITESPACE", r"\s+"),
    ]

    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.tokens = []
        self._tokenize()

    def _tokenize(self):
        """Tokenize input text"""
        pos = 0
        while pos < len(self.text):
            matched = False
            for token_type, pattern in self.TOKEN_PATTERNS:
                regex = re.compile(pattern)
                match = regex.match(self.text, pos)
                if match:
                    value = match.group()
                    if token_type != "WHITESPACE":  # Ignore whitespace characters
                        self.tokens.append(Token(token_type, value, pos))
                    pos = match.end()
                    matched = True
                    break

            if not matched:
                raise ValueError(f"Unrecognized character: '{self.text[pos]}' at position {pos}")

    def get_tokens(self):
        return self.tokens


class ExprParser:
    """Expression parser using recursive descent"""

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.current = 0

    def parse(self) -> Expression:
        """Parse expression from tokens"""
        if not self.tokens:
            raise ValueError("Empty expression")

        expr = self._parse_conditional()
        if not self._is_at_end():
            raise ValueError(f"Parsing incomplete, remaining token: {self._peek()}")
        return expr

    def _parse_conditional(self) -> Expression:
        """Parse conditional expression (ternary operator): condition ? true_expr : false_expr"""
        expr = self._parse_or_expr()

        if self._match("QUESTION"):
            true_expr = self._parse_conditional()  # Allow conditional expressions in true branch
            if not self._match("COLON"):
                raise ValueError("Expected ':' after '?' in conditional expression")
            false_expr = self._parse_conditional()  # Right associative
            return ConditionalExpr(expr, true_expr, false_expr)

        return expr

    def _parse_or_expr(self) -> Expression:
        """Parse logical OR expression (lowest precedence)"""
        expr = self._parse_xor_expr()

        while self._match("BITWISE_OR"):
            operator = self._previous()
            right = self._parse_xor_expr()
            expr = BitOr(expr, right)

        return expr

    def _parse_xor_expr(self) -> Expression:
        """Parse XOR expression"""
        expr = self._parse_and_expr()

        while self._match("BITWISE_XOR"):
            operator = self._previous()
            right = self._parse_and_expr()
            expr = BitXor(expr, right)

        return expr

    def _parse_and_expr(self) -> Expression:
        """Parse logical AND expression"""
        expr = self._parse_shift_expr()

        while self._match("BITWISE_AND"):
            operator = self._previous()
            right = self._parse_shift_expr()
            expr = BitAnd(expr, right)

        return expr

    def _parse_shift_expr(self) -> Expression:
        """Parse shift expression"""
        expr = self._parse_comparison()

        while self._match("LEFT_SHIFT", "RIGHT_SHIFT"):
            operator = self._previous()
            right = self._parse_comparison()
            if operator.type == "LEFT_SHIFT":
                expr = LeftShift(expr, right)
            else:
                expr = RightShift(expr, right)

        return expr

    def _parse_comparison(self) -> Expression:
        """Parse comparison expression"""
        expr = self._parse_addition()

        while self._match("GT", "GE", "LT", "LE", "EQ", "NE", "IS", "IS_NOT"):
            operator = self._previous()
            right = self._parse_addition()

            if operator.type == "GT":
                expr = Gt(expr, right)
            elif operator.type == "GE":
                expr = Ge(expr, right)
            elif operator.type == "LT":
                expr = Lt(expr, right)
            elif operator.type == "LE":
                expr = Le(expr, right)
            elif operator.type == "EQ":
                expr = Eq(expr, right)
            elif operator.type == "NE":
                expr = Ne(expr, right)
            elif operator.type == "IS":
                expr = Is(expr, right)
            elif operator.type == "IS_NOT":
                expr = IsNot(expr, right)

        return expr

    def _parse_addition(self) -> Expression:
        """Parse addition/subtraction expression"""
        expr = self._parse_multiplication()

        while self._match("PLUS", "MINUS"):
            operator = self._previous()
            right = self._parse_multiplication()
            if operator.type == "PLUS":
                expr = Add(expr, right)
            else:
                expr = Sub(expr, right)

        return expr

    def _parse_multiplication(self) -> Expression:
        """Parse multiplication/division expression"""
        expr = self._parse_unary()

        while self._match("MULTIPLY", "DIVIDE", "FLOOR_DIV", "MODULO"):
            operator = self._previous()
            right = self._parse_unary()
            if operator.type == "MULTIPLY":
                expr = Mul(expr, right)
            elif operator.type == "DIVIDE":
                expr = Div(expr, right)
            elif operator.type == "FLOOR_DIV":
                expr = FloorDiv(expr, right)
            else:
                expr = Mod(expr, right)

        return expr

    def _parse_unary(self) -> Expression:
        """Parse unary expression"""
        if self._match("MINUS", "BITWISE_NOT"):
            operator = self._previous()
            expr = self._parse_unary()
            if operator.type == "MINUS":
                return Neg(expr)
            else:
                return BitNot(expr)

        return self._parse_power()

    def _parse_power(self) -> Expression:
        """Parse power operation"""
        expr = self._parse_primary()

        if self._match("POWER"):
            right = self._parse_unary()  # Right associative
            expr = Pow(expr, right)

        return expr

    def _parse_primary(self) -> Expression:
        """Parse primary expression"""
        if self._match("NUMBER"):
            value_str = self._previous().value
            if value_str.startswith("0x") or value_str.startswith("0X"):
                return Constant(int(value_str, 16))  # Parse hexadecimal
            elif "." in value_str or "e" in value_str.lower():
                return Constant(float(value_str))
            else:
                return Constant(int(value_str))

        if self._match("IDENTIFIER"):
            name = self._previous().value

            # Check if it's a function call
            if self._check("LPAREN"):
                return self._parse_function_call(name)
            else:
                return Variable(name)

        if self._match("LPAREN"):
            expr = self._parse_conditional()  # Support conditional expressions in parentheses
            if not self._match("RPAREN"):
                raise ValueError("Missing right parenthesis")
            return BracketExpr(expr)

        current_token = self._peek() if not self._is_at_end() else None
        raise ValueError(f"Unexpected token: {current_token}")

    def _parse_function_call(self, name: str) -> Function:
        """Parse function call"""
        self._consume("LPAREN", "Expected left parenthesis")

        args = []
        if not self._check("RPAREN"):
            args.append(self._parse_conditional())  # Support conditional expressions in function arguments
            while self._match("COMMA"):
                args.append(self._parse_conditional())

        self._consume("RPAREN", "Expected right parenthesis")
        return Function(name, args)

    def _match(self, *types) -> bool:
        """Check if current token matches any of the given types"""
        for token_type in types:
            if self._check(token_type):
                self._advance()
                return True
        return False

    def _check(self, token_type: str) -> bool:
        """Check current token type"""
        if self._is_at_end():
            return False
        return self._peek().type == token_type

    def _advance(self) -> Token:
        """Advance to next token"""
        if not self._is_at_end():
            self.current += 1
        return self._previous()

    def _is_at_end(self) -> bool:
        """Check if at end of token list"""
        return self.current >= len(self.tokens)

    def _peek(self) -> Token:
        """Peek at current token"""
        return self.tokens[self.current]

    def _previous(self) -> Token:
        """Return previous token"""
        return self.tokens[self.current - 1]

    def _consume(self, token_type: str, message: str) -> Token:
        """Consume token of specified type"""
        if self._check(token_type):
            return self._advance()

        current = self._peek() if not self._is_at_end() else None
        raise ValueError(f"{message}. Current token: {current}")


def parse_expr(text: str) -> Expression:
    """
    Parse expression from string

    Supported operators and precedence (highest to lowest):
    1. Function calls: func(args)
    2. Parentheses: (expr)
    3. Unary operators: -, ~
    4. Power operation: ** (right associative)
    5. Multiplication/division: *, /, //, %
    6. Addition/subtraction: +, -
    7. Bit shift: <<, >>
    8. Comparison: <, <=, >, >=, ==, !=, is, is not
    9. Bitwise AND: &
    10. Bitwise XOR: ^
    11. Bitwise OR: |
    12. Conditional (ternary): condition ? true_expr : false_expr (right associative)

    Examples:
    >>> x = parse_expr("x + y * 2")
    >>> print(x)  # (x + (y * 2))

    >>> expr = parse_expr("sin(x) + cos(y)**2")
    >>> print(expr)  # (sin(x) + (cos(y) ** 2))

    >>> conditional = parse_expr("x > 0 ? x : -x")
    >>> print(conditional)  # ((x > 0) ? x : (-x))
    """
    try:
        lexer = Lexer(text)
        tokens = lexer.get_tokens()
        parser = ExprParser(tokens)
        return parser.parse()
    except Exception as e:
        raise ValueError(f"Error parsing expression '{text}': {str(e)}")


# Convenience functions for creating variables and constants from strings
def var(name: str) -> Variable:
    """Convenience function to create variable"""
    return Variable(name)


def const(value: Union[int, float, complex]) -> Constant:
    """Convenience function to create constant"""
    return Constant(value)


if __name__ == "__main__":
    # Basic functionality test
    print("Expression module loaded successfully")
    print("Use tests/ directory for comprehensive testing")
