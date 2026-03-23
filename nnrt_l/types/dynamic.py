"""Dynamic value utilities for NNRT-L.

This module provides utilities for handling dynamic (symbolic) values
that cannot be evaluated at compile time, such as loop induction variables.

Dynamic values are represented as Var or Expr objects from the expression module.
These utilities enable tensor operations to work with both static and dynamic values,
producing symbolic expressions where needed.
"""

# Use lazy import to avoid circular dependencies
_Expr = None
_Var = None
_BracketExpr = None
_Value = None
_constexpr = None


def _get_constexpr_type():
    """Lazily import constexpr type to avoid circular dependencies."""
    global _constexpr
    if _constexpr is None:
        from .dtype import constexpr as constexpr_type
        _constexpr = constexpr_type
    return _constexpr


def _unwrap_constexpr(val):
    """Unwrap constexpr to get the underlying value.

    constexpr comparison methods return constexpr objects instead of
    plain bool, which breaks 'is True' / 'is None' checks.
    This function extracts the underlying value.
    """
    constexpr_type = _get_constexpr_type()
    if isinstance(val, constexpr_type):
        return val.value
    return val


def _get_expr_types():
    """Lazily import Expr types to avoid circular dependencies."""
    global _Expr, _Var, _BracketExpr
    if _Expr is None:
        from AGOPS.utility.task.expression import (
            Expr as ExprType,
            Var as VarType,
            BracketExpr as BracketExprType,
        )
        _Expr = ExprType
        _Var = VarType
        _BracketExpr = BracketExprType
    return _Expr, _Var, _BracketExpr


def _get_value_type():
    """Lazily import Value type to avoid circular dependencies."""
    global _Value
    if _Value is None:
        from ..ir.value import Value as ValueType
        _Value = ValueType
    return _Value


# =============================================================================
# Type Checking Functions
# =============================================================================


def is_dynamic_value(val):
    """Check if a value is a dynamic expression (Var, Expr, or IR Value).

    Dynamic values are symbolic expressions that cannot be evaluated
    at compile time, such as loop induction variables or IR SSA values.

    Args:
        val: The value to check.

    Returns:
        True if val is a dynamic expression, False otherwise.

    Example:
        >>> from AGOPS.nnrt_l.types import Var
        >>> i = Var("i")
        >>> is_dynamic_value(i)
        True
        >>> is_dynamic_value(42)
        False
        >>> is_dynamic_value(i * 16)
        True
    """
    Expr, Var, _ = _get_expr_types()
    Value = _get_value_type()
    return isinstance(val, (Expr, Var, Value))


def is_static_value(val):
    """Check if a value is static (can be evaluated at compile time).

    Args:
        val: The value to check.

    Returns:
        True if val is a static value (int, float), False otherwise.

    Example:
        >>> is_static_value(42)
        True
        >>> is_static_value(3.14)
        True
        >>> is_static_value(Var("x"))
        False
    """
    return isinstance(val, (int, float))


def all_static(values):
    """Check if all values in a list are static.

    Args:
        values: List of values to check.

    Returns:
        True if all values are static, False otherwise.

    Example:
        >>> all_static([1, 2, 3])
        True
        >>> all_static([1, Var("x"), 3])
        False
    """
    return all(is_static_value(v) for v in values)


def any_dynamic(values):
    """Check if any value in a list is dynamic.

    Args:
        values: List of values to check.

    Returns:
        True if any value is dynamic, False otherwise.

    Example:
        >>> any_dynamic([1, 2, 3])
        False
        >>> any_dynamic([1, Var("x"), 3])
        True
    """
    return any(is_dynamic_value(v) for v in values)


# =============================================================================
# Safe Comparison Functions
# =============================================================================
# These functions return None when comparison involves dynamic values,
# allowing callers to handle the "unknown" case appropriately.


def safe_eq(a, b):
    """Safely compare two values for equality.

    When comparing values that may include dynamic expressions:
    - If both are static, returns the boolean result of comparison
    - If either is dynamic, returns None (unknown at compile time)

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.

    Example:
        >>> safe_eq(1, 1)
        True
        >>> safe_eq(1, 2)
        False
        >>> safe_eq(Var("x"), 1)
        None
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a == b)


def safe_ne(a, b):
    """Safely compare two values for inequality.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.

    Example:
        >>> safe_ne(1, 2)
        True
        >>> safe_ne(1, 1)
        False
        >>> safe_ne(Var("x"), 1)
        None
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a != b)


def safe_lt(a, b):
    """Safely compare two values for less-than.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.

    Example:
        >>> safe_lt(1, 2)
        True
        >>> safe_lt(2, 1)
        False
        >>> safe_lt(Var("x"), 1)
        None
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a < b)


def safe_le(a, b):
    """Safely compare two values for less-than-or-equal.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a <= b)


def safe_gt(a, b):
    """Safely compare two values for greater-than.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a > b)


def safe_ge(a, b):
    """Safely compare two values for greater-than-or-equal.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True/False for static comparisons, None for dynamic comparisons.
    """
    a = _unwrap_constexpr(a)
    b = _unwrap_constexpr(b)
    if is_dynamic_value(a) or is_dynamic_value(b):
        return None
    return _unwrap_constexpr(a >= b)


# =============================================================================
# Safe Arithmetic Functions
# =============================================================================
# These functions preserve dynamic expressions in the result.


def safe_mul(a, b):
    """Safely multiply two values, preserving dynamic expressions.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        The product, which may be an Expr if either operand is dynamic.
        Returns the original value if multiplication is not supported.

    Example:
        >>> safe_mul(2, 3)
        6
        >>> safe_mul(Var("x"), 16)  # Returns Expr representing x * 16
        ( x * 16 )
    """
    # Handle Value types - they don't support arithmetic, return as-is
    Value = _get_value_type()
    if isinstance(a, Value):
        return a
    if isinstance(b, Value):
        return b

    return a * b


def safe_add(a, b):
    """Safely add two values, preserving dynamic expressions.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        The sum, which may be an Expr if either operand is dynamic.
    """
    # Handle Value types - they don't support arithmetic, return as-is
    Value = _get_value_type()
    if isinstance(a, Value):
        return a
    if isinstance(b, Value):
        return b

    return a + b


def safe_sub(a, b):
    """Safely subtract two values, preserving dynamic expressions.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        The difference, which may be an Expr if either operand is dynamic.
    """
    # Handle Value types - they don't support arithmetic, return as-is
    Value = _get_value_type()
    if isinstance(a, Value):
        return a
    if isinstance(b, Value):
        return b

    return a - b


def safe_div(a, b):
    """Safely divide two values, preserving dynamic expressions.

    Args:
        a: Dividend.
        b: Divisor.

    Returns:
        The quotient, which may be an Expr if either operand is dynamic.
    """
    # Handle Value types - they don't support arithmetic, return as-is
    Value = _get_value_type()
    if isinstance(a, Value):
        return a
    if isinstance(b, Value):
        return b

    return a // b


def safe_prod(values):
    """Compute product of values, handling dynamic expressions.

    Args:
        values: Iterable of values to multiply.

    Returns:
        The product, which may be an Expr if any value is dynamic.

    Example:
        >>> safe_prod([2, 3, 4])
        24
        >>> safe_prod([Var("x"), 16, 2])  # Returns Expr
    """
    result = 1
    for v in values:
        result = safe_mul(result, v)
    return result


# =============================================================================
# Symbolic Comparison Functions (using sympy)
# =============================================================================


def _to_sympy(expr):
    """Convert an expression to sympy for symbolic comparison.

    Returns:
        sympy expression, or None if conversion fails.
    """
    try:
        from sympy import sympify
        import re
        # Convert to string and parse with sympy
        expr_str = str(expr)
        # Handle %var style variable names (used in IR)
        # Replace %var with _var_ to make it valid Python/sympy identifier
        expr_str = re.sub(r'%(\w+)', r'_\1_', expr_str)
        return sympify(expr_str)
    except Exception:
        return None


def symbolic_eq(a, b):
    """Symbolically compare two values for equality using sympy.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True if definitely equal, False if definitely not equal, None if unknown.

    Example:
        >>> symbolic_eq(Var("m") / 16, Var("m"))
        False  # m/16 != m
    """
    # Both static - direct comparison
    if is_static_value(a) and is_static_value(b):
        return a == b

    try:
        from sympy import simplify
        sym_a = _to_sympy(a)
        sym_b = _to_sympy(b)

        if sym_a is None or sym_b is None:
            return None

        # Check if difference simplifies to 0
        diff = simplify(sym_a - sym_b)
        if diff == 0:
            return True
        # If diff contains symbols, we can't be sure
        if diff.free_symbols:
            return False  # Different symbolic expressions
        return False
    except Exception:
        return None


def symbolic_lt(a, b):
    """Symbolically compare if a < b using sympy.

    Assumes symbolic variables are positive.

    Args:
        a: First value to compare.
        b: Second value to compare.

    Returns:
        True if definitely a < b, False if definitely a >= b, None if unknown.

    Example:
        >>> symbolic_lt(Var("m") / 16, Var("m"))
        True   # m/16 < m (assuming m > 0)
    """
    # Both static - direct comparison
    if is_static_value(a) and is_static_value(b):
        return a < b

    try:
        from sympy import simplify, Symbol
        sym_a = _to_sympy(a)
        sym_b = _to_sympy(b)

        if sym_a is None or sym_b is None:
            return None

        # Compute ratio b/a to check if a < b
        # If a < b, then b/a > 1
        ratio = simplify(sym_b / sym_a)

        # If ratio is a constant > 1, then a < b
        if ratio.is_number:
            return float(ratio) > 1

        # Check if ratio simplifies to a constant times positive symbol
        # e.g., m / (m/16) = 16 > 1
        if not ratio.free_symbols:
            return float(ratio) > 1

        # For expressions like (m) / (m/16) = 16, the result is numeric
        ratio_simplified = simplify(ratio)
        if ratio_simplified.is_number:
            return float(ratio_simplified) > 1

        return None
    except Exception:
        return None


# =============================================================================
# ExprUtils - Unified Expr Utility Class
# =============================================================================


class ExprUtils:
    """Unified utility class for Expr/Var operations.

    All expression-related utilities are collected here for easy identification.
    Uses sympy as the calculation engine for consistency.

    Usage:
        from AGOPS.nnrt_l.types import ExprUtils

        # Check if expression contains a variable
        if ExprUtils.contains_var(offset, "iv0"):
            ...

        # Get all variables in expression
        vars = ExprUtils.get_vars(expr)

        # Simplify expression (returns Expr, not string)
        simplified = ExprUtils.simplify(expr)

        # Extract coefficient
        coef = ExprUtils.extract_coefficient(expr, "iv0")
    """

    @staticmethod
    def contains_var(expr, var_name: str) -> bool:
        """Check if an expression contains a specific variable.

        Args:
            expr: The expression to check (Expr, Var, int, float, or None)
            var_name: The variable name to search for (without % prefix)

        Returns:
            True if the expression contains the variable, False otherwise

        Example:
            >>> iv = Var("iv0")
            >>> ExprUtils.contains_var(iv * 256, "iv0")
            True
        """
        if expr is None:
            return False
        if isinstance(expr, (int, float)):
            return False

        Expr, Var, BracketExpr = _get_expr_types()

        if isinstance(expr, Var):
            return str(expr.label) == var_name

        if isinstance(expr, BracketExpr):
            return ExprUtils.contains_var(expr.expr_list, var_name)

        if isinstance(expr, Expr):
            return (ExprUtils.contains_var(expr.lop, var_name) or
                    ExprUtils.contains_var(expr.rop, var_name))

        return False

    @staticmethod
    def get_vars(expr) -> set:
        """Get all variable names in an expression.

        Args:
            expr: The expression to analyze

        Returns:
            Set of variable names (strings) found in the expression

        Example:
            >>> m, n = Var("m"), Var("n")
            >>> ExprUtils.get_vars(m * 256 + n)
            {"m", "n"}
        """
        if expr is None or isinstance(expr, (int, float)):
            return set()

        Expr, Var, BracketExpr = _get_expr_types()

        # Var - return its label
        if isinstance(expr, Var):
            return {str(expr.label)}

        # BracketExpr - unwrap and recurse
        if isinstance(expr, BracketExpr):
            return ExprUtils.get_vars(expr.expr_list)

        # Binary Expr
        if isinstance(expr, Expr):
            return ExprUtils.get_vars(expr.lop) | ExprUtils.get_vars(expr.rop)

        return set()

    @staticmethod
    def extract_coefficient(expr, var_name: str):
        """Extract the coefficient of a variable in a multiplication expression.

        Handles expressions like: coefficient * var, var * coefficient

        Args:
            expr: The expression to analyze
            var_name: The variable name to find coefficient for

        Returns:
            The integer coefficient if found, None otherwise

        Example:
            >>> iv = Var("iv0")
            >>> ExprUtils.extract_coefficient(256 * iv, "iv0")
            256
        """
        if expr is None or isinstance(expr, (int, float)):
            return None

        Expr, Var, BracketExpr = _get_expr_types()

        # Var inherits Expr and stores lop=self in expression.Var.__init__.
        # Handle it before generic Expr recursion to avoid self-recursive loops.
        if isinstance(expr, Var):
            return 1 if str(expr.label) == var_name else None

        # Unwrap BracketExpr
        if isinstance(expr, BracketExpr):
            return ExprUtils.extract_coefficient(expr.expr_list, var_name)

        # Check multiplication: coef * var or var * coef
        if isinstance(expr, Expr):
            if expr.op == '*':
                # Check: int * var
                if isinstance(expr.rop, Var) and str(expr.rop.label) == var_name:
                    return ExprUtils._get_static_int(expr.lop)
                # Check: var * int
                if isinstance(expr.lop, Var) and str(expr.lop.label) == var_name:
                    return ExprUtils._get_static_int(expr.rop)

            # Recurse into operands for nested expressions
            result = ExprUtils.extract_coefficient(expr.lop, var_name)
            if result is not None:
                return result
            return ExprUtils.extract_coefficient(expr.rop, var_name)

        return None

    @staticmethod
    def simplify(expr):
        """Simplify an expression using sympy, returning Expr object.

        Uses sympy for calculation while maintaining Expr/Var object types.

        Args:
            expr: The expression to simplify

        Returns:
            Simplified expression (Expr/Var object or static value)
            NEVER returns a string

        Example:
            >>> ExprUtils.simplify(0 + Var("iv0") * 256)
            BracketExpr(Expr(Var("iv0"), 256, '*'))
        """
        if is_static_value(expr):
            return expr

        try:
            from sympy import simplify as sympy_simplify

            sym_expr = _to_sympy(expr)
            if sym_expr is None:
                return expr

            simplified = sympy_simplify(sym_expr)
            result = ExprUtils._from_sympy(simplified)

            return result if result is not None else expr
        except Exception:
            return expr

    @staticmethod
    def is_static(expr) -> bool:
        """Check if expression is a static value (int/float)."""
        return is_static_value(expr)

    @staticmethod
    def is_dynamic(expr) -> bool:
        """Check if expression is dynamic (contains variables)."""
        return is_dynamic_value(expr)

    @staticmethod
    def _get_static_int(val):
        """Internal: Get integer value from static types only."""
        if isinstance(val, int):
            return val
        if hasattr(val, 'value') and isinstance(val.value, int):
            return val.value
        return None

    @staticmethod
    def _from_sympy(sym_expr):
        """Internal: Convert sympy expression back to Expr/Var object."""
        from sympy import Mul
        import re

        Expr, Var, _ = _get_expr_types()

        # Handle constants
        if sym_expr.is_number:
            if sym_expr.is_Integer:
                return int(sym_expr)
            return float(sym_expr)

        # Handle single symbol (Var)
        if sym_expr.is_Symbol:
            name = str(sym_expr)
            name = re.sub(r'^_(\w+)_$', r'\1', name)
            return Var(name)

        # Handle Add: a + b + c
        if sym_expr.is_Add:
            args = list(sym_expr.args)
            result = ExprUtils._from_sympy(args[0])
            for arg in args[1:]:
                # Check for negative terms (represented as Mul(-1, x))
                if isinstance(arg, Mul) and arg.args[0] == -1:
                    inner = ExprUtils._from_sympy(-arg)
                    result = result - inner
                else:
                    converted = ExprUtils._from_sympy(arg)
                    result = result + converted
            return result

        # Handle Mul: a * b * c
        if sym_expr.is_Mul:
            args = list(sym_expr.args)
            # Handle negation: -1 * x
            if args[0] == -1:
                inner = ExprUtils._from_sympy(Mul(*args[1:]))
                # Return negated expression
                return Expr('', inner, '-')
            result = ExprUtils._from_sympy(args[0])
            for arg in args[1:]:
                result = result * ExprUtils._from_sympy(arg)
            return result

        # Handle Pow
        if sym_expr.is_Pow:
            base = ExprUtils._from_sympy(sym_expr.base)
            exp = ExprUtils._from_sympy(sym_expr.exp)
            if isinstance(exp, int) and exp == -1:
                return Expr(1, base, '/')
            return base ** exp

        # Fallback: return original
        return sym_expr
