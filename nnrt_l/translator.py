"""
Translator module for converting Python AST to IR.

This module provides the Translator class which visits Python AST nodes
and generates corresponding IR representations.
"""

import ast
import re
from types import ModuleType
from typing import Any, Dict, List, Optional, Tuple, Union

from . import ir
from . import types as ty

# =============================================================================
# Constants
# =============================================================================

_CONDITION_TYPES = {bool, int, type(None)}

# =============================================================================
# Helper Functions
# =============================================================================


def _is_lychee_tensor(obj: Any) -> bool:
    """Check if object is a Lychee Tensor."""
    return isinstance(obj, ty.Tensor)


def _is_constexpr(obj: Any) -> bool:
    """Check if object is a constant expression."""
    return isinstance(obj, ty.constexpr)


def _is_dynamic_expr(obj: Any) -> bool:
    """Check if object is a dynamic expression (Var, Expr, etc.)."""
    # Check for Var type
    if hasattr(obj, 'label'):  # Var has a label attribute
        return True
    # Check for expression types with op attribute
    if hasattr(obj, 'op') and hasattr(obj, 'lop'):
        return True
    # Check for bracket expressions
    if hasattr(obj, 'expr_list'):
        return True
    return False


def _is_list_like(obj: Any) -> bool:
    """Check if object is list-like (list or tuple)."""
    return isinstance(obj, (list, tuple))


def _unwrap_if_constexpr(obj: Any) -> Any:
    """Unwrap constexpr value if applicable."""
    return obj.value if isinstance(obj, ty.constexpr) else obj


# =============================================================================
# Context Managers
# =============================================================================


class EnterSubRegion:
    """
    Context manager for entering a sub-region during IR generation.
    
    Records and restores the scope and local definitions when entering
    and exiting a nested region (e.g., for loops, if statements).
    """

    def __init__(self, generator: "Translator"):
        self.generator = generator
        self.liveins: Dict[str, Any] = {}
        self.prev_defs: Dict[str, Any] = {}
        self.insert_block = None
        self.insert_point = None

    def __enter__(self) -> Tuple[Dict[str, Any], Any]:
        """Record current scope state and return liveins and insert block."""
        self.liveins = self.generator.lscope.copy()
        self.prev_defs = self.generator.local_defs.copy()
        self.generator.local_defs = {}
        self.insert_block = self.generator.builder.get_insertion_block()
        self.insert_point = self.generator.builder.get_insertion_point()
        return self.liveins, self.insert_block

    def __exit__(self, *args, **kwargs) -> None:
        """Restore previous scope state."""
        self.generator.builder.restore_insertion_point(self.insert_point)
        # Restore current_block to the block before entering the sub-region
        # This is critical for correct placement of statements after control flow
        self.generator.builder.set_insertion_point_to_end(self.insert_block)
        self.generator.lscope = self.liveins
        self.generator.local_defs = self.prev_defs


# =============================================================================
# Translator Class
# =============================================================================


class Translator(ast.NodeVisitor):
    """
    AST to IR Translator.
    
    Visits Python AST nodes and generates corresponding IR representations
    for the NNRT-L compiler.
    """

    # -------------------------------------------------------------------------
    # Class-level Constants
    # -------------------------------------------------------------------------

    BUILTIN_NAMESPACE = {
        func.__name__: func 
        for func in (len, list, range, float, int, isinstance, getattr)
    }

    METHOD_NAME_FOR_UNARY_OP = {
        ast.USub: "__neg__",
        ast.UAdd: "__pos__",
        ast.Not: "__not__",
        ast.Invert: "__invert__",
    }

    METHOD_NAME_FOR_BIN_OP = {
        ast.Add: "__add__",
        ast.Sub: "__sub__",
        ast.Mult: "__mul__",
        ast.Div: "__truediv__",
        ast.FloorDiv: "__floordiv__",
        ast.Mod: "__mod__",
        ast.Pow: "__pow__",
        ast.LShift: "__lshift__",
        ast.RShift: "__rshift__",
        ast.BitAnd: "__and__",
        ast.BitOr: "__or__",
        ast.BitXor: "__xor__",
    }

    METHOD_NAME_FOR_COMP_OP = {
        ast.Eq: "__eq__",
        ast.NotEq: "__ne__",
        ast.Lt: "__lt__",
        ast.LtE: "__le__",
        ast.Gt: "__gt__",
        ast.GtE: "__ge__",
    }

    # -------------------------------------------------------------------------
    # Initialization
    # -------------------------------------------------------------------------

    def __init__(
        self,
        prototype: ty.FuncType,
        gscope: Dict[str, Any],
        function_name: str,
        constants: Optional[Dict[str, Any]] = None,
    ):
        self.builder = ir.builder()
        self.module = self.builder.create_module()
        self.prototype = prototype
        self.constants = constants or {}
        self.gscope = gscope
        self.lscope: Dict[str, Any] = {}
        self.function_name = function_name
        self.cur_node: Optional[ast.AST] = None
        self.fn = None
        self.dereference_name = self._define_name_lookup()
        self.symbol_table: Dict[str, Any] = {}
        self.local_defs: Dict[str, Any] = {}
        self.scf_stack: List[ast.AST] = []

    def visit(self, node: Optional[ast.AST]) -> Any:
        """Visit an AST node and return the result."""
        if node is None:
            return

        self.cur_node = node
        return super().visit(node)

    def _define_name_lookup(self):
        def local_lookup(name, absent):
            return self.lscope.get(name, absent)

        def global_lookup(name, absent):
            val = self.gscope.get(name, absent)
            if (val is absent
                    or name in self.BUILTIN_NAMESPACE
                    or type(val) == ModuleType
                    or isinstance(val, ty.ExecFunc)
                    or getattr(val, "__nnrt_builtin__", False)
                    or getattr(val, "__module__", "").startswith("nnrt_l")
                    ):
                return val

        absent_marker = object()

        def name_lookup(name):
            absent = absent_marker
            for lookup_function in local_lookup, global_lookup, self.BUILTIN_NAMESPACE.get:
                value = lookup_function(name, absent)
                if value is not absent:
                    return value
            raise NameError(f'{name} is not defined')

        return name_lookup

    def set_value(self, name: str, value: Any) -> None:
        """Set a value in local scope and local definitions."""
        self.lscope[name] = value
        self.local_defs[name] = value

    # -------------------------------------------------------------------------
    # Statement Visitors
    # -------------------------------------------------------------------------

    def visit_compound_stmt(self, stmts: Union[ast.AST, List[ast.AST]]) -> None:
        """Visit a compound statement (list of statements)."""
        if not _is_list_like(stmts):
            stmts = [stmts]

        for stmt in stmts:
            self.visit(stmt)

            if isinstance(stmt, ast.Return):
                break

    def visit_With(self, node: ast.With) -> None:
        """Visit with statement node."""
        for item in node.items:
            self.visit(item)
        for stmt in node.body:
            self.visit(stmt)

    def visit_withitem(self, node: ast.withitem) -> None:
        """Visit with item node."""
        target = self.visit(node.optional_vars)
        value = self.visit(node.context_expr)
        self.set_value(target, value)

    def visit_List(self, node: ast.List) -> List[Any]:
        """Visit list node."""
        _ = self.visit(node.ctx)  # Visit ctx for completeness
        return [self.visit(elt) for elt in node.elts]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Visit function definition node."""
        arg_names, _ = self.visit(node.args)
        if arg_names[0] == 'self':
            arg_names = arg_names[1:]

        if self.fn:
            raise ValueError("unsupport nested function defined")

        self.fn = self.builder.create_function(self.function_name, self.prototype)

        entry_block = self.fn.add_entry_block()

        # Get argument Values from the function (SSA style)
        arg_values = []
        idx = 0
        for arg_name in arg_names:
            if arg_name not in self.constants:
                # Use fn.args() to get the Value object for each argument
                arg_values.append(self.fn.args(idx))
                idx += 1

        insert_point = self.builder.get_insertion_block()
        for arg_name, arg_value in zip(arg_names, arg_values):
            self.set_value(arg_name, arg_value)

        for c_name, c_value in self.constants.items():
            cst = c_value
            if not isinstance(c_value, ty.constexpr):
                cst = ty.constexpr(cst)
            self.set_value(c_name, cst)

        self.builder.set_insertion_point_to_start(entry_block)
        self.visit_compound_stmt(node.body)

        if insert_point:
            self.builder.set_insertion_point_to_end(insert_point)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Visit assignment node."""
        names = self.visit(node.targets[0])

        try:
            values = self.visit(node.value)
        except Exception as e:
            raise RuntimeError(f"{ast.dump(node)} - translator error: {e}") from e

        if not _is_list_like(names):
            names = [names]
        if not _is_list_like(values):
            values = [values]

        for name, value in zip(names, values):
            self.set_value(name, value)

    def visit_Name(self, node: ast.Name) -> Any:
        """Visit name node."""
        if isinstance(node.ctx, ast.Store):
            return node.id
        return self.dereference_name(node.id)

    def visit_Tuple(self, node: ast.Tuple) -> List[Any]:
        """Visit tuple node."""
        return [self.visit(e) for e in node.elts]

    # -------------------------------------------------------------------------
    # Expression Visitors
    # -------------------------------------------------------------------------

    def _apply_binary_method(self, method_name: str, lhs: Any, rhs: Any) -> Any:
        """Apply binary method to operands, handling tensor operations."""
        if _is_lychee_tensor(lhs):
            return getattr(lhs, method_name)(rhs, _builder=self.builder)
        if _is_lychee_tensor(rhs):
            reverse_method_name = re.sub(r"__(.*)__", r"__r\1__", method_name)
            return getattr(rhs, reverse_method_name)(lhs, _builder=self.builder)

        # Unwrap constexpr for binary operations with dynamic expressions (e.g., Var)
        # This ensures proper operator dispatch when mixing constexpr with Var/Expr
        lhs_val = _unwrap_if_constexpr(lhs)
        rhs_val = _unwrap_if_constexpr(rhs)

        # Auto-extract Value.type for comparison operations
        # This allows user code to write `tid == 0` instead of `tid.type == 0`
        # where tid is a Value with Var type (from GetTileId)
        if isinstance(lhs_val, ir.Value):
            lhs_val = lhs_val.get_type()
        if isinstance(rhs_val, ir.Value):
            rhs_val = rhs_val.get_type()

        # If both are static values, perform arithmetic on unwrapped values
        if isinstance(lhs_val, (int, float)) and isinstance(rhs_val, (int, float)):
            # Use unwrapped values for arithmetic (handles int <op> constexpr cases)
            return getattr(lhs_val, method_name)(rhs_val)

        # Otherwise, use unwrapped values to allow proper operator dispatch.
        # Important: direct magic-method calls bypass Python's automatic reverse-op
        # fallback, so we must explicitly retry rhs.__r*__ when lhs returns
        # NotImplemented (e.g., int.__add__(Expr) for symbolic addresses).
        result = getattr(lhs_val, method_name)(rhs_val)
        if result is not NotImplemented:
            return result

        reverse_method_name = re.sub(r"__(.*)__", r"__r\1__", method_name)
        reverse_method = getattr(rhs_val, reverse_method_name, None)
        if reverse_method is not None:
            reverse_result = reverse_method(lhs_val)
            if reverse_result is not NotImplemented:
                return reverse_result

        return result

    def _eval_index_expr(self, expr: Any) -> Any:
        """Simplify/evaluate index-related expressions when possible.

        This canonicalizes expressions used by subscript lowering (offset/size),
        so expressions like ``iv + 1 - iv`` can collapse to ``1`` at compile time.
        """
        value = _unwrap_if_constexpr(expr)
        simplified = ty.ExprUtils.simplify(value)
        if isinstance(simplified, (int, float)):
            return ty.constexpr(simplified)
        return simplified

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        """Visit binary operation node."""
        lhs = self.visit(node.left)
        rhs = self.visit(node.right)
        method_name = self.METHOD_NAME_FOR_BIN_OP.get(type(node.op))
        return self._apply_binary_method(method_name, lhs, rhs)

    def visit_Constant(self, node: ast.Constant) -> ty.constexpr:
        """Visit constant node."""
        return ty.constexpr(node.value)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        """Visit unary operation node."""
        operand = self.visit(node.operand)
        fn = self.METHOD_NAME_FOR_UNARY_OP.get(type(node.op))
        if fn is None:
            raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")
        if _is_lychee_tensor(operand):
            return getattr(operand, fn)(_builder=self.builder)
        return getattr(operand, fn)()

    def visit_keyword(self, node: ast.keyword) -> Tuple[str, Any]:
        """Visit keyword argument node."""
        return node.arg, self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> Any:
        """Visit function call node."""
        fn = _unwrap_if_constexpr(self.visit(node.func))
        kws = dict(self.visit(keyword) for keyword in node.keywords)
        args = [self.visit(arg) for arg in node.args]

        if ty.is_builtin(fn):
            extra_kwargs = dict(_builder=self.builder)
            return fn(*args, **extra_kwargs, **kws)

        return fn(*args, **kws)

    def visit_arguments(self, node: ast.arguments) -> Tuple[List[str], Optional[str]]:
        """Visit function arguments node."""
        arg_names = [self.visit(arg) for arg in node.args]
        kwarg_names = self.visit(node.kwarg)
        return arg_names, kwarg_names

    def visit_arg(self, node: ast.arg) -> str:
        """Visit single argument node."""
        ast.NodeVisitor.generic_visit(self, node)
        return node.arg

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        """Visit attribute access node."""
        lhs = self.visit(node.value)
        # Unwrap constexpr to access attributes on the wrapped object
        if isinstance(lhs, ty.constexpr):
            lhs = lhs.value
        if isinstance(lhs, ir.Value):
            tensor_type = lhs.get_type()

            # For value-member function calls like `v.reshape(...)`, bind the
            # method to the SSA value (lhs) instead of the Python Tensor type.
            class_method = getattr(type(tensor_type), node.attr, None)
            if callable(class_method):
                def value_bound_method(*args, **kwargs):
                    return class_method(lhs, *args, **kwargs)

                if ty.is_builtin(class_method):
                    setattr(value_bound_method, "__db_l_builtin__", True)
                if getattr(class_method, "__nnrtl_builtin__", False):
                    setattr(value_bound_method, "__nnrtl_builtin__", True)
                return value_bound_method

            return getattr(tensor_type, node.attr)
        return getattr(lhs, node.attr)

    def visit_Slice(self, node: ast.Slice) -> slice:
        """Visit slice node."""
        lower = self.visit(node.lower) if node.lower else None
        upper = self.visit(node.upper) if node.upper else None
        step = self.visit(node.step) if node.step else None
        return slice(lower, upper, step)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        """Visit subscript node."""
        assert isinstance(node.ctx, ast.Load), "Only Load context supported for subscript"
        lhs = self.visit(node.value)
        slices = self.visit(node.slice)

        # Handle ir.Value subscript access by creating a subview operation.
        if isinstance(lhs, ir.Value):
            tensor_type = lhs.get_type()
            shape = tensor_type.shape
            rank = len(shape)
            indices = slices if isinstance(slices, list) else [slices]

            # Support Ellipsis by expanding it to full slices.
            ellipsis_index = None
            normalized_indices = []
            for i, idx in enumerate(indices):
                raw_idx = _unwrap_if_constexpr(idx)
                if raw_idx is Ellipsis:
                    if ellipsis_index is not None:
                        raise NotImplementedError("Multiple ellipsis in subscript are not supported")
                    ellipsis_index = i
                    normalized_indices.append(Ellipsis)
                else:
                    normalized_indices.append(idx)

            if ellipsis_index is not None:
                fixed_dims = len(normalized_indices) - 1
                fill_dims = rank - fixed_dims
                if fill_dims < 0:
                    raise ValueError(
                        f"Too many indices for tensor of rank {rank}: {normalized_indices}"
                    )
                normalized_indices = (
                    normalized_indices[:ellipsis_index]
                    + [slice(None, None, None)] * fill_dims
                    + normalized_indices[ellipsis_index + 1:]
                )

            if len(normalized_indices) > rank:
                raise ValueError(
                    f"Too many indices for tensor of rank {rank}: {normalized_indices}"
                )
            if len(normalized_indices) < rank:
                normalized_indices += [slice(None, None, None)] * (rank - len(normalized_indices))

            offsets = []
            sizes = []
            squeeze_dims = []
            for dim, index in enumerate(normalized_indices):
                if isinstance(index, slice):
                    start = index.start if index.start is not None else ty.constexpr(0)
                    stop = index.stop if index.stop is not None else shape[dim]
                    start = self._eval_index_expr(start)
                    stop = self._eval_index_expr(stop)
                    step = index.step
                    step_val = _unwrap_if_constexpr(step) if step is not None else None
                    if step_val not in (None, 1):
                        raise NotImplementedError(
                            "Subscript step is not supported for IR Value tensors"
                        )
                    offsets.append(start)
                    if index.start is None and index.stop is None:
                        sizes.append(shape[dim])
                    else:
                        size_expr = self._apply_binary_method("__sub__", stop, start)
                        sizes.append(self._eval_index_expr(size_expr))
                    continue

                index_val = _unwrap_if_constexpr(index)
                if index_val is None:
                    raise NotImplementedError(
                        "None/newaxis in subscript is not supported for IR Value tensors"
                    )
                offsets.append(self._eval_index_expr(index))
                sizes.append(ty.constexpr(1))
                squeeze_dims.append(dim)

            subview_result = self.builder.create_subview(lhs, offsets, sizes)

            # Integer indexing squeezes that dimension.
            if squeeze_dims:
                new_shape = [sizes[i] for i in range(rank) if i not in squeeze_dims]
                if new_shape:
                    return self.builder.create_reshape(subview_result, new_shape)
            return subview_result

        return lhs[slices]

    def _static_truth_value(self, value: Any) -> Optional[bool]:
        """Return static truth value if it can be determined, otherwise None."""
        unwrapped = _unwrap_if_constexpr(value)
        if isinstance(unwrapped, tuple(_CONDITION_TYPES)):
            return bool(unwrapped)
        return None

    def _combine_bool_values(self, lhs: Any, rhs: Any, is_and: bool) -> Any:
        """Combine two values with logical and/or semantics for dynamic expressions."""
        lhs_val = _unwrap_if_constexpr(lhs)
        rhs_val = _unwrap_if_constexpr(rhs)
        logical_method = "logical_and" if is_and else "logical_or"
        method = "__and__" if is_and else "__or__"
        reverse_method = "__rand__" if is_and else "__ror__"

        if hasattr(lhs_val, logical_method):
            return getattr(lhs_val, logical_method)(rhs_val)
        if hasattr(lhs_val, method):
            return getattr(lhs_val, method)(rhs_val)
        if hasattr(rhs_val, reverse_method):
            return getattr(rhs_val, reverse_method)(lhs_val)
        op_name = "and" if is_and else "or"
        raise NotImplementedError(
            f"Unsupported bool operation '{op_name}' for types "
            f"{type(lhs_val).__name__} and {type(rhs_val).__name__}"
        )

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        """Visit boolean operation node (and/or) with Python short-circuit semantics."""
        if not node.values:
            raise ValueError("BoolOp must contain at least one value")

        if isinstance(node.op, ast.And):
            is_and = True
        elif isinstance(node.op, ast.Or):
            is_and = False
        else:
            raise NotImplementedError(f"Unsupported bool operator: {type(node.op).__name__}")

        result = self.visit(node.values[0])
        for value_node in node.values[1:]:
            static_truth = self._static_truth_value(result)

            # Python short-circuit behavior for static lhs.
            if static_truth is not None:
                if is_and and not static_truth:
                    return ty.constexpr(_unwrap_if_constexpr(result))
                if not is_and and static_truth:
                    return ty.constexpr(_unwrap_if_constexpr(result))
                result = self.visit(value_node)
                continue

            rhs = self.visit(value_node)
            result = self._combine_bool_values(result, rhs, is_and)

        result_val = _unwrap_if_constexpr(result)
        if isinstance(result_val, tuple(_CONDITION_TYPES)):
            return ty.constexpr(result_val)
        return result

    def visit_For(self, node: ast.For) -> None:
        """Visit for loop node."""
        iterator_class = self.visit(node.iter.func)
        iter_args = [self.visit(arg) for arg in node.iter.args]

        if iterator_class is ty.static_range:
            # Compile-time unrolling: expand the loop body directly without scf.for.
            lb = _unwrap_if_constexpr(iter_args[0] if len(iter_args) > 1 else ty.constexpr(0))
            ub = _unwrap_if_constexpr(iter_args[1] if len(iter_args) > 1 else iter_args[0])
            step = _unwrap_if_constexpr(iter_args[2] if len(iter_args) > 2 else ty.constexpr(1))

            for i in range(lb, ub, step):
                self.set_value(node.target.id, ty.constexpr(i))
                self.visit_compound_stmt(node.body)
            return

        if iterator_class is range:
            lb = iter_args[0] if len(iter_args) > 1 else ty.constexpr(0)
            ub = iter_args[1] if len(iter_args) > 1 else iter_args[0]
            step = iter_args[2] if len(iter_args) > 2 else ty.constexpr(1)
        else:
            raise NotImplementedError(f"Unsupported iterator class: {iterator_class.__name__}")

        # Unwrap constexpr values for bounds
        lb_val = _unwrap_if_constexpr(lb)
        ub_val = _unwrap_if_constexpr(ub)
        step_val = _unwrap_if_constexpr(step)

        # If bounds are static and loop will never execute, skip generating the for node
        if (isinstance(lb_val, (int, float)) and isinstance(ub_val, (int, float))
            and ub_val <= lb_val):
            # Loop will never execute, skip it entirely
            return

        # Only wrap static values with constexpr; preserve dynamic expressions as-is
        if not _is_dynamic_expr(ub_val):
            ub = ty.constexpr(ub_val) if isinstance(ub_val, (int, float)) else ub_val
        else:
            ub = ub_val  # Keep dynamic expression (Var, Expr, BracketExpr)

        if not _is_dynamic_expr(lb_val):
            lb = ty.constexpr(lb_val) if isinstance(lb_val, (int, float)) else lb_val
        else:
            lb = lb_val

        if not _is_dynamic_expr(step_val):
            step = ty.constexpr(step_val) if isinstance(step_val, (int, float)) else step_val
        else:
            step = step_val

        with EnterSubRegion(self) as sr:
            liveins, _insert_block = sr
            for_op = self.builder.create_for_op(lb, ub, step)
            self.scf_stack.append(node)
            self.builder.set_insertion_point_to_start(for_op.get_body())
            self.lscope = liveins.copy()
            self.local_defs = {}
            real_iv = for_op.get_induction_var()
            self.set_value(node.target.id, real_iv)
            self.visit_compound_stmt(node.body)
            self.scf_stack.pop()
            current_block = self.builder.get_insertion_block()
            if not current_block.has_terminator():
                self.builder.create_yield_op([])

        if node.orelse:
            raise NotImplementedError("else clause after for loop is not supported")

    def visit_Compare(self, node: ast.Compare) -> Any:
        """Visit comparison operation node."""
        if not (len(node.comparators) == 1 and len(node.ops) == 1):
            raise NotImplementedError(f"Unsupported multiple comparison: {node.ops}")

        lhs = self.visit(node.left)
        rhs = self.visit(node.comparators[0])
        lhs_value = _unwrap_if_constexpr(lhs)
        rhs_value = _unwrap_if_constexpr(rhs)
        
        if isinstance(node.ops[0], ast.Is):
            return ty.constexpr(lhs_value is rhs_value)
        if isinstance(node.ops[0], ast.IsNot):
            return ty.constexpr(lhs_value is not rhs_value)

        method_name = self.METHOD_NAME_FOR_COMP_OP.get(type(node.ops[0]))
        if method_name is None:
            raise NotImplementedError(f"Unsupported comparison operator: {type(node.ops[0]).__name__}")

        return self._apply_binary_method(method_name, lhs, rhs)

    # -------------------------------------------------------------------------
    # Control Flow Visitors
    # -------------------------------------------------------------------------

    def visit_if_scf(self, cond: Any, node: ast.If) -> None:
        """Visit an if statement inside a structured control flow region (e.g., for loop).

        Args:
            cond: The condition value (a tensor or IR value)
            node: The AST If node
        """
        has_else = len(node.orelse) > 0

        with EnterSubRegion(self) as sr:
            liveins, _insert_block = sr
            if_op = self.builder.create_if_op(cond, has_else)
            self.scf_stack.append(node)

            # Visit then branch
            self.builder.set_insertion_point_to_start(if_op.get_then_block())
            self.lscope = liveins.copy()
            self.local_defs = {}
            self.visit_compound_stmt(node.body)
            then_block = self.builder.get_insertion_block()
            if not then_block.has_terminator():
                self.builder.create_yield_op([])

            # Visit else branch if present
            if has_else:
                self.builder.set_insertion_point_to_start(if_op.get_else_block())
                self.lscope = liveins.copy()
                self.local_defs = {}
                self.visit_compound_stmt(node.orelse)
                else_block = self.builder.get_insertion_block()
                if not else_block.has_terminator():
                    self.builder.create_yield_op([])

            self.scf_stack.pop()

    def visit_if_top_level(self, cond: Any, node: ast.If) -> None:
        """Visit an if statement at top level (outside structured control flow).

        Args:
            cond: The condition value (a tensor or IR value)
            node: The AST If node
        """
        # For top-level if with tensor condition, treat same as scf if
        self.visit_if_scf(cond, node)

    def visit_If(self, node: ast.If) -> None:
        cond = self.visit(node.test)
        if _is_lychee_tensor(cond) or _is_dynamic_expr(cond):
            # Dynamic condition - generate IR If node
            if self.scf_stack:
                self.visit_if_scf(cond, node)
            else:
                self.visit_if_top_level(cond, node)
        else:
            # Static condition - evaluate at Python level
            cond = _unwrap_if_constexpr(cond)
            if not isinstance(cond, (bool, int, type(None))):
                raise ValueError(f"Condition must be a boolean, integer, or None, got {type(cond)}")
            if cond:
                self.visit_compound_stmt(node.body)
            else:
                self.visit_compound_stmt(node.orelse)

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        """Handle ternary expression: body if test else orelse."""
        cond = self.visit(node.test)
        cond = _unwrap_if_constexpr(cond)
        if isinstance(cond, (bool, int)):
            return self.visit(node.body) if cond else self.visit(node.orelse)
        raise NotImplementedError(
            "Dynamic conditions in ternary expressions are not supported. "
            "Use static_range for compile-time branching."
        )


# =============================================================================
# Module-level Functions
# =============================================================================


def ast_to_ir(func, specialization) -> Any:
    """
    Convert a Python function AST to IR representation.
    
    Args:
        func: The function to translate.
        specialization: Specialization containing signature and constants.
    
    Returns:
        The generated IR module.
    """
    arg_types = list(specialization.signature.values())
    func_type = ty.FuncType(arg_types)
    function_name = func.repr(specialization)
    gscope = func.__globals__.copy()

    translator = Translator(func_type, gscope, function_name, specialization.constants)

    try:
        translator.visit(func.parse())
    except Exception as e:
        raise RuntimeError(f"Translation failed: {e}") from e

    return translator.module
