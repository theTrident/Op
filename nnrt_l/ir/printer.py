"""MLIR-style IR Printer for NNRT-L.

This module provides a clean, configurable IR printer that follows MLIR conventions.
It uses a visitor pattern to handle different operation types and maintains proper
indentation state without global variables.

Usage:
    from AGOPS.nnrt_l.ir.printer import IRPrinter

    printer = IRPrinter()
    ir_text = printer.print(module)
    print(ir_text)

    # Or with options
    printer = IRPrinter(indent_width=4, print_debug_info=True)
    ir_text = printer.print(module)
"""

from io import StringIO
from typing import Any, List, Optional, Union

from ..types import dtype as ty
from ..types.contiguity import is_row_major_contiguous
from .value import Value, ConstantValue
from .asm_state import AsmState


class PrinterOptions:
    """Configuration options for IR printing."""

    def __init__(
        self,
        indent_width: int = 2,
        print_debug_info: bool = False,
        print_value_types: bool = True,
        print_barrier_info: bool = True,
        use_generic_op_form: bool = False,
    ):
        """
        Args:
            indent_width: Number of spaces per indentation level.
            print_debug_info: Whether to print debug information (source locations, etc.).
            print_value_types: Whether to print value types in definitions.
            print_barrier_info: Whether to print sb/wb barrier information.
            use_generic_op_form: Use generic op form (verbose) instead of custom syntax.
        """
        self.indent_width = indent_width
        self.print_debug_info = print_debug_info
        self.print_value_types = print_value_types
        self.print_barrier_info = print_barrier_info
        self.use_generic_op_form = use_generic_op_form


class IRPrinter:
    """MLIR-style IR printer with proper state management.

    This printer uses a visitor pattern to handle different operation types.
    It maintains indentation state internally without global variables.

    Following MLIR design, SSA names are dynamically allocated during printing
    by AsmState, not stored in Values. Operations can suggest names via
    get_asm_result_names() interface.
    """

    def __init__(self, options: Optional[PrinterOptions] = None):
        """
        Args:
            options: Printing options. If None, uses defaults.
        """
        self.options = options or PrinterOptions()
        self._indent_level = 0
        self._output = StringIO()
        self._asm_state: Optional[AsmState] = None

    def print(self, op: Any, asm_state: Optional[AsmState] = None) -> str:
        """Print an IR operation to string.

        Args:
            op: The operation to print (Module, Func, etc.)
            asm_state: Optional AsmState for SSA name allocation.
                       If None, a new AsmState is created.

        Returns:
            String representation of the IR.
        """
        self._indent_level = 0
        self._output = StringIO()
        self._asm_state = asm_state or AsmState()
        self._print_op(op)
        return self._output.getvalue()

    def _get_value_name(self, value: Value) -> str:
        """Get SSA name for a value using AsmState.

        Args:
            value: The Value to get a name for

        Returns:
            The SSA name (without % prefix)
        """
        # Handle ConstantValue specially - use "c{id}" format
        if isinstance(value, ConstantValue):
            return f"c{value._constant_id}"
        return self._asm_state.get_value_name(value)

    # =========================================================================
    # Internal Helper Methods
    # =========================================================================

    def _indent(self) -> str:
        """Get current indentation string."""
        return " " * (self._indent_level * self.options.indent_width)

    def _inc_indent(self) -> None:
        """Increase indentation level."""
        self._indent_level += 1

    def _dec_indent(self) -> None:
        """Decrease indentation level."""
        self._indent_level = max(0, self._indent_level - 1)

    def _write(self, text: str) -> None:
        """Write text to output."""
        self._output.write(text)

    def _writeln(self, text: str = "") -> None:
        """Write text with newline."""
        self._output.write(text + "\n")

    def _write_indent(self, text: str = "") -> None:
        """Write text with current indentation."""
        self._output.write(self._indent() + text)

    def _write_indentln(self, text: str = "") -> None:
        """Write text with indentation and newline."""
        self._output.write(self._indent() + text + "\n")

    # =========================================================================
    # Value/Type Formatting
    # =========================================================================

    def _format_value(self, value: Any) -> str:
        """Format a value for printing."""
        if value is None:
            return "none"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, ty.constexpr):
            return str(value.value)
        if isinstance(value, ConstantValue):
            return str(value.get_constant())
        if isinstance(value, Value):
            return f"%{self._get_value_name(value)}"
        if hasattr(value, 'label'):  # Var type
            return f"%{value.label}"
        return str(value)

    def _format_tensor(self, tensor: Any) -> str:
        """Format tensor reference (just the name).

        If the tensor has been converted to a KL operation (has kl_value attribute),
        use the KL SSA name instead of the original High-IR name.
        """
        if tensor is None:
            return "none"
        # Check if this High-IR Value has been converted to a KL operation
        # If so, use the KL SSA name
        kl_value = getattr(tensor, 'kl_value', None)
        if kl_value is not None and isinstance(kl_value, Value):
            return f"%{self._get_value_name(kl_value)}"
        if isinstance(tensor, Value):
            return f"%{self._get_value_name(tensor)}"
        return f"%{tensor}"

    def _format_type(self, tensor_type: Any) -> str:
        """Format a tensor type."""
        # Check for KlTensorType first
        from .kl.types import KlTensorType
        if isinstance(tensor_type, KlTensorType):
            return self._format_kl_tensor_type(tensor_type, include_strides=False)
        # GetTileId/GetTileNum use ty.Var as a symbolic carrier in Value.type.
        # For textual IR, print the underlying scalar dtype instead of the symbol name.
        if isinstance(tensor_type, ty.Var):
            dtype = getattr(tensor_type, "dtype", None)
            return str(dtype) if dtype is not None else "index"
        if hasattr(tensor_type, 'format_full'):
            return tensor_type.format_full()
        if hasattr(tensor_type, 'shape'):
            shape_str = "x".join(str(s) for s in tensor_type.shape)
            return f"tensor<{shape_str}>"
        return str(tensor_type)

    def _format_value_with_type(self, value: Value) -> str:
        """Format a value with its type (for definitions)."""
        name_str = f"%{self._get_value_name(value)}"
        # Handle both 'type' and 'dtype' attributes (Var uses dtype)
        value_type = getattr(value, 'type', None) or getattr(value, 'dtype', None)
        type_str = self._format_type(value_type)
        return f"{name_str}: {type_str}"

    def _format_list(self, items: Any, formatter=None) -> str:
        """Format a list of items."""
        if formatter is None:
            formatter = self._format_value
        if not isinstance(items, (list, tuple)):
            items = [items]
        return "[" + ", ".join(formatter(item) for item in items) + "]"

    def _format_scalar_or_list(self, value: Any) -> str:
        """Format a scalar or list/tuple attribute consistently."""
        if isinstance(value, (list, tuple)):
            return self._format_list(value)
        return self._format_value(value)

    def _format_symbolic_type_alias(self, value: Value) -> str:
        """Format an optional symbolic alias carried in Value.type (e.g. lid)."""
        value_type = getattr(value, "type", None) or getattr(value, "dtype", None)
        if isinstance(value_type, ty.Var):
            return f", symbol = %{value_type.label}"
        return ""

    def _format_attr_dict(self, attrs: dict) -> str:
        """Format an attribute dictionary."""
        parts = []
        for key, value in attrs.items():
            if isinstance(value, str):
                parts.append(f'{key} = "{value}"')
            elif isinstance(value, bool):
                parts.append(f'{key} = {"true" if value else "false"}')
            elif isinstance(value, (list, tuple)):
                parts.append(f'{key} = {self._format_list(value)}')
            else:
                parts.append(f'{key} = {self._format_value(value)}')
        return ", ".join(parts)

    def _format_attr_value(self, value) -> str:
        """Format an attribute value for KL-IR printing."""
        if isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, int):
            return f"0x{value:x}" if abs(value) >= 0x1000 else str(value)
        elif isinstance(value, list):
            return f"[{', '.join(self._format_attr_value(v) for v in value)}]"
        elif isinstance(value, str):
            return f'"{value}"'
        return str(value)

    def _add_barrier_attrs(self, op, attrs: dict) -> None:
        """Add barrier attributes to the attrs dict."""
        if op.sb:
            attrs['sb'] = op.sb
        if op.wb:
            attrs['wb'] = op.wb
        if getattr(op, 'head_id', None) is not None:
            attrs['head_id'] = op.head_id
        if getattr(op, 'inter_sb', None):
            attrs['inter_sb'] = op.inter_sb
        if getattr(op, 'inter_wb', None):
            attrs['inter_wb'] = op.inter_wb

    def _print_kl_operation(
        self,
        op,
        op_name: str,
        operand_types: List,  # [(name, type), ...]
        result_type,
        attrs: dict = None
    ) -> None:
        """Unified KL operation printing method.

        Format: %result = kl.op_name(%op1: type1, %op2: type2 -> result_type) {attrs}

        Args:
            op: The KL operation node
            op_name: Operation name (e.g., 'add', 'reduce_sum')
            operand_types: List of (name, type) tuples for operands
            result_type: The result type
            attrs: Optional dictionary of attributes
        """
        result_str = f"%{self._get_value_name(op.res)} = " if op.res else ""

        operands_parts = []
        for name, op_type in operand_types:
            type_str = self._format_kl_tensor_type(op_type, include_strides=False)
            operands_parts.append(f"{name}: {type_str}" if name else type_str)

        result_type_str = self._format_kl_tensor_type(result_type, include_strides=False)

        attrs_str = ""
        if attrs:
            attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
            attrs_str = " {" + ", ".join(attrs_items) + "}"

        operands_str = ", ".join(operands_parts)
        self._write_indentln(f"{result_str}kl.{op_name}({operands_str} -> {result_type_str}){attrs_str}")

    # =========================================================================
    # Operation Visitors
    # =========================================================================

    def _print_op(self, op: Any) -> None:
        """Dispatch to appropriate print method based on operation type."""
        # Import here to avoid circular imports
        from . import node

        op_type = type(op).__name__
        method_name = f'_print_{op_type}'

        if hasattr(self, method_name):
            getattr(self, method_name)(op)
        else:
            # Generic fallback
            self._print_generic_op(op)

    def _print_generic_op(self, op: Any) -> None:
        """Generic operation printer (fallback)."""
        op_name = type(op).__name__.lower()
        self._write_indentln(f"// Unknown operation: {op_name}")

    # -------------------------------------------------------------------------
    # Container Operations
    # -------------------------------------------------------------------------

    def _print_Module(self, module) -> None:
        """Print Module operation."""
        self._writeln("module {")
        self._inc_indent()

        for region in module.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self._print_op(stmt)

        self._dec_indent()
        self._writeln("}")

    def _print_Func(self, func) -> None:
        """Print Func operation."""
        # Format function arguments
        param_strs = []
        for arg_value in func.arg_values:
            param_strs.append(self._format_value_with_type(arg_value))
        params = ", ".join(param_strs)

        self._write_indentln(f"func.func @{func.name}({params}) {{")
        self._inc_indent()

        for region in func.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self._print_op(stmt)

        self._dec_indent()
        self._write_indentln("}")

    # -------------------------------------------------------------------------
    # Control Flow Operations
    # -------------------------------------------------------------------------

    def _print_For(self, op) -> None:
        """Print For loop operation."""
        lb = self._format_value(op.lb)
        ub = self._format_value(op.ub)
        step = self._format_value(op.step)

        line = f"scf.for %{op.iv_name} = {lb} to {ub} step {step}"

        if op.iter_args:
            iter_args_str = ", ".join(self._format_value(arg) for arg in op.iter_args)
            line += f" iter_args({iter_args_str})"

        self._write_indentln(f"{line} {{")
        self._inc_indent()

        for block in op.body[0].blocks:
            for stmt in block.stmts:
                self._print_op(stmt)

        self._dec_indent()
        self._write_indentln("}")

    def _print_Parallel(self, op) -> None:
        """Print Parallel operation."""
        tensors_str = self._format_list(op.operands, self._format_tensor)
        axis_str = self._format_list(op.parallel_axis)

        attrs = {
            'level': op.level,
            'num': op.num,
            'axis': op.parallel_axis,
        }

        # Only print squeeze_unit_dim when it differs from default
        # Default: True for tile level, False for core level
        default_squeeze = (op.level == "tile")
        if op.squeeze_unit_dim != default_squeeze:
            attrs['squeeze_unit_dim'] = op.squeeze_unit_dim

        # Format block arguments with types
        block_args_str = ", ".join(
            self._format_value_with_type(arg) for arg in op.block_args
        )

        self._write_indentln(f"nnrt.parallel({tensors_str}) {self._format_attr_dict(attrs)} {{")
        self._inc_indent()

        # Print block header with entry label
        self._write_indentln(f"^entry({block_args_str}):")
        self._inc_indent()

        for block in op.body[0].blocks:
            for stmt in block.stmts:
                self._print_op(stmt)

        self._dec_indent()
        self._dec_indent()
        self._write_indentln("}")

    def _print_Yield(self, op) -> None:
        """Print Yield operation."""
        if op.values:
            values_str = ", ".join(self._format_value(v) for v in op.values)
            self._write_indentln(f"scf.yield {values_str}")
        else:
            self._write_indentln("scf.yield")

    def _print_If(self, op) -> None:
        """Print If operation."""
        cond_str = self._format_value(op.condition)

        self._write_indentln(f"scf.if {cond_str} {{")
        self._inc_indent()

        # Print then region
        for block in op.then_region.blocks:
            for stmt in block.stmts:
                self._print_op(stmt)

        self._dec_indent()

        # Print else region if present
        if op.has_else():
            self._write_indentln("} else {")
            self._inc_indent()

            for block in op.else_region.blocks:
                for stmt in block.stmts:
                    self._print_op(stmt)

            self._dec_indent()

        self._write_indentln("}")

    # -------------------------------------------------------------------------
    # Tensor Manipulation Operations
    # -------------------------------------------------------------------------

    def _print_Split(self, op) -> None:
        """Print Split operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"axis = {self._format_value(op.axis)}, factor = {self._format_value(op.factor)}"
        self._write_indentln(f"{result} = nnrt.split({operand}) {attrs}")

    def _print_Transpose(self, op) -> None:
        """Print Transpose operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        orders_str = ", ".join(str(o) for o in op.orders)
        self._write_indentln(f"{result} = nnrt.transpose({operand}) order = [{orders_str}]")

    def _print_Reshape(self, op) -> None:
        """Print Reshape operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        if hasattr(op.new_shape, '__iter__'):
            shape_str = ", ".join(self._format_value(s) for s in op.new_shape)
        else:
            shape_str = self._format_value(op.new_shape)
        self._write_indentln(f"{result} = nnrt.reshape({operand}) shape = [{shape_str}]")

    def _print_Subview(self, op) -> None:
        """Print Subview operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        offsets_str = ", ".join(self._format_value(o) for o in op.offsets)
        sizes_str = ", ".join(self._format_value(s) for s in op.sizes)
        self._write_indentln(
            f"{result} = nnrt.subview({operand}) offsets = [{offsets_str}], sizes = [{sizes_str}]"
        )

    def _print_ReinterpretCast(self, op) -> None:
        """Print ReinterpretCast operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        offset_str = self._format_value(op.offset)
        shape_str = ", ".join(self._format_value(s) for s in op.shape)

        line = f"{result} = nnrt.reinterpret_cast({operand}) offset = {offset_str}, shape = [{shape_str}]"

        if op.stride:
            stride_str = ", ".join(self._format_value(s) for s in op.stride)
            line += f", stride = [{stride_str}]"

        self._write_indentln(line)

    def _print_Collapse(self, op) -> None:
        """Print Collapse operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        self._write_indentln(f"{result} = nnrt.collapse({operand})")

    def _print_CoreSplit(self, op) -> None:
        """Print CoreSplit operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        self._write_indentln(
            f"{result} = nnrt.core_split({operand}) axis = {op.axis}, num = {op.num}"
        )

    def _print_Pad(self, op) -> None:
        """Print Pad operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"axis = {self._format_value(op.axis)}, dst_len = {self._format_value(op.dst_len)}"
        if op.l2_addr is not None:
            attrs += f", l2_addr = {self._format_value(op.l2_addr)}"
        self._write_indentln(f"{result} = nnrt.pad({operand}) {attrs}")

    def _print_Depad(self, op) -> None:
        """Print Depad operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"axis = {self._format_value(op.axis)}, dst_len = {self._format_value(op.dst_len)}"
        if op.l2_addr is not None:
            attrs += f", l2_addr = {self._format_value(op.l2_addr)}"
        self._write_indentln(f"{result} = nnrt.depad({operand}) {attrs}")

    def _print_MakeTensorView(self, op) -> None:
        """Print MakeTensorView operation."""
        result = self._format_value_with_type(op.res)
        shape_str = ", ".join(self._format_value(s) for s in op.shape)
        attrs = f"addr = {self._format_value(op.addr)}, shape = [{shape_str}]"
        if getattr(op, "core_axis", None) is not None:
            attrs += f", core_axis = {self._format_value(op.core_axis)}"
        split_from_axis = getattr(op, "split_from_axis", None)
        if split_from_axis is not None and split_from_axis != 0:
            attrs += f", split_from_axis = {self._format_value(split_from_axis)}"
        self._write_indentln(f"{result} = nnrt.make_tensor_view() {attrs}")

    # -------------------------------------------------------------------------
    # Memory Operations
    # -------------------------------------------------------------------------

    def _print_Load(self, op) -> None:
        """Print Load operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        l2_addr = self._format_value(op.l2_addr)
        self._write_indentln(f"{result} = nnrt.load({operand}) l2_addr = {l2_addr}")

    def _print_Store(self, op) -> None:
        """Print Store operation."""
        result = self._format_value_with_type(op.res)
        src = self._format_tensor(op.operands[0])
        dst = self._format_tensor(op.operands[1])
        l2_addr = self._format_value(op.l2_addr)
        self._write_indentln(f"{result} = nnrt.store({src}, {dst}) from_l2_addr = {l2_addr}")

    def _print_NocGather(self, op) -> None:
        """Print NocGather operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"l2_addr = {self._format_value(op.l2_addr)}, base_id = {self._format_value(op.base_id)}"
        self._write_indentln(f"{result} = nnrt.noc_gather({operand}) {attrs}")

    def _print_NocBroadcast(self, op) -> None:
        """Print NocBroadcast operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"l2_addr = {self._format_value(op.l2_addr)}, base_id = {self._format_value(op.base_id)}"
        self._write_indentln(f"{result} = nnrt.noc_broadcast({operand}) {attrs}")

    def _print_NocAllToAll(self, op) -> None:
        """Print NocAllToAll operation."""
        operand = self._format_tensor(op.operands[0])
        attr_parts = [f"dst_addr = {self._format_value(op.dst_addr)}"]
        if op.sb:
            attr_parts.append(f"sb = {self._format_scalar_or_list(op.sb)}")
        if op.wb:
            attr_parts.append(f"wb = {self._format_scalar_or_list(op.wb)}")
        if getattr(op, "head_id", None) is not None:
            attr_parts.append(f"head_id = {self._format_scalar_or_list(op.head_id)}")
        if op.inter_sb:
            attr_parts.append(f"inter_sb = {self._format_scalar_or_list(op.inter_sb)}")
        if op.inter_wb:
            attr_parts.append(f"inter_wb = {self._format_scalar_or_list(op.inter_wb)}")
        attrs = ", ".join(attr_parts)
        self._write_indentln(f"nnrt.noc_all_to_all({operand}) {attrs}")

    def _print_Copy(self, op) -> None:
        """Print Copy operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"dst_addr = {self._format_value(op.dst_addr)}"
        self._write_indentln(f"{result} = nnrt.copy({operand}) {attrs}")

    # -------------------------------------------------------------------------
    # Core-level Operations
    # -------------------------------------------------------------------------

    def _print_CoreMerge(self, op) -> None:
        """Print CoreMerge operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"l2_addr = {self._format_value(op.l2_addr)}, axis = {self._format_value(op.axis)}"
        self._write_indentln(f"{result} = nnrt.core_merge({operand}) {attrs}")

    def _print_CoreBroadcast(self, op) -> None:
        """Print CoreBroadcast operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = f"l2_addr = {self._format_value(op.l2_addr)}, src_core = {self._format_value(op.src_core)}"
        self._write_indentln(f"{result} = nnrt.core_broadcast({operand}) {attrs}")

    # -------------------------------------------------------------------------
    # Tile/Core ID Operations
    # -------------------------------------------------------------------------

    def _print_GetTileId(self, op) -> None:
        """Print GetTileId operation."""
        result = self._format_value_with_type(op.res)
        symbol_attr = self._format_symbolic_type_alias(op.res)
        self._write_indentln(f"{result} = nnrt.get_tile_id(){symbol_attr}")

    def _print_GetTileNum(self, op) -> None:
        """Print GetTileNum operation."""
        result = self._format_value_with_type(op.res)
        symbol_attr = self._format_symbolic_type_alias(op.res)
        self._write_indentln(f"{result} = nnrt.get_tile_num(){symbol_attr}")

    def _print_GetCoreId(self, op) -> None:
        """Print GetCoreId operation."""
        result = self._format_value_with_type(op.res)
        self._write_indentln(f"{result} = nnrt.get_core_id()")

    def _print_GetCoreNum(self, op) -> None:
        """Print GetCoreNum operation."""
        result = self._format_value_with_type(op.res)
        self._write_indentln(f"{result} = nnrt.get_core_num()")

    # -------------------------------------------------------------------------
    # Compute Operations
    # -------------------------------------------------------------------------

    def _print_BinaryOp(self, op) -> None:
        """Print any BinaryOp (Add, Sub, Mul, Div)."""
        result = self._format_value_with_type(op.res)
        a = self._format_tensor(op.operands[0])
        b = self._format_tensor(op.operands[1])
        l2_addr = self._format_value(op.l2_addr)
        op_name = op.op_kind  # "add", "sub", "mul", "div"
        self._write_indentln(f"{result} = nnrt.{op_name}({a}, {b}) l2_addr = {l2_addr}")

    def _print_Add(self, op) -> None:
        """Print Add operation."""
        self._print_BinaryOp(op)

    def _print_Sub(self, op) -> None:
        """Print Sub operation."""
        self._print_BinaryOp(op)

    def _print_Mul(self, op) -> None:
        """Print Mul operation."""
        self._print_BinaryOp(op)

    def _print_Div(self, op) -> None:
        """Print Div operation."""
        self._print_BinaryOp(op)

    def _print_MulMul(self, op) -> None:
        """Print MulMul operation."""
        result = self._format_value_with_type(op.res)
        a = self._format_tensor(op.operands[0])
        b = self._format_tensor(op.operands[1])
        c = self._format_tensor(op.operands[2])
        l2_addr = self._format_value(op.l2_addr)
        self._write_indentln(f"{result} = nnrt.mul_mul({a}, {b}, {c}) l2_addr = {l2_addr}")

    def _print_MulsAddsRsqrt(self, op) -> None:
        """Print MulsAddsRsqrt operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        mean = self._format_tensor(op.operands[1])
        attrs = f"l2_addr = {self._format_value(op.l2_addr)}, eps = {self._format_value(op.eps)}, mean = {mean}"
        self._write_indentln(f"{result} = nnrt.muls_adds_rsqrt({operand}) {attrs}")

    def _print_GemmOp(self, op) -> None:
        """Print GemmOp operation (Tensor Unit GEMM)."""
        result = self._format_value_with_type(op.res)
        a = self._format_tensor(op.operands[0])
        b = self._format_tensor(op.operands[1])

        # Build attributes
        attrs_parts = [f"l2_addr_out = {self._format_value(op.l2_addr_out)}"]
        if op.l2_addr_a is not None:
            attrs_parts.append(f"l2_addr_a = {self._format_value(op.l2_addr_a)}")
        if op.l2_addr_b is not None:
            attrs_parts.append(f"l2_addr_b = {self._format_value(op.l2_addr_b)}")
        if op.trans_a:
            attrs_parts.append("trans_a = true")
        if op.trans_b:
            attrs_parts.append("trans_b = true")
        if op.accumulate:
            attrs_parts.append("accumulate = true")

        attrs = ", ".join(attrs_parts)
        self._write_indentln(f"{result} = nnrt.gemm({a}, {b}) {attrs}")

    # -------------------------------------------------------------------------
    # Reduction Operations
    # -------------------------------------------------------------------------

    def _print_ReduceOp(self, op) -> None:
        """Print any ReduceOp (Reduce, PowReduce, MaxReduce, MinReduce)."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        reduce_kind = op.reduce_kind  # "sum", "pow", "max", "min"
        attrs = {
            'l2_addr': op.l2_addr,
            'axis': op.axis,
            'keep_axis': op.keep_axis,
        }
        self._write_indentln(f"{result} = nnrt.reduce_{reduce_kind}({operand}) {self._format_attr_dict(attrs)}")

    def _print_Reduce(self, op) -> None:
        """Print Reduce (sum) operation."""
        self._print_ReduceOp(op)

    def _print_PowReduce(self, op) -> None:
        """Print PowReduce operation."""
        self._print_ReduceOp(op)

    def _print_MaxReduce(self, op) -> None:
        """Print MaxReduce operation."""
        self._print_ReduceOp(op)

    def _print_MinReduce(self, op) -> None:
        """Print MinReduce operation."""
        self._print_ReduceOp(op)

    def _print_CoreReduce(self, op) -> None:
        """Print CoreReduce operation."""
        result = self._format_value_with_type(op.res)
        operand = self._format_tensor(op.operands[0])
        attrs = {
            'axis': op.axis,
            'keep_axis': op.keep_axis,
            'valid_len': op.valid_len,
        }
        self._write_indentln(f"{result} = nnrt.core_reduce({operand}) {self._format_attr_dict(attrs)}")

    # -------------------------------------------------------------------------
    # Synchronization Operations
    # -------------------------------------------------------------------------

    def _print_Synchronize(self, op) -> None:
        """Print Synchronize operation."""
        if op.target is not None:
            tensor_str = self._format_tensor(op.target)
        else:
            tensor_str = "none"

        # Format barrier info from sb/wb Values
        sb_str = self._format_value(op.get_sb()) if op.get_sb() is not None else "[]"
        wb_str = self._format_value(op.get_wb()) if op.get_wb() is not None else "[]"

        # Format inter-tile barrier info
        inter_sb_str = ""
        inter_wb_str = ""
        head_id_str = ""
        if op.get_head_id() is not None:
            head_id_str = f", head_id = {self._format_value(op.get_head_id())}"
        if op.get_inter_sb() is not None:
            inter_sb_str = f", inter_sb = {self._format_value(op.get_inter_sb())}"
        if op.get_inter_wb() is not None:
            inter_wb_str = f", inter_wb = {self._format_value(op.get_inter_wb())}"

        self._write_indentln(
            f"nnrt.synchronize({tensor_str}) sb = {sb_str}, wb = {wb_str}"
            f"{head_id_str}{inter_sb_str}{inter_wb_str}"
        )

    def _print_SetBarrierSemaphore(self, op) -> None:
        """Print SetBarrierSemaphore operation (High-IR)."""
        self._write_indentln(f"nnrt.set_barrier_semaphore(barrier = {op.barrier_id}, count = {op.count})")

    # -------------------------------------------------------------------------
    # Kl-IR Operations
    # -------------------------------------------------------------------------

    def _format_kl_tensor_type(self, kl_type, include_strides: bool = True) -> str:
        """Format a KlTensorType for printing.

        Args:
            kl_type: The KlTensorType to format
            include_strides: Whether to include strides in the output
        """
        if kl_type is None:
            return "none"

        # Format shape
        shape_str = "x".join(str(d) for d in kl_type.shape) if kl_type.shape else "scalar"

        # Format location
        loc_str = kl_type.loc.value if hasattr(kl_type.loc, 'value') else str(kl_type.loc)

        # Format address - handle tile_offset_size for noc_gather
        tile_offset_size = getattr(kl_type, 'tile_offset_size', None)
        # Get the raw address value (unwrap constexpr if needed)
        addr = kl_type.addr
        if hasattr(addr, 'value'):  # constexpr
            addr = addr.value
        if isinstance(addr, int):
            if tile_offset_size is not None:
                # For noc_gather: address = base_addr + tile_id * tile_offset_size
                addr_str = f"(0x{addr:x} + %lid * {tile_offset_size})"
            else:
                addr_str = f"0x{addr:x}"
        else:
            addr_str = str(kl_type.addr)

        result = f"kl.tensor<{shape_str}> @ {loc_str}:{addr_str}"

        # Add core_map if present
        core_map = getattr(kl_type, 'core_map', None)
        if core_map is not None:
            ids_str = ",".join(str(i) for i in core_map.core_ids)
            core_map_attrs = [f"axis={core_map.axis}", f"num={core_map.core_num}", f"ids=[{ids_str}]"]
            split_logical = getattr(core_map, "split_logical_axis", None)
            split_explicit = getattr(core_map, "split_explicit_axis", None)
            if split_logical is not None:
                core_map_attrs.append(f"split_logical={split_logical}")
            if split_explicit is not None:
                core_map_attrs.append(f"split_explicit={split_explicit}")
            result += f", core_map={{{', '.join(core_map_attrs)}}}"

        # Add inter_addr_id for NOC operations
        inter_addr_id = getattr(kl_type, 'inter_addr_id', None)
        if inter_addr_id is not None:
            result += f", inter_addr_id={inter_addr_id}"

        # Add offset if present and non-zero
        offset = getattr(kl_type, 'offset', None)
        if offset is not None and offset != 0:
            result += f", offset={offset}"

        # Add element_stride (High-IR original stride) only when it is
        # definitely non-contiguous. For dynamic expressions, try symbolic
        # reasoning first in the shared contiguity helper.
        element_stride = getattr(kl_type, 'element_stride', None)
        contiguous = is_row_major_contiguous(kl_type.shape, element_stride)
        if element_stride is not None and contiguous is False:
            stride_str = ", ".join(str(s) for s in element_stride)
            result += f", element_stride=[{stride_str}]"

        # Add DMA stride if present and requested
        if include_strides and kl_type.stride:
            result += f" stride={kl_type.stride}"

        return result

    def _get_kl_strides(self, kl_type) -> str:
        """Get stride string from KlTensorType if present."""
        if kl_type is None or not kl_type.stride:
            return None
        return self._format_strides(kl_type.stride)

    def _format_strides(self, strides) -> str:
        """Format strides without quotes around string values.

        Handles BracketExpr and other expression objects by calling str() to get
        the proper formatted representation like '( %m / 16 )'.
        """
        if strides is None:
            return None

        if isinstance(strides, (list, tuple)):
            parts = [self._format_strides(item) for item in strides]
            return "[" + ", ".join(parts) + "]"
        elif isinstance(strides, str):
            # Return string without quotes
            return strides
        elif isinstance(strides, int):
            return str(strides)
        else:
            # For BracketExpr and other expression objects, str() returns the
            # formatted expression like '( %m / 16 )' instead of repr() which
            # would return 'BracketExpr(%m / 16)'
            return str(strides)

    def _get_kl_operand_name(self, kl_value) -> str:
        """Get the SSA name for a Value operand.

        Uses proper SSA naming based on whether the Value was defined by a KL operation:
        - If defining_op is set, this Value is a KL operation result, use AsmState name
        - If defining_op is None but source_name is set, this is a reference to a High-IR
          Value (e.g., MakeTensorView result), use the source_name
        """
        if kl_value is None:
            return ""

        # If this Value was defined by a KL operation, use AsmState name
        defining_op = getattr(kl_value, 'defining_op', None)
        if defining_op is not None:
            return f"%{self._get_value_name(kl_value)}" if isinstance(kl_value, Value) else ""

        # Otherwise, this is a reference to a High-IR Value, use source_name
        source_name = getattr(kl_value, 'source_name', None)
        if source_name:
            return f"%{source_name}"

        # Fallback to AsmState name
        return f"%{self._get_value_name(kl_value)}" if isinstance(kl_value, Value) else ""

    def _print_KlAddrGenerator(self, op) -> None:
        """Print KlAddrGenerator operation."""
        # Format result using AsmState (KlAddrGenerator suggests meaningful names)
        res_name = f"%{self._get_value_name(op.res)}" if op.res else ""
        res_type = f"!addr_gen<{op.engine_type}, id={op.dma_id}>"

        # Format attributes - handle both int and symbolic values
        def format_addr(val):
            if isinstance(val, int):
                return f"0x{val:x}"
            return str(val)

        def format_val(val):
            if isinstance(val, int):
                return str(val)
            return str(val)

        attrs = [
            f"dma_id = {op.dma_id}",
            f'engine_type = "{op.engine_type}"',
            f"base_addr = {format_addr(op.base_addr)}",
            f"length = {format_val(op.length)}",
            f"stride = {format_val(op.stride)}",
        ]
        if op.tile_size != 1:
            attrs.append(f"tile_size = {format_val(op.tile_size)}")

        attrs_str = ", ".join(attrs)
        self._write_indentln(f"{res_name}: {res_type} = kl.addr_generator {{{attrs_str}}}")

    def _print_KlRDMA(self, op) -> None:
        """Print KlRDMA operation (Read DMA: TCM -> L2)."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Get source operand - use High-IR Value name if available
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Format source and destination types (without strides inline)
        # Use properties: src_type from operand, dst_type from result
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute string
        attrs = []

        # Add strides for RDMA: TCM (src) -> L2 (dst)
        # Strides are stored as op attributes (set by DMAStrideComputePass)
        if op.src_strides is not None:
            attrs.append(f"src_strides = {self._format_strides(op.src_strides)}")
        if op.dst_strides is not None:
            attrs.append(f"dst_strides = {self._format_strides(op.dst_strides)}")

        if op.addr_gen is not None:
            addr_gen_name = self._get_value_name(op.addr_gen) if isinstance(op.addr_gen, Value) else str(op.addr_gen)
            attrs.append(f"addr_gen = %{addr_gen_name}")

        # Format barriers if present
        if op.sb:
            attrs.append(f"sb = {self._format_scalar_or_list(op.sb)}")
        if op.wb:
            attrs.append(f"wb = {self._format_scalar_or_list(op.wb)}")
        if getattr(op, 'head_id', None) is not None:
            attrs.append(f"head_id = {self._format_scalar_or_list(op.head_id)}")
        if getattr(op, 'inter_sb', None):
            attrs.append(f"inter_sb = {self._format_scalar_or_list(op.inter_sb)}")
        if getattr(op, 'inter_wb', None):
            attrs.append(f"inter_wb = {self._format_scalar_or_list(op.inter_wb)}")

        attrs_str = ", ".join(attrs) if attrs else ""
        if attrs_str:
            attrs_str = " {" + attrs_str + "}"

        # Format: %result = kl.rdma(%src: src_type -> dst_type) {strides...}
        if src_name:
            self._write_indentln(f"{result_str}kl.rdma({src_name}: {src_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.rdma({src_str} -> {dst_str}){attrs_str}")

    def _print_KlWDMA(self, op) -> None:
        """Print KlWDMA operation (Write DMA: L2 -> TCM)."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format source SSA value name from operands
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Format source and destination types (without strides inline)
        # Use properties: src_type from operand, dst_type from result
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute string
        attrs = []

        # Add strides for WDMA: L2 (src) -> TCM (dst)
        # Strides are stored as op attributes (set by DMAStrideComputePass)
        if op.src_strides is not None:
            attrs.append(f"src_strides = {self._format_strides(op.src_strides)}")
        if op.dst_strides is not None:
            attrs.append(f"dst_strides = {self._format_strides(op.dst_strides)}")

        if op.addr_gen is not None:
            addr_gen_name = self._get_value_name(op.addr_gen) if isinstance(op.addr_gen, Value) else str(op.addr_gen)
            attrs.append(f"addr_gen = %{addr_gen_name}")

        # Format barriers if present
        if op.sb:
            attrs.append(f"sb = {self._format_scalar_or_list(op.sb)}")
        if op.wb:
            attrs.append(f"wb = {self._format_scalar_or_list(op.wb)}")
        if getattr(op, 'head_id', None) is not None:
            attrs.append(f"head_id = {self._format_scalar_or_list(op.head_id)}")
        if getattr(op, 'inter_sb', None):
            attrs.append(f"inter_sb = {self._format_scalar_or_list(op.inter_sb)}")
        if getattr(op, 'inter_wb', None):
            attrs.append(f"inter_wb = {self._format_scalar_or_list(op.inter_wb)}")

        attrs_str = ", ".join(attrs) if attrs else ""
        if attrs_str:
            attrs_str = " {" + attrs_str + "}"

        # Format: %result = kl.wdma(%src: type -> type) {strides...}
        if src_name:
            self._write_indentln(f"{result_str}kl.wdma({src_name}: {src_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.wdma({src_str} -> {dst_str}){attrs_str}")

    def _print_KlTDMA(self, op) -> None:
        """Print KlTDMA operation (Tile DMA: inter-core communication)."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format source SSA value name from operands
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Format source and destination types using properties (unified type source)
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute string
        attrs = [
            f"src_core = {op.src_core}",
            f"dst_core = {op.dst_core}",
            f"core_axis = {op.core_axis}",
        ]

        # Add transfer_mode if not NORMAL
        transfer_mode = getattr(op, 'transfer_mode', None)
        if transfer_mode is not None and transfer_mode.value != "normal":
            attrs.append(f"transfer_mode = {transfer_mode.value}")

        # Add src_strides/dst_strides if present (for core_merge/broadcast)
        src_strides = getattr(op, 'src_strides', None)
        dst_strides = getattr(op, 'dst_strides', None)
        if src_strides is not None:
            attrs.append(f"src_strides = {self._format_strides(src_strides)}")
        if dst_strides is not None:
            attrs.append(f"dst_strides = {self._format_strides(dst_strides)}")

        # Format barriers if present
        if op.sb:
            attrs.append(f"sb = {self._format_scalar_or_list(op.sb)}")
        if op.wb:
            attrs.append(f"wb = {self._format_scalar_or_list(op.wb)}")
        if getattr(op, 'head_id', None) is not None:
            attrs.append(f"head_id = {self._format_scalar_or_list(op.head_id)}")
        if getattr(op, 'inter_sb', None):
            attrs.append(f"inter_sb = {self._format_scalar_or_list(op.inter_sb)}")
        if getattr(op, 'inter_wb', None):
            attrs.append(f"inter_wb = {self._format_scalar_or_list(op.inter_wb)}")

        attrs_str = ", ".join(attrs)
        if attrs_str:
            attrs_str = " {" + attrs_str + "}"

        # Format: %result = kl.tdma(%src: type -> type) {src_core = ..., dst_core = ...}
        if src_name:
            self._write_indentln(f"{result_str}kl.tdma({src_name}: {src_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.tdma({src_str} -> {dst_str}){attrs_str}")

    def _print_KlNocDMA(self, op) -> None:
        """Print KlNocDMA operation."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format source SSA value name from operands
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Use properties for type access (unified type source)
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attributes
        attrs = {}
        attrs['noc_type'] = op.noc_type
        attrs['base_tile_id'] = op.base_tile_id

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
        attrs_str = " {" + ", ".join(attrs_items) + "}"

        # Format: %result = kl.noc_dma[type](%src: type -> type) {attrs}
        if src_name:
            self._write_indentln(f"{result_str}kl.noc_dma[{op.noc_type}]({src_name}: {src_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.noc_dma[{op.noc_type}]({src_str} -> {dst_str}){attrs_str}")

    def _print_KlBinaryOp(self, op) -> None:
        """Print KlBinaryOp operation."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format input SSA value names from operands
        lhs_kl_value = op.operands[0] if len(op.operands) > 0 else None
        rhs_kl_value = op.operands[1] if len(op.operands) > 1 else None
        lhs_name = self._get_kl_operand_name(lhs_kl_value)
        rhs_name = self._get_kl_operand_name(rhs_kl_value)

        # Format tensor types using properties (unified type source)
        lhs_type = op.lhs_type
        rhs_type = op.rhs_type
        dst_type = op.dst_type
        lhs_str = self._format_kl_tensor_type(lhs_type, include_strides=False)
        rhs_str = self._format_kl_tensor_type(rhs_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute dict
        attrs = {}
        # Get l2_addr from dst_type (unified type source)
        if dst_type is not None:
            l2_addr = getattr(dst_type, 'addr', None)
            if l2_addr is not None:
                attrs['l2_addr'] = l2_addr

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_str = ""
        if attrs:
            attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
            attrs_str = " {" + ", ".join(attrs_items) + "}"

        # Format: %result = kl.add(%lhs: type, %rhs: type -> type) {attrs}
        if lhs_name and rhs_name:
            self._write_indentln(f"{result_str}kl.{op.op_kind}({lhs_name}: {lhs_str}, {rhs_name}: {rhs_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.{op.op_kind}({lhs_str}, {rhs_str} -> {dst_str}){attrs_str}")

    def _print_KlReduce(self, op) -> None:
        """Print KlReduce operation."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format input SSA value name from operands
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Format tensor types using properties (unified type source)
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute dict
        attrs = {}
        # Get l2_addr from dst_type (unified type source)
        if dst_type is not None:
            l2_addr = getattr(dst_type, 'addr', None)
            if l2_addr is not None:
                attrs['l2_addr'] = l2_addr
        attrs['axis'] = op.axis
        attrs['keep_axis'] = op.keep_axis

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
        attrs_str = ", ".join(attrs_items)

        # Format: %result = kl.reduce_sum(%src: type -> type) {attrs}
        if src_name:
            self._write_indentln(f"{result_str}kl.reduce_{op.reduce_kind}({src_name}: {src_str} -> {dst_str}) {{{attrs_str}}}")
        else:
            self._write_indentln(f"{result_str}kl.reduce_{op.reduce_kind}({src_str} -> {dst_str}) {{{attrs_str}}}")

    def _print_KlTernaryOp(self, op) -> None:
        """Print KlTernaryOp operation."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format input SSA value names from operands
        a_kl_value = op.operands[0] if len(op.operands) > 0 else None
        b_kl_value = op.operands[1] if len(op.operands) > 1 else None
        c_kl_value = op.operands[2] if len(op.operands) > 2 else None
        a_name = self._get_kl_operand_name(a_kl_value)
        b_name = self._get_kl_operand_name(b_kl_value)
        c_name = self._get_kl_operand_name(c_kl_value)

        # Format tensor types using properties (unified type source)
        a_type = op.a_type
        b_type = op.b_type
        c_type = op.c_type
        dst_type = op.dst_type
        a_str = self._format_kl_tensor_type(a_type, include_strides=False)
        b_str = self._format_kl_tensor_type(b_type, include_strides=False)
        c_str = self._format_kl_tensor_type(c_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute dict
        attrs = {}
        # Get l2_addr from dst_type (unified type source)
        if dst_type is not None:
            l2_addr = getattr(dst_type, 'addr', None)
            if l2_addr is not None:
                attrs['l2_addr'] = l2_addr

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_str = ""
        if attrs:
            attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
            attrs_str = " {" + ", ".join(attrs_items) + "}"

        # Format: %result = kl.mulmul(%a: type, %b: type, %c: type -> type) {attrs}
        if a_name and b_name and c_name:
            self._write_indentln(f"{result_str}kl.{op.op_kind}({a_name}: {a_str}, {b_name}: {b_str}, {c_name}: {c_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.{op.op_kind}({a_str}, {b_str}, {c_str} -> {dst_str}){attrs_str}")

    def _print_KlFusedOp(self, op) -> None:
        """Print KlFusedOp operation."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format input SSA value name from operands
        src_kl_value = op.operands[0] if op.operands else None
        src_name = self._get_kl_operand_name(src_kl_value)

        # Format tensor types using properties (unified type source)
        src_type = op.src_type
        dst_type = op.dst_type
        src_str = self._format_kl_tensor_type(src_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute dict
        attrs = {}
        # Get l2_addr from dst_type (unified type source)
        if dst_type is not None:
            l2_addr = getattr(dst_type, 'addr', None)
            if l2_addr is not None:
                attrs['l2_addr'] = l2_addr
        if op.scalar_inputs:
            attrs['scalar_inputs'] = op.scalar_inputs

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_str = ""
        if attrs:
            attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
            attrs_str = " {" + ", ".join(attrs_items) + "}"

        # Format: %result = kl.fused_muls_adds_rsqrt(%src: type -> type) {attrs}
        if src_name:
            self._write_indentln(f"{result_str}kl.fused_{op.op_kind}({src_name}: {src_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.fused_{op.op_kind}({src_str} -> {dst_str}){attrs_str}")

    # =========================================================================
    # Kl-IR Synchronization Operations
    # =========================================================================

    def _print_KlScalarSet(self, op) -> None:
        """Print KlScalarSet operation."""
        self._write_indentln(f"kl.scalar_set({op.barriers})")

    def _print_KlScalarWait(self, op) -> None:
        """Print KlScalarWait operation."""
        self._write_indentln(f"kl.scalar_wait({op.barriers})")

    def _print_KlScalarSetInterBarrier(self, op) -> None:
        """Print KlScalarSetInterBarrier operation."""
        self._write_indentln(f"kl.scalar_set_inter_barrier({op.barriers})")

    def _print_KlScalarWaitInter(self, op) -> None:
        """Print KlScalarWaitInter operation."""
        self._write_indentln(f"kl.scalar_wait_inter({op.barriers})")

    def _print_KlSetBarrierSemaphore(self, op) -> None:
        """Print KlSetBarrierSemaphore operation."""
        self._write_indentln(f"kl.set_barrier_semaphore(barrier={op.barrier_id}, count={op.count})")

    def _print_KlGemmOp(self, op) -> None:
        """Print KlGemmOp operation (Tensor Unit GEMM)."""
        # Format result SSA value from op.res (Value)
        result_str = ""
        if op.res is not None:
            result_str = f"%{self._get_value_name(op.res)} = "

        # Format input SSA value names from operands
        a_kl_value = op.operands[0] if len(op.operands) > 0 else None
        b_kl_value = op.operands[1] if len(op.operands) > 1 else None
        a_name = self._get_kl_operand_name(a_kl_value)
        b_name = self._get_kl_operand_name(b_kl_value)

        # Format tensor types using properties (unified type source)
        a_type = op.a_type
        b_type = op.b_type
        dst_type = op.dst_type
        a_str = self._format_kl_tensor_type(a_type, include_strides=False)
        b_str = self._format_kl_tensor_type(b_type, include_strides=False)
        dst_str = self._format_kl_tensor_type(dst_type, include_strides=False)

        # Build attribute dict
        attrs = {}
        if op.l2_addr_out is not None:
            attrs['l2_addr_out'] = op.l2_addr_out
        if op.l2_addr_a is not None:
            attrs['l2_addr_a'] = op.l2_addr_a
        if op.l2_addr_b is not None:
            attrs['l2_addr_b'] = op.l2_addr_b
        if op.trans_a:
            attrs['trans_a'] = True
        if op.trans_b:
            attrs['trans_b'] = True
        if op.accumulate:
            attrs['accumulate'] = True

        # Add barriers
        self._add_barrier_attrs(op, attrs)

        attrs_str = ""
        if attrs:
            attrs_items = [f"{k} = {self._format_attr_value(v)}" for k, v in attrs.items()]
            attrs_str = " {" + ", ".join(attrs_items) + "}"

        # Format: %result = kl.gemm(%a: type, %b: type -> type) {attrs}
        if a_name and b_name:
            self._write_indentln(f"{result_str}kl.gemm({a_name}: {a_str}, {b_name}: {b_str} -> {dst_str}){attrs_str}")
        else:
            self._write_indentln(f"{result_str}kl.gemm({a_str}, {b_str} -> {dst_str}){attrs_str}")


# =============================================================================
# Convenience Functions
# =============================================================================

def print_ir(op: Any, options: Optional[PrinterOptions] = None) -> str:
    """Print IR operation to string.

    Args:
        op: The operation to print.
        options: Optional printing options.

    Returns:
        String representation of the IR.
    """
    printer = IRPrinter(options)
    return printer.print(op)


def dump_ir(op: Any, options: Optional[PrinterOptions] = None) -> None:
    """Print IR operation to stdout.

    Args:
        op: The operation to print.
        options: Optional printing options.
    """
    print(print_ir(op, options))
