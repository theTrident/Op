"""MLIR-Style Dialect Conversion Framework.

This module provides MLIR-style dialect conversion infrastructure for lowering
High IR to KL IR without creating "orphan Values" (Values without defining ops).

Key concepts from MLIR Dialect Conversion:
- TypeConverter: Defines source-to-target type conversion rules
- SignatureConversion: Tracks Block argument remapping
- OperandAdaptor: Provides type-converted operands to patterns
- ConversionPatternRewriter: PatternRewriter with value mapping support
- ConversionPattern: Pattern base class for dialect conversion

See: https://mlir.llvm.org/docs/DialectConversion/

SSA Invariants:
In MLIR, every Value MUST be either:
- BlockArgument: Created via Block.add_argument()
- OpResult: Created via Operation._create_result()

There are NO orphan Values created manually with Value() constructor.
This module ensures all Value creation follows these rules.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import (
    TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Type, Union
)

from .pattern_rewrite import PatternRewriter, RewritePattern, RewritePatternSet
from .value_mapping import ValueMapping

if TYPE_CHECKING:
    from ..node import Block, Func, Operation, Region
    from ..value import Value, BlockArgument, OpResult


# ============================================================================
# TypeConverter - Type Conversion Registry
# ============================================================================

class TypeConverter:
    """MLIR-style type converter for dialect conversion.

    TypeConverter maintains a set of conversion functions that define how
    types from the source dialect are converted to types in the target dialect.

    Usage:
        type_converter = TypeConverter()

        # Register type conversions
        type_converter.addConversion(lambda t: convert_tensor_type(t))

        # Convert a type
        target_type = type_converter.convertType(source_type)

    See: https://mlir.llvm.org/docs/DialectConversion/#type-converter
    """

    def __init__(self):
        """Initialize an empty TypeConverter."""
        self._conversions: List[Callable[[Any], Optional[Any]]] = []
        self._source_materializations: List[Callable] = []
        self._target_materializations: List[Callable] = []

    def addConversion(self, callback: Callable[[Any], Optional[Any]]) -> None:
        """Register a type conversion function.

        The callback receives a type and returns:
        - The converted type if conversion is applicable
        - None if this converter doesn't handle this type (try next)
        - The original type if no conversion is needed

        Args:
            callback: Function (type) -> converted_type or None
        """
        self._conversions.append(callback)

    def convertType(self, type_: Any) -> Optional[Any]:
        """Convert a type using registered conversion rules.

        Tries each registered conversion in order until one succeeds.

        Args:
            type_: The source type to convert

        Returns:
            The converted type, or the original type if no conversion needed
        """
        for conv in self._conversions:
            result = conv(type_)
            if result is not None:
                return result
        # No conversion found - return original type unchanged
        return type_

    def convertTypes(self, types: List[Any]) -> List[Any]:
        """Convert a list of types.

        Args:
            types: List of source types to convert

        Returns:
            List of converted types
        """
        return [self.convertType(t) for t in types]

    def isLegal(self, type_: Any) -> bool:
        """Check if a type is legal (already in target dialect).

        A type is considered legal if convertType returns None or
        returns the same type unchanged.

        Args:
            type_: Type to check

        Returns:
            True if the type is legal (no conversion needed)
        """
        for conv in self._conversions:
            result = conv(type_)
            if result is not None and result is not type_:
                return False
        return True

    def addSourceMaterialization(self, callback: Callable) -> None:
        """Register a source materialization callback.

        Source materialization is called when a converted value is used
        in a context that expects the original type.

        Args:
            callback: Function to create a "cast" back to source type
        """
        self._source_materializations.append(callback)

    def addTargetMaterialization(self, callback: Callable) -> None:
        """Register a target materialization callback.

        Target materialization is called when a non-converted value is used
        in a context that expects the converted type.

        Args:
            callback: Function to create a "cast" to target type
        """
        self._target_materializations.append(callback)


# ============================================================================
# SignatureConversion - Function/Block Argument Remapping
# ============================================================================

class SignatureConversion:
    """Tracks remapping of function/block arguments during conversion.

    When converting a function or block, arguments may:
    - Change type (1:1 mapping)
    - Split into multiple arguments (1:N mapping)
    - Be removed (1:0 mapping)

    SignatureConversion tracks these mappings and provides the new
    argument types and their correspondence to original arguments.

    Usage:
        sig = SignatureConversion(num_original_args=3)

        # Original arg 0 maps to new args [0, 1] (split)
        sig.addInputs([type_a, type_b])
        sig.remapInput(0, [0, 1])

        # Original arg 1 maps to new arg [2] (type conversion)
        sig.addInputs([converted_type])
        sig.remapInput(1, [2])

        # Get all converted types for new signature
        new_types = sig.getConvertedTypes()

    See: https://mlir.llvm.org/docs/DialectConversion/#region-signature-conversion
    """

    def __init__(self, num_original_args: int):
        """Initialize signature conversion tracker.

        Args:
            num_original_args: Number of arguments in the original signature
        """
        self._num_original_args = num_original_args
        self._arg_types: List[Any] = []  # New argument types
        self._arg_mappings: Dict[int, List[int]] = {}  # original_idx -> new_indices

    def addInputs(self, new_types: List[Any]) -> List[int]:
        """Add converted argument types.

        Args:
            new_types: List of new argument types to add

        Returns:
            List of indices where these types were added
        """
        start_idx = len(self._arg_types)
        self._arg_types.extend(new_types)
        return list(range(start_idx, len(self._arg_types)))

    def remapInput(self, original_idx: int, new_indices: List[int]) -> None:
        """Map an original argument index to new argument indices.

        Args:
            original_idx: Index in the original argument list
            new_indices: List of indices in the new argument list
        """
        self._arg_mappings[original_idx] = new_indices

    def getConvertedTypes(self) -> List[Any]:
        """Get all converted argument types.

        Returns:
            List of all new argument types in order
        """
        return self._arg_types

    def getInputMapping(self, original_idx: int) -> Optional[List[int]]:
        """Get the new indices for an original argument.

        Args:
            original_idx: Original argument index

        Returns:
            List of new indices, or None if not mapped
        """
        return self._arg_mappings.get(original_idx)

    @property
    def num_original_args(self) -> int:
        """Get the number of original arguments."""
        return self._num_original_args


# ============================================================================
# OperandAdaptor - Type-Converted Operand Access
# ============================================================================

class OperandAdaptor:
    """Provides access to type-converted operands in conversion patterns.

    In MLIR dialect conversion, the original operation's operands may have
    already been converted (their types changed). OperandAdaptor provides
    access to these converted operands, abstracting the mapping logic.

    The adaptor uses ConversionPatternRewriter.getRemappedValue() to
    look up the converted version of each operand.

    Usage in ConversionPattern:
        def match_and_rewrite_with_adaptor(self, op, adaptor, rewriter):
            # Get converted operands via adaptor
            converted_src = adaptor.getOperand(0)
            # Use converted operands to create new operation
            ...

    See: https://mlir.llvm.org/docs/DialectConversion/#conversion-patterns
    """

    def __init__(self, op: 'Operation', rewriter: 'ConversionPatternRewriter'):
        """Create an adaptor for an operation.

        Args:
            op: The operation being converted
            rewriter: The ConversionPatternRewriter managing value mappings
        """
        self._op = op
        self._rewriter = rewriter
        self._converted_operands: Optional[List['Value']] = None

    def getOperands(self) -> List['Value']:
        """Get all converted operands.

        Returns:
            List of converted Values (remapped via value mapping)
        """
        if self._converted_operands is None:
            self._converted_operands = [
                self._rewriter.getRemappedValue(v)
                for v in self._op.get_operands()
            ]
        return self._converted_operands

    def getOperand(self, idx: int) -> 'Value':
        """Get a single converted operand.

        Args:
            idx: Operand index

        Returns:
            The converted Value at the given index
        """
        operands = self.getOperands()
        if 0 <= idx < len(operands):
            return operands[idx]
        return None


# ============================================================================
# ConversionPatternRewriter - Rewriter with Value Mapping
# ============================================================================

class ConversionPatternRewriter(PatternRewriter):
    """PatternRewriter with dialect conversion support.

    ConversionPatternRewriter extends PatternRewriter with:
    - Value mapping (getRemappedValue) for tracking High IR -> KL Value mappings
    - Type conversion support
    - Automatic result mapping in replaceOpWithNewOp

    The key difference from regular PatternRewriter is that
    ConversionPatternRewriter maintains a mapping between source values
    (High IR) and target values (KL IR), enabling subsequent operations
    to find the converted versions of their operands.

    Usage:
        rewriter = ConversionPatternRewriter(type_converter, value_mapping)

        # Get converted value
        kl_value = rewriter.getRemappedValue(high_ir_value)

        # Replace op and auto-map results
        rewriter.replaceOpWithNewOp(old_op, new_op)

    See: https://mlir.llvm.org/docs/DialectConversion/#conversion-pattern-rewriter
    """

    def __init__(self, type_converter: TypeConverter, value_mapping: ValueMapping):
        """Create a ConversionPatternRewriter.

        Args:
            type_converter: TypeConverter for type conversions
            value_mapping: ValueMapping for tracking value correspondences
        """
        super().__init__()
        self._type_converter = type_converter
        self._value_mapping = value_mapping

    @property
    def type_converter(self) -> TypeConverter:
        """Get the TypeConverter."""
        return self._type_converter

    @property
    def value_mapping(self) -> ValueMapping:
        """Get the ValueMapping."""
        return self._value_mapping

    def getRemappedValue(self, value: 'Value') -> Optional['Value']:
        """Get the converted Value corresponding to a source Value.

        This is the core method for dialect conversion. It looks up
        the target (KL) Value that corresponds to a source (High IR) Value.

        Args:
            value: Source Value to look up

        Returns:
            The converted Value, or the original value if not mapped
        """
        if value is None:
            return None
        mapped = self._value_mapping.lookup(value)
        if mapped is not None:
            return mapped
        # Not mapped - return original value
        # This handles values that don't need conversion
        return value

    def getRemappedValues(self, values: List['Value']) -> List['Value']:
        """Get converted Values for multiple source Values.

        Args:
            values: List of source Values to look up

        Returns:
            List of converted Values
        """
        return [self.getRemappedValue(v) for v in values if v is not None]

    def mapValue(self, from_value: 'Value', to_value: 'Value') -> None:
        """Establish a mapping from source Value to target Value.

        Args:
            from_value: Source (High IR) Value
            to_value: Target (KL) Value
        """
        self._value_mapping.map(from_value, to_value)

    def replaceOpWithNewOp(self, old_op: 'Operation', new_op: 'Operation') -> None:
        """Replace an operation and establish result mappings.

        Unlike regular replace_op, this method:
        1. Maps old_op.res -> new_op.res in the value mapping
        2. Allows type differences between old and new results
        3. Replaces the operation in the IR

        This is the standard way to replace operations during conversion.

        Args:
            old_op: Operation to replace
            new_op: New operation to replace with
        """
        # Establish result mappings
        old_results = old_op.get_results() if hasattr(old_op, 'get_results') else []
        new_results = new_op.get_results() if hasattr(new_op, 'get_results') else []

        # Handle single-result case (res property)
        if not old_results and hasattr(old_op, 'res') and old_op.res is not None:
            old_results = [old_op.res]
        if not new_results and hasattr(new_op, 'res') and new_op.res is not None:
            new_results = [new_op.res]

        # Map corresponding results
        for old_res, new_res in zip(old_results, new_results):
            if old_res is not None and new_res is not None:
                self._value_mapping.map(old_res, new_res)

        # Replace the operation
        self.replace_op(old_op, new_op)

    def convertBlockSignature(
        self,
        block: 'Block',
        type_converter: TypeConverter,
        sig_conversion: Optional[SignatureConversion] = None
    ) -> List['BlockArgument']:
        """Convert a Block's argument types.

        Creates new BlockArguments with converted types and establishes
        mappings from old arguments to new arguments.

        Args:
            block: Block whose signature to convert
            type_converter: TypeConverter for type conversions
            sig_conversion: Optional SignatureConversion for custom mappings

        Returns:
            List of new BlockArguments
        """
        old_args = list(block.get_arguments())

        if sig_conversion is not None:
            # Use explicit signature conversion
            new_types = sig_conversion.getConvertedTypes()
        else:
            # Simple 1:1 type conversion
            new_types = [type_converter.convertType(arg.type) for arg in old_args]

        # Clear old arguments and create new ones
        block._arguments = []
        new_args = []

        for i, new_type in enumerate(new_types):
            # Create new BlockArgument via Block.add_argument()
            # This ensures proper SSA form (no orphan Values)
            name = old_args[i].name if i < len(old_args) else None
            new_arg = block.add_argument(new_type, name=name)
            new_args.append(new_arg)

            # Map old argument to new argument
            if i < len(old_args):
                self._value_mapping.map(old_args[i], new_arg)

        return new_args


# ============================================================================
# ConversionPattern - Base Class for Dialect Conversion Patterns
# ============================================================================

class ConversionPattern(RewritePattern):
    """Base class for dialect conversion patterns.

    ConversionPattern differs from regular RewritePattern in that:
    1. It receives an OperandAdaptor providing type-converted operands
    2. It works with ConversionPatternRewriter for value mapping
    3. It's designed for cross-dialect transformations

    Subclasses implement match_and_rewrite_with_adaptor() instead of
    the regular match_and_rewrite().

    Usage:
        class LoadToRDMAPattern(ConversionPattern):
            def __init__(self, type_converter):
                super().__init__(type_converter)

            def match_and_rewrite_with_adaptor(self, op, adaptor, rewriter):
                if not isinstance(op, Load):
                    return False

                # Get converted operand
                src_kl = adaptor.getOperand(0)

                # Create new KL operation
                kl_rdma = KlRDMA(src=src_kl.type, dst=...)

                # Replace and map results
                rewriter.replaceOpWithNewOp(op, kl_rdma)
                return True

    See: https://mlir.llvm.org/docs/DialectConversion/#conversion-patterns
    """

    def __init__(self, type_converter: TypeConverter):
        """Create a ConversionPattern.

        Args:
            type_converter: TypeConverter for type conversions
        """
        self._type_converter = type_converter

    @property
    def type_converter(self) -> TypeConverter:
        """Get the TypeConverter."""
        return self._type_converter

    @abstractmethod
    def match_and_rewrite_with_adaptor(
        self,
        op: 'Operation',
        adaptor: OperandAdaptor,
        rewriter: ConversionPatternRewriter
    ) -> bool:
        """Match and rewrite using adaptor for converted operands.

        This is the main method to implement in ConversionPattern subclasses.

        Args:
            op: Operation to potentially convert
            adaptor: OperandAdaptor providing type-converted operands
            rewriter: ConversionPatternRewriter for modifications

        Returns:
            True if the pattern matched and converted the operation
        """
        pass

    def match_and_rewrite(self, op: 'Operation', rewriter: PatternRewriter) -> bool:
        """Wrapper that creates adaptor and delegates to match_and_rewrite_with_adaptor.

        This method is called by the standard pattern infrastructure.
        It creates the OperandAdaptor and calls the conversion-specific method.

        Args:
            op: Operation to potentially convert
            rewriter: PatternRewriter (must be ConversionPatternRewriter)

        Returns:
            True if the pattern matched and converted the operation
        """
        if not isinstance(rewriter, ConversionPatternRewriter):
            # ConversionPattern requires ConversionPatternRewriter
            return False
        adaptor = OperandAdaptor(op, rewriter)
        return self.match_and_rewrite_with_adaptor(op, adaptor, rewriter)


# ============================================================================
# Conversion Infrastructure Functions
# ============================================================================

def applyConversionPatterns(
    op: 'Operation',
    patterns: RewritePatternSet,
    type_converter: TypeConverter,
    value_mapping: ValueMapping,
    max_iterations: int = 1000
) -> bool:
    """Apply conversion patterns to an operation and its nested regions.

    This is the main entry point for applying dialect conversion patterns.
    It creates a ConversionPatternRewriter and applies patterns greedily
    until no more patterns can match.

    Args:
        op: Operation to convert (typically a Func)
        patterns: RewritePatternSet containing ConversionPatterns
        type_converter: TypeConverter for type conversions
        value_mapping: ValueMapping for tracking value correspondences
        max_iterations: Maximum iterations before stopping

    Returns:
        True if any patterns matched and the IR was modified
    """
    from .pattern_rewrite import PatternApplicator

    rewriter = ConversionPatternRewriter(type_converter, value_mapping)

    # Create applicator with the conversion rewriter
    class ConversionApplicator(PatternApplicator):
        def __init__(self, patterns_list, conv_rewriter):
            super().__init__(patterns_list)
            self.rewriter = conv_rewriter

    applicator = ConversionApplicator(patterns.get_patterns(), rewriter)

    modified = False
    for region in op.get_regions():
        for block in region.blocks:
            if _apply_conversion_patterns_to_block(block, applicator, max_iterations):
                modified = True

    # IMPORTANT: After all conversions, update all value references using the mapping.
    # This ensures that unconverted High-IR operations (like PowReduce, Synchronize)
    # have their operands updated to point to the new KL-IR values instead of the
    # old High-IR values that were replaced.
    #
    # Without this, printing would assign different SSA names to the old and new
    # values, resulting in undefined value references in the IR output.
    _finalize_value_mappings(value_mapping)

    return modified


def _finalize_value_mappings(value_mapping: ValueMapping) -> None:
    """Update all value references using the mapping.

    After dialect conversion, some operations may still reference old values
    that have been replaced. This function calls replaceAllUsesWith() for
    each mapping to ensure all references are updated.

    Args:
        value_mapping: The ValueMapping containing old -> new value mappings
    """
    # Iterate through all mappings and update references
    for old_id, new_value in value_mapping._forward.items():
        old_value = value_mapping._high_ir_refs.get(old_id)
        if old_value is not None and new_value is not None:
            # Update all uses of old_value to use new_value
            old_value.replaceAllUsesWith(new_value)


def _apply_conversion_patterns_to_block(
    block: 'Block',
    applicator,
    max_iterations: int
) -> bool:
    """Apply conversion patterns to a block until fixed point.

    Internal helper function.
    """
    from ..node import For, If, Parallel

    def apply_to_nested_regions(blk) -> bool:
        changed = False
        for stmt in list(blk.stmts):
            if isinstance(stmt, Parallel):
                for reg in stmt.body:
                    for nested_blk in reg.blocks:
                        if _apply_conversion_patterns_to_block(nested_blk, applicator, max_iterations):
                            changed = True
            elif isinstance(stmt, For):
                for reg in stmt.body:
                    for nested_blk in reg.blocks:
                        if _apply_conversion_patterns_to_block(nested_blk, applicator, max_iterations):
                            changed = True
            elif isinstance(stmt, If):
                for nested_blk in stmt.then_region.blocks:
                    if _apply_conversion_patterns_to_block(nested_blk, applicator, max_iterations):
                        changed = True
                if stmt.has_else():
                    for nested_blk in stmt.else_region.blocks:
                        if _apply_conversion_patterns_to_block(nested_blk, applicator, max_iterations):
                            changed = True
        return changed

    ever_changed = False
    iteration = 0

    while iteration < max_iterations:
        changed_this_iteration = False

        if applicator.apply_patterns(block):
            changed_this_iteration = True

        if apply_to_nested_regions(block):
            changed_this_iteration = True

        if not changed_this_iteration:
            break

        ever_changed = True
        iteration += 1

    return ever_changed


def convertFuncSignature(
    func: 'Func',
    type_converter: TypeConverter,
    rewriter: ConversionPatternRewriter
) -> bool:
    """Convert a function's argument types.

    Creates new argument Values with converted types and maps
    the old arguments to the new ones.

    Args:
        func: Function to convert
        type_converter: TypeConverter for type conversions
        rewriter: ConversionPatternRewriter for value mapping

    Returns:
        True if any arguments were converted
    """
    converted = False

    for i, arg in enumerate(func.arg_values):
        old_type = arg.type
        new_type = type_converter.convertType(old_type)

        if new_type is not old_type:
            converted = True

        # Create BlockArgument for entry block if needed
        entry_block = func.get_body()

        # The function arg_values are OpResults owned by Func
        # For lowering, we map them to BlockArguments
        if entry_block.get_num_arguments() <= i:
            # Create new BlockArgument with converted type
            new_arg = entry_block.add_argument(new_type, name=arg.name)
            rewriter.mapValue(arg, new_arg)
        else:
            # BlockArgument already exists, update mapping
            existing_arg = entry_block.get_argument(i)
            if existing_arg is not None:
                rewriter.mapValue(arg, existing_arg)

    return converted
