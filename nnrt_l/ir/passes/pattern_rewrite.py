"""MLIR-style pattern rewriting infrastructure.

This module provides:
- PatternRewriter: Convenient methods for IR modifications
- RewritePattern: Base class for rewrite patterns
- RewritePatternSet: Collection of patterns
- PatternApplicator: Applies patterns to operations
- applyPatternsGreedily: MLIR-style greedy pattern application
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from ..node import Block


class PatternRewriter:
    """MLIR-style pattern rewriter for IR transformations.

    Provides convenient methods for common IR modifications:
    - Replacing operations
    - Inserting/erasing operations
    - Inlining regions/blocks
    - Replacing all uses of values

    Usage:
        class MyPattern(RewritePattern):
            def match_and_rewrite(self, op, rewriter):
                if not isinstance(op, OldOp):
                    return False
                # Create new operation
                new_op = NewOp(...)
                # Replace old with new
                rewriter.replace_op(op, new_op)
                return True
    """

    def __init__(self):
        self._current_block: Optional[Block] = None
        self._insertion_index: int = 0

    def set_insertion_point(self, block: Block, index: int = None):
        """Set the insertion point for new operations."""
        self._current_block = block
        self._insertion_index = index if index is not None else len(block.stmts)

    def set_insertion_point_before(self, op):
        """Set insertion point to before the given operation."""
        if hasattr(op, 'parent_block') and op.parent_block:
            self._current_block = op.parent_block
            self._insertion_index = op.parent_block.stmts.index(op)

    def set_insertion_point_after(self, op):
        """Set insertion point to after the given operation."""
        if hasattr(op, 'parent_block') and op.parent_block:
            self._current_block = op.parent_block
            self._insertion_index = op.parent_block.stmts.index(op) + 1

    def insert(self, op):
        """Insert an operation at the current insertion point."""
        if self._current_block:
            self._current_block.stmts.insert(self._insertion_index, op)
            if hasattr(op, 'parent_block'):
                op.parent_block = self._current_block
            self._insertion_index += 1

    def erase_op(self, op):
        """Erase an operation from the IR."""
        if hasattr(op, 'parent_block') and op.parent_block:
            op.parent_block.erase_op(op)

    def replace_op(self, old_op, new_ops):
        """Replace an operation with one or more new operations.

        Args:
            old_op: Operation to replace
            new_ops: Single operation or list of operations to replace with
        """
        if not isinstance(new_ops, (list, tuple)):
            new_ops = [new_ops]

        if hasattr(old_op, 'parent_block') and old_op.parent_block:
            block = old_op.parent_block
            idx = block.stmts.index(old_op)

            # Insert new ops
            for i, new_op in enumerate(new_ops):
                block.stmts.insert(idx + i, new_op)
                if hasattr(new_op, 'parent_block'):
                    new_op.parent_block = block

            # Remove old op
            block.stmts.remove(old_op)
            old_op.parent_block = None

    def replace_op_with_values(self, old_op, new_values):
        """Replace an operation's results with new values.

        Replaces all uses of old_op's results with corresponding new_values,
        then erases old_op.

        Args:
            old_op: Operation to replace
            new_values: List of values to replace old_op's results with
        """
        # Replace uses of results
        if hasattr(old_op, 'res'):
            results = old_op.res if isinstance(old_op.res, (list, tuple)) else [old_op.res]
            if not isinstance(new_values, (list, tuple)):
                new_values = [new_values]
            for old_res, new_val in zip(results, new_values):
                if hasattr(old_res, 'replaceAllUsesWith'):
                    old_res.replaceAllUsesWith(new_val)
        # Erase old op
        self.erase_op(old_op)

    def inline_region_before(self, region, target_block, target_op):
        """Inline all blocks from a region before target_op.

        Args:
            region: Source region to inline
            target_block: Target block to inline into
            target_op: Operation to insert before
        """
        for block in region.blocks:
            target_block.inline_block_before(target_op, block)

    def inline_block_before(self, src_block, target_block, target_op):
        """Inline a block's operations before target_op.

        Args:
            src_block: Source block to inline
            target_block: Target block to inline into
            target_op: Operation to insert before
        """
        target_block.inline_block_before(target_op, src_block)

    def merge_blocks(self, src_block, dest_block, value_mapping=None):
        """Merge source block into destination block.

        Args:
            src_block: Block to merge from (will be emptied)
            dest_block: Block to merge into
            value_mapping: Optional dict mapping src values to dest values
        """
        # Apply value mapping if provided
        if value_mapping:
            for stmt in src_block.stmts:
                if hasattr(stmt, 'operands'):
                    stmt.operands = [
                        value_mapping.get(op, op) if hasattr(op, 'name') else op
                        for op in stmt.operands
                    ]
        # Move all operations
        for stmt in src_block.stmts:
            dest_block.append_stmt(stmt)
        src_block.stmts = []


class RewritePattern(ABC):
    """Base class for rewrite patterns.

    Subclasses implement match_and_rewrite to define transformations.
    """

    @abstractmethod
    def match_and_rewrite(self, op, rewriter: PatternRewriter) -> bool:
        """Try to match and rewrite an operation.

        Args:
            op: Operation to potentially transform
            rewriter: PatternRewriter for making changes

        Returns:
            True if the pattern matched and rewrote the operation
        """
        pass


class RewritePatternSet:
    """A collection of rewrite patterns (MLIR-style).

    This class manages a set of patterns that can be applied together.
    Patterns can be added individually or via populate functions.

    Usage:
        patterns = RewritePatternSet()
        patterns.add(MyPattern1())
        patterns.add(MyPattern2())
        # Or use populate function
        populateMyPatterns(patterns)
        # Apply patterns to an operation's regions
        applyOpPatternsGreedily(func, patterns)
        # Or apply to a specific region
        applyPatternsGreedily(func.regions[0], patterns)

    MLIR equivalent: mlir::RewritePatternSet
    """

    def __init__(self):
        self._patterns: List[RewritePattern] = []

    def add(self, pattern: RewritePattern) -> 'RewritePatternSet':
        """Add a pattern to the set.

        Args:
            pattern: RewritePattern instance to add

        Returns:
            self for chaining
        """
        self._patterns.append(pattern)
        return self

    def add_all(self, *patterns: RewritePattern) -> 'RewritePatternSet':
        """Add multiple patterns to the set.

        Args:
            *patterns: RewritePattern instances to add

        Returns:
            self for chaining
        """
        for pattern in patterns:
            self._patterns.append(pattern)
        return self

    def clear(self) -> 'RewritePatternSet':
        """Remove all patterns from the set."""
        self._patterns.clear()
        return self

    def get_patterns(self) -> List[RewritePattern]:
        """Get the list of patterns."""
        return self._patterns

    def __iter__(self):
        """Allow iteration over patterns."""
        return iter(self._patterns)

    def __len__(self):
        """Return number of patterns."""
        return len(self._patterns)


class PatternApplicator:
    """Applies a set of patterns to operations.

    Usage:
        patterns = [MyPattern1(), MyPattern2()]
        applicator = PatternApplicator(patterns)
        applicator.apply_patterns(block)
    """

    def __init__(self, patterns: List[RewritePattern]):
        self.patterns = patterns
        self.rewriter = PatternRewriter()

    def apply_patterns(self, block: Block) -> bool:
        """Apply patterns to all operations in a block.

        Returns:
            True if any patterns matched
        """
        changed = False
        i = 0
        while i < len(block.stmts):
            op = block.stmts[i]
            matched = False
            for pattern in self.patterns:
                if pattern.match_and_rewrite(op, self.rewriter):
                    matched = True
                    changed = True
                    break
            if not matched:
                i += 1
        return changed


def _apply_patterns_to_block_until_fixed_point(
    block,
    applicator: PatternApplicator,
    max_iterations: int
) -> bool:
    """Apply patterns to a block until fixed point is reached.

    Internal helper function used by both applyPatternsGreedily and applyOpPatternsGreedily.
    """
    from ..node import Parallel, For, If

    def apply_to_nested_regions(blk) -> bool:
        """Recursively apply patterns to nested regions within a block."""
        changed = False
        for stmt in list(blk.stmts):  # Use list() to avoid mutation during iteration
            if isinstance(stmt, Parallel):
                for reg in stmt.body:
                    for nested_blk in reg.blocks:
                        if _apply_patterns_to_block_until_fixed_point(nested_blk, applicator, max_iterations):
                            changed = True
            elif isinstance(stmt, For):
                for reg in stmt.body:
                    for nested_blk in reg.blocks:
                        if _apply_patterns_to_block_until_fixed_point(nested_blk, applicator, max_iterations):
                            changed = True
            elif isinstance(stmt, If):
                for nested_blk in stmt.then_region.blocks:
                    if _apply_patterns_to_block_until_fixed_point(nested_blk, applicator, max_iterations):
                        changed = True
                if stmt.has_else():
                    for nested_blk in stmt.else_region.blocks:
                        if _apply_patterns_to_block_until_fixed_point(nested_blk, applicator, max_iterations):
                            changed = True
        return changed

    ever_changed = False
    iteration = 0

    while iteration < max_iterations:
        changed_this_iteration = False

        # Apply patterns to operations in this block
        if applicator.apply_patterns(block):
            changed_this_iteration = True

        # Recurse into nested structures
        if apply_to_nested_regions(block):
            changed_this_iteration = True

        if not changed_this_iteration:
            # Fixed point reached - no more changes
            break

        ever_changed = True
        iteration += 1

    return ever_changed


def applyPatternsGreedily(region, patterns: RewritePatternSet, max_iterations: int = 1000) -> bool:
    """Apply patterns greedily to all operations in a region until fixed point (MLIR-style API).

    This is the MLIR-style entry point for pattern-based rewriting.
    Patterns are applied iteratively to all operations until no more
    patterns can match (fixed point is reached).

    Like MLIR's applyPatternsGreedily, this function:
    - Iteratively applies patterns until no changes occur
    - Recursively processes nested regions
    - Uses a maximum iteration limit to prevent infinite loops

    Args:
        region: Region to apply patterns to.
        patterns: RewritePatternSet containing patterns to apply.
        max_iterations: Maximum number of iterations before stopping (default: 1000).
                       Prevents infinite loops from non-converging patterns.

    Returns:
        True if any patterns matched and the IR was modified.

    Usage:
        patterns = RewritePatternSet()
        populateCoreParallelEliminationPatterns(patterns)
        applyPatternsGreedily(func.regions[0], patterns)
    """
    from ..node import Region

    if not isinstance(patterns, RewritePatternSet):
        raise TypeError(f"patterns must be a RewritePatternSet, got {type(patterns).__name__}")

    if not isinstance(region, Region):
        raise TypeError(f"region must be a Region, got {type(region).__name__}")

    applicator = PatternApplicator(patterns.get_patterns())
    modified = False

    for block in region.blocks:
        if _apply_patterns_to_block_until_fixed_point(block, applicator, max_iterations):
            modified = True

    return modified


def applyOpPatternsGreedily(op, patterns: RewritePatternSet, max_iterations: int = 1000) -> bool:
    """Apply patterns greedily to all regions in an operation until fixed point (MLIR-style API).

    This function applies patterns to all regions contained in the given operation.
    Similar to MLIR's applyOpPatternsGreedily but operates on the op's regions.

    Args:
        op: Operation containing regions to apply patterns to (e.g., Func).
        patterns: RewritePatternSet containing patterns to apply.
        max_iterations: Maximum number of iterations before stopping (default: 1000).

    Returns:
        True if any patterns matched and the IR was modified.

    Usage:
        patterns = RewritePatternSet()
        populateCoreParallelEliminationPatterns(patterns)
        applyOpPatternsGreedily(func, patterns)
    """
    if not isinstance(patterns, RewritePatternSet):
        raise TypeError(f"patterns must be a RewritePatternSet, got {type(patterns).__name__}")

    if not hasattr(op, 'regions'):
        raise TypeError(f"op must have regions attribute, got {type(op).__name__}")

    modified = False
    for region in op.regions:
        if applyPatternsGreedily(region, patterns, max_iterations):
            modified = True

    return modified
