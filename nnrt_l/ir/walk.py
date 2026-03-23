"""MLIR-compatible walk infrastructure.

This module provides WalkResult and WalkOrder classes that match MLIR's
mlir::WalkResult and mlir::WalkOrder semantics.

See: https://mlir.llvm.org/doxygen/classmlir_1_1WalkResult.html

Usage:
    from nnrt_l.ir.walk import WalkResult, WalkOrder

    # Walk all operations
    def callback(op):
        if not is_valid(op):
            return WalkResult.interrupt()
        return WalkResult.advance()

    func.walk(callback, WalkOrder.PostOrder)

    # Type-filtered walk
    func.walk_ops(Load, lambda load: print(load))
"""

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


class WalkResult:
    """Walk result matching MLIR's mlir::WalkResult.

    WalkResult is used to control the traversal behavior when walking
    operations in an IR tree.

    See: https://mlir.llvm.org/doxygen/classmlir_1_1WalkResult.html

    Usage:
        # Continue walking
        return WalkResult.advance()

        # Skip children of current operation
        return WalkResult.skip()

        # Stop walking entirely
        return WalkResult.interrupt()
    """

    class _Result(Enum):
        ADVANCE = 0
        SKIP = 1
        INTERRUPT = 2

    def __init__(self, result: _Result):
        """Initialize WalkResult with a result type.

        Users should use the static factory methods instead.
        """
        self._result = result

    @staticmethod
    def advance() -> 'WalkResult':
        """Continue walking to the next operation.

        This is the default behavior when a callback returns None.

        Returns:
            WalkResult indicating to continue walking.
        """
        return WalkResult(WalkResult._Result.ADVANCE)

    @staticmethod
    def skip() -> 'WalkResult':
        """Skip children of the current operation.

        In pre-order traversal, this skips the nested regions of the
        current operation. In post-order traversal, children are already
        visited, so this behaves like advance().

        Returns:
            WalkResult indicating to skip children.
        """
        return WalkResult(WalkResult._Result.SKIP)

    @staticmethod
    def interrupt() -> 'WalkResult':
        """Stop walking entirely.

        This immediately terminates the walk, returning control to the caller.

        Returns:
            WalkResult indicating to stop walking.
        """
        return WalkResult(WalkResult._Result.INTERRUPT)

    def wasInterrupted(self) -> bool:
        """Check if the walk was interrupted.

        Returns:
            True if this result indicates interruption.
        """
        return self._result == WalkResult._Result.INTERRUPT

    def wasSkipped(self) -> bool:
        """Check if the walk should skip children.

        Returns:
            True if this result indicates skipping children.
        """
        return self._result == WalkResult._Result.SKIP

    def __repr__(self) -> str:
        return f"WalkResult.{self._result.name.lower()}()"


class WalkOrder(Enum):
    """Walk order matching MLIR's mlir::WalkOrder.

    See: https://mlir.llvm.org/doxygen/namespacemli_1_1WalkOrder.html

    Attributes:
        PreOrder: Visit parent before children (top-down)
        PostOrder: Visit children before parent (bottom-up)
    """
    PreOrder = 0
    PostOrder = 1
