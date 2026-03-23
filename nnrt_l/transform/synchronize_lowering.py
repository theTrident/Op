"""Synchronize Lowering Pass.

This pass transforms Synchronize and SetBarrierSemaphore operations:
1. Eliminates synchronize with target != None (barriers already on target op)
2. Converts synchronize with target == None to KlScalar* ops
3. Converts SetBarrierSemaphore to KlSetBarrierSemaphore

Execution order for scalar ops (per synchronize):
1. KlScalarWait (local wb)
2. KlScalarWaitInter (inter_wb)
3. KlScalarSet (local sb)
4. KlScalarSetInterBarrier (inter_sb)
"""

from typing import List, Tuple
from ..ir.pass_manager import FunctionPass
from ..ir.node import Operation, Synchronize
from ..ir.noc.node import SetBarrierSemaphore
from ..ir.kl.node import (
    KlScalarSet,
    KlScalarWait,
    KlScalarSetInterBarrier,
    KlScalarWaitInter,
    KlSetBarrierSemaphore,
)


class SynchronizeLoweringPass(FunctionPass):
    """Lower Synchronize and SetBarrierSemaphore to Kl-IR operations."""

    def __init__(self):
        super().__init__("SynchronizeLoweringPass")

    def runOnOperation(self) -> None:
        """Execute pass on a single function."""
        func = self.getOperation()

        # Collect operations to replace: (old_op, new_ops_list)
        replacements: List[Tuple[Operation, List[Operation]]] = []

        def collect_sync(op):
            kl_ops = self._lower_synchronize(op)
            replacements.append((op, kl_ops))
            return None

        def collect_barrier(op):
            kl_op = KlSetBarrierSemaphore(
                barrier_id=op.barrier_id,
                count=op.count
            )
            replacements.append((op, [kl_op]))
            return None

        func.walk_ops(Synchronize, collect_sync)
        func.walk_ops(SetBarrierSemaphore, collect_barrier)

        # Apply replacements
        for old_op, new_ops in replacements:
            self._replace_op(old_op, new_ops)

    def _lower_synchronize(self, sync: Synchronize) -> List[Operation]:
        """Convert Synchronize to KlScalar* operations.

        Returns:
            List of KlScalar* ops, or empty list to eliminate the synchronize.
        """
        # Case 1: target != None - barriers already attached to target operation
        if sync.target is not None:
            return []

        # Case 2: target == None - convert to scalar ops
        wb = sync._to_int_list(sync.get_wb())
        sb = sync._to_int_list(sync.get_sb())
        inter_wb = sync._to_int_list(sync.get_inter_wb())
        inter_sb = sync._to_int_list(sync.get_inter_sb())

        result = []

        # Order: wait before set (important for correct synchronization)
        if wb:
            result.append(KlScalarWait(barriers=wb))
        if inter_wb:
            result.append(KlScalarWaitInter(barriers=inter_wb))
        if sb:
            result.append(KlScalarSet(barriers=sb))
        if inter_sb:
            result.append(KlScalarSetInterBarrier(barriers=inter_sb))

        return result

    def _replace_op(self, old_op: Operation, new_ops: List[Operation]) -> None:
        """Replace old_op with new_ops in parent block."""
        block = old_op.parent_block
        if block is None:
            return

        try:
            idx = block.stmts.index(old_op)
        except ValueError:
            return  # Already removed

        block.stmts.pop(idx)
        for i, new_op in enumerate(new_ops):
            block.stmts.insert(idx + i, new_op)
            new_op.parent_block = block
