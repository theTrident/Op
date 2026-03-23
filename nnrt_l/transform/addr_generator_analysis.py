"""AddrGenerator Analysis for identifying Load/Store operations needing AddrGenerator.

This module provides analysis for For loops to find Load/Store operations
whose tensor offsets depend on loop variables.

Usage:
    from AGOPS.nnrt_l.transform import AddrGeneratorAnalysis

    class MyPass(FunctionPass):
        def runOnOperation(self):
            func = self.getOperation()
            analysis = self.getAnalysis(AddrGeneratorAnalysis)

            for info in analysis.get_all_info():
                print(f"DMA {info.dma_id}: {info.engine_type}")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Any, TYPE_CHECKING

from ..ir.passes.analysis import Analysis

if TYPE_CHECKING:
    from ..ir.node import Func, For, Operation, Load, Store
    from ..ir.kl import KlTensorType


@dataclass
class AddrGeneratorInfo:
    """Information about an operation that needs AddrGenerator.

    This encapsulates all the information needed to create a KlAddrGenerator
    operation for a Load/Store that uses dynamic addressing in a For loop.

    Attributes:
        dma_id: Unique ID for this DMA operation (separate counters for rdma/wdma)
        op_type: 'load' or 'store'
        engine_type: 'rdma' or 'wdma'
        length: Number of loop iterations
        tile_size: Size of each tile in bytes
        base_addr: Base address of the tensor
        elem_bytes: Size of each element in bytes
        stride: Address increment per iteration in bytes
        operation: The original Load/Store operation
    """
    dma_id: int
    op_type: str  # 'load' or 'store'
    engine_type: str  # 'rdma' or 'wdma'
    length: Any  # int or Expr
    tile_size: Any  # int or Expr
    base_addr: Any  # int or Expr
    elem_bytes: int
    stride: Any  # int or Expr
    operation: Optional[Any] = None  # The Load/Store operation


class AddrGeneratorAnalysis(Analysis):
    """Analysis for identifying Load/Store operations that need AddrGenerator.

    This analysis traverses For loops in a function to find Load/Store operations
    whose tensor offsets depend on loop variables. For each such operation, it
    computes the parameters needed to create a KlAddrGenerator.

    Usage:
        analysis = self.getAnalysis(AddrGeneratorAnalysis)

        # Get all AddrGenerator info
        for info in analysis.get_all_info():
            print(f"DMA {info.dma_id}: {info.engine_type}")

        # Get info for a specific operation
        info = analysis.get_info_for_op(load_op)
        if info:
            print(f"Load needs AddrGenerator: {info.dma_id}")
    """

    def __init__(self, operation: 'Func', analysis_manager: Optional[Any] = None):
        """Analyze a function for AddrGenerator requirements.

        Args:
            operation: The function to analyze
            analysis_manager: Optional manager for accessing other analyses
        """
        super().__init__(operation, analysis_manager)

        # Analysis results
        self._info_list: List[AddrGeneratorInfo] = []
        self._op_to_info: Dict[int, AddrGeneratorInfo] = {}  # id(op) -> info

        # Counters for DMA IDs (separate for rdma and wdma)
        self._rdma_id = 0
        self._wdma_id = 0

        # Perform the analysis
        self._analyze_function(operation)

    def get_all_info(self) -> List[AddrGeneratorInfo]:
        """Get all AddrGeneratorInfo collected by this analysis."""
        return self._info_list

    def get_info_for_op(self, op: 'Operation') -> Optional[AddrGeneratorInfo]:
        """Get AddrGeneratorInfo for a specific operation.

        Args:
            op: The Load or Store operation

        Returns:
            AddrGeneratorInfo if the operation needs AddrGenerator, None otherwise
        """
        return self._op_to_info.get(id(op))

    def get_dma_id_for_op(self, op: 'Operation') -> Optional[int]:
        """Get the DMA ID for a specific operation.

        Args:
            op: The Load or Store operation

        Returns:
            DMA ID if the operation needs AddrGenerator, None otherwise
        """
        info = self.get_info_for_op(op)
        return info.dma_id if info else None

    def has_addr_generators(self) -> bool:
        """Check if any operations need AddrGenerator."""
        return len(self._info_list) > 0

    # ========================================================================
    # Internal Analysis Implementation
    # ========================================================================

    def _analyze_function(self, func: 'Func') -> None:
        """Analyze a function for AddrGenerator requirements."""
        from ..ir.node import For

        # Find all For loops in the function
        for_loops: List[For] = []
        func.walk_ops(For, lambda op: for_loops.append(op))

        # Analyze each For loop
        for for_op in for_loops:
            self._analyze_for_loop(for_op)

    def _analyze_for_loop(self, for_op: 'For') -> None:
        """Analyze a For loop for dynamic address patterns."""
        from ..ir.node import Load, Store, Operation
        from ..ir.walk import WalkResult

        loop_var_name = for_op.iv_name

        def process_op(op: Operation) -> Optional[WalkResult]:
            if isinstance(op, Load):
                self._check_and_record(op, 'load', for_op, loop_var_name)
            elif isinstance(op, Store):
                self._check_and_record(op, 'store', for_op, loop_var_name)
            return None

        # Walk the For loop body
        for_op.walk(process_op)

    def _check_and_record(self, op: 'Operation', op_type: str,
                          for_op: 'For', loop_var_name: str) -> None:
        """Check if operation needs AddrGenerator and record it."""
        from ..types import ExprUtils

        # Get the operand Value and its tensor type
        operand_value = op.operands[0] if op_type == 'load' else op.operands[1]
        operand = operand_value.get_tensor()

        # Check if offset contains the loop variable
        offset = operand.offset
        if offset is None or not ExprUtils.contains_var(offset, loop_var_name):
            return

        # Extract AddrGenerator parameters
        info = self._extract_addr_gen_info(for_op, operand, op_type, op)
        if info is None:
            return

        # Assign DMA ID
        if op_type == 'load':
            info.dma_id = self._rdma_id
            self._rdma_id += 1
        else:
            info.dma_id = self._wdma_id
            self._wdma_id += 1

        # Record the info
        self._info_list.append(info)
        self._op_to_info[id(op)] = info

    def _extract_addr_gen_info(self, for_op: 'For', operand: 'KlTensorType',
                                op_type: str, op: 'Operation') -> Optional[AddrGeneratorInfo]:
        """Extract AddrGenerator parameters from For loop and operand."""
        from ..types import (
            ExprUtils, get_elem_bytes, safe_sub, safe_div, safe_mul
        )

        # Get loop bounds
        lb = self._get_value(for_op.lb)
        ub = self._get_value(for_op.ub)
        step = self._get_value(for_op.step)

        if lb is None or ub is None or step is None:
            return None

        # Extract tile_size from offset expression coefficient
        loop_var_name = for_op.iv_name
        tile_size = ExprUtils.extract_coefficient(operand.offset, loop_var_name)
        if tile_size is None:
            return None

        # Get tensor properties
        tensor_type = operand
        elem_bytes = get_elem_bytes(tensor_type.dtype)

        # Compute length and stride
        length = safe_div(safe_sub(ub, lb), step)
        stride = safe_mul(tile_size, elem_bytes)

        return AddrGeneratorInfo(
            dma_id=0,  # Will be assigned by caller
            op_type=op_type,
            engine_type='rdma' if op_type == 'load' else 'wdma',
            length=length,
            tile_size=tile_size,
            base_addr=tensor_type.addr,
            elem_bytes=elem_bytes,
            stride=stride,
            operation=op,
        )

    def _get_value(self, val: Any) -> Any:
        """Get value, supporting both concrete and symbolic expressions."""
        if val is None:
            return None
        if isinstance(val, int):
            return val
        if hasattr(val, 'value') and isinstance(val.value, int):
            return val.value
        return val
